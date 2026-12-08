use std::collections::HashMap;
use std::env;
use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{Ipv6Addr, SocketAddr, SocketAddrV6, TcpListener, TcpStream};
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use socket2::{Domain, Protocol, SockAddr, SockRef, Socket, Type};

const MAGIC: &[u8; 8] = b"TBXFER01";
const CHK_MAGIC: &[u8; 8] = b"TBXCHK01";
const GO_MAGIC: &[u8; 8] = b"TBXGO001";
const ACK_MAGIC: &[u8; 8] = b"TBXACK01";
const OK_MAGIC: &[u8; 8] = b"TBXOK001";

const ROLE_CONTROL: u8 = 1;
const ROLE_DATA: u8 = 2;

const OP_DONE: u8 = 0;
const OP_CHUNK: u8 = 1;
const WORKER_OK: u8 = 0xAA;
const WORKER_ERR: u8 = 0xEE;
const CTRL_COMMIT: u8 = 0xFF;

const FLAG_VERIFY: u8 = 1 << 0;
const FLAG_RESUME: u8 = 1 << 1;

const DEFAULT_STREAMS: usize = 4;
const DEFAULT_CHUNK_MB: usize = 16;
const DEFAULT_BUF_MB: usize = 4;
const DEFAULT_SOCK_BUF_MB: usize = 8;

#[derive(Clone, Debug)]
struct FileEntry {
    rel_path: String,
    size: u64,
    mtime_secs: i64,
    mode: u32,
}

#[derive(Clone, Copy, Debug)]
struct ChunkJob {
    file_idx: u32,
    offset: u64,
    len: u64,
}

struct RecvSession {
    verify: bool,
    buf_bytes: usize,
    files: Vec<Option<Arc<File>>>,
    bytes_done: AtomicU64,
    chunks_done: AtomicU64,
    failed: AtomicBool,
    error_msg: Mutex<Option<String>>,
}

impl RecvSession {
    fn fail(&self, msg: String) {
        self.failed.store(true, Ordering::SeqCst);
        let mut guard = self.error_msg.lock().unwrap();
        if guard.is_none() {
            *guard = Some(msg);
        }
    }
}

type SessionMap = Arc<Mutex<HashMap<u64, Arc<RecvSession>>>>;

fn parse_sockaddr(spec: &str) -> Result<SocketAddr, String> {
    if let Ok(addr) = spec.parse::<SocketAddr>() {
        return Ok(addr);
    }
    // Support IPv6 with zone / interface name: [fe80::1%bridge0]:9444
    if let Some(rest) = spec.strip_prefix('[') {
        let (inside, port_part) = rest
            .split_once("]:")
            .ok_or_else(|| format!("invalid bracketed IPv6 address: {spec}"))?;
        let port: u16 = port_part
            .parse()
            .map_err(|_| format!("invalid port in address: {spec}"))?;
        if let Some((ip_str, zone)) = inside.split_once('%') {
            let ip: Ipv6Addr = ip_str
                .parse()
                .map_err(|_| format!("invalid IPv6 address: {ip_str}"))?;
            let scope_id = if let Ok(id) = zone.parse::<u32>() {
                id
            } else {
                let c_zone =
                    CString::new(zone).map_err(|_| format!("invalid zone name: {zone}"))?;
                let idx = unsafe { libc::if_nametoindex(c_zone.as_ptr()) };
                if idx == 0 {
                    return Err(format!("unknown network interface zone '{zone}'"));
                }
                idx
            };
            return Ok(SocketAddr::V6(SocketAddrV6::new(ip, port, 0, scope_id)));
        }
    }
    Err(format!(
        "could not parse socket address '{spec}' (expected IP:PORT or [IPv6%iface]:PORT)"
    ))
}

fn validate_rel_path(rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.contains('\0') {
        return Err(format!("invalid empty or NUL path: {rel:?}"));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(format!("absolute path rejected: {rel}"));
    }
    let mut clean = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("unsafe path component rejected: {rel}"));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("path resolves empty: {rel}"));
    }
    Ok(clean)
}

fn tune_stream(stream: &TcpStream, sock_buf_bytes: usize) {
    let _ = stream.set_nodelay(true);
    let sock = SockRef::from(stream);
    let candidates = [
        sock_buf_bytes,
        6 * 1024 * 1024,
        4 * 1024 * 1024,
        2 * 1024 * 1024,
        1024 * 1024,
    ];
    for &sz in &candidates {
        if sz > 0 && sock.set_send_buffer_size(sz).is_ok() {
            break;
        }
    }
    for &sz in &candidates {
        if sz > 0 && sock.set_recv_buffer_size(sz).is_ok() {
            break;
        }
    }
}

fn bind_listener(addr: SocketAddr, sock_buf_bytes: usize) -> io::Result<TcpListener> {
    let domain = match addr {
        SocketAddr::V4(_) => Domain::IPV4,
        SocketAddr::V6(_) => Domain::IPV6,
    };
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    if matches!(addr, SocketAddr::V6(_)) {
        // Best-effort dual-stack when binding [::]:PORT
        let _ = socket.set_only_v6(false);
    }
    for &sz in &[
        sock_buf_bytes,
        6 * 1024 * 1024,
        4 * 1024 * 1024,
        2 * 1024 * 1024,
    ] {
        if sz > 0 && socket.set_recv_buffer_size(sz).is_ok() {
            break;
        }
    }
    socket.bind(&SockAddr::from(addr))?;
    socket.listen(128)?;
    Ok(socket.into())
}

fn connect_tuned(addr: SocketAddr, sock_buf_bytes: usize) -> io::Result<TcpStream> {
    let stream = TcpStream::connect(addr)?;
    tune_stream(&stream, sock_buf_bytes);
    Ok(stream)
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> io::Result<String> {
    let len = read_u32(r)? as usize;
    if len > 16 * 1024 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "path length exceeds 16 KiB",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn write_string<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(bytes)
}

fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF in read_exact_at",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = file.write_at(buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "zero-byte write in write_all_at",
            ));
        }
        offset += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

fn hash_file_blake3(path: &Path, buf_bytes: usize) -> io::Result<[u8; 32]> {
    let mut f = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; buf_bytes.max(64 * 1024)];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

fn set_mtime_unix(path: &Path, mtime_secs: i64) {
    if let Ok(cpath) = CString::new(path.as_os_str().as_encoded_bytes()) {
        let times = [
            libc::timespec {
                tv_sec: mtime_secs,
                tv_nsec: 0,
            },
            libc::timespec {
                tv_sec: mtime_secs,
                tv_nsec: 0,
            },
        ];
        unsafe {
            libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0);
        }
    }
}

fn collect_inputs(input: &Path) -> Result<(PathBuf, Vec<String>, Vec<FileEntry>), String> {
    let meta = fs::metadata(input)
        .map_err(|e| format!("failed to stat input '{}': {e}", input.display()))?;
    if meta.is_file() {
        let file_name = input
            .file_name()
            .ok_or_else(|| format!("input has no file name: {}", input.display()))?
            .to_string_lossy()
            .into_owned();
        let base = input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let entry = FileEntry {
            rel_path: file_name,
            size: meta.len(),
            mtime_secs: meta.mtime(),
            mode: meta.permissions().mode() & 0o777,
        };
        return Ok((base, Vec::new(), vec![entry]));
    }
    if !meta.is_dir() {
        return Err(format!(
            "input '{}' is neither a regular file nor a directory",
            input.display()
        ));
    }

    let root_name = input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty() && s != "." && s != "..");
    let base = if root_name.is_some() {
        input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        input.to_path_buf()
    };

    let mut dirs = Vec::new();
    let mut files = Vec::new();
    let prefix = root_name.unwrap_or_default();
    if !prefix.is_empty() {
        dirs.push(prefix.clone());
    }

    fn walk(
        cur: &Path,
        rel_prefix: &str,
        dirs: &mut Vec<String>,
        files: &mut Vec<FileEntry>,
    ) -> Result<(), String> {
        let mut entries: Vec<_> = fs::read_dir(cur)
            .map_err(|e| format!("read_dir '{}': {e}", cur.display()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("read_dir entry '{}': {e}", cur.display()))?;
        entries.sort_by_key(|e| e.file_name());

        for ent in entries {
            let path = ent.path();
            let name = ent.file_name().to_string_lossy().into_owned();
            let rel = if rel_prefix.is_empty() {
                name
            } else {
                format!("{rel_prefix}/{name}")
            };
            let meta = fs::metadata(&path)
                .map_err(|e| format!("stat '{}': {e}", path.display()))?;
            if meta.is_dir() {
                dirs.push(rel.clone());
                walk(&path, &rel, dirs, files)?;
            } else if meta.is_file() {
                files.push(FileEntry {
                    rel_path: rel,
                    size: meta.len(),
                    mtime_secs: meta.mtime(),
                    mode: meta.permissions().mode() & 0o777,
                });
            }
        }
        Ok(())
    }

    walk(input, &prefix, &mut dirs, &mut files)?;
    Ok((base, dirs, files))
}

fn fmt_bytes(b: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let bf = b as f64;
    if bf >= GIB {
        format!("{:.2} GiB", bf / GIB)
    } else if bf >= MIB {
        format!("{:.2} MiB", bf / MIB)
    } else if bf >= KIB {
        format!("{:.1} KiB", bf / KIB)
    } else {
        format!("{b} B")
    }
}

fn run_recv(
    bind_spec: &str,
    out_dir: &Path,
    once: bool,
    buf_bytes: usize,
    sock_buf_bytes: usize,
) -> Result<(), String> {
    let bind_addr = parse_sockaddr(bind_spec)?;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create output dir '{}': {e}", out_dir.display()))?;
    let listener = bind_listener(bind_addr, sock_buf_bytes)
        .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let actual_addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?;
    eprintln!(
        "[tbxfer recv] listening on {actual_addr} -> out={} (buf={} MiB, sockbuf={} MiB, once={once})",
        out_dir.display(),
        buf_bytes / (1024 * 1024),
        sock_buf_bytes / (1024 * 1024)
    );

    let sessions: SessionMap = Arc::new(Mutex::new(HashMap::new()));
    let done_once = Arc::new(AtomicBool::new(false));
    let once_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    if once {
        listener
            .set_nonblocking(false)
            .map_err(|e| format!("set_nonblocking: {e}"))?;
    }

    let mut handles = Vec::new();
    loop {
        if once && done_once.load(Ordering::SeqCst) {
            break;
        }
        let (mut stream, peer) = match listener.accept() {
            Ok(v) => v,
            Err(e) => return Err(format!("accept error: {e}")),
        };
        tune_stream(&stream, sock_buf_bytes);
        let role = match read_u8(&mut stream) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[tbxfer recv] peer {peer} failed reading role: {e}");
                continue;
            }
        };
        let mut magic = [0u8; 8];
        if let Err(e) = stream.read_exact(&mut magic) {
            eprintln!("[tbxfer recv] peer {peer} failed reading magic: {e}");
            continue;
        }
        if &magic != MAGIC {
            eprintln!("[tbxfer recv] peer {peer} bad magic: {magic:?}");
            continue;
        }
        let transfer_id = match read_u64(&mut stream) {
            Ok(id) => id,
            Err(e) => {
                eprintln!("[tbxfer recv] peer {peer} failed reading transfer_id: {e}");
                continue;
            }
        };

        if role == ROLE_CONTROL {
            let sessions_c = Arc::clone(&sessions);
            let out_c = out_dir.to_path_buf();
            let done_c = Arc::clone(&done_once);
            let err_c = Arc::clone(&once_err);
            let h = thread::spawn(move || {
                let res = handle_recv_control(
                    &mut stream,
                    peer,
                    transfer_id,
                    &out_c,
                    buf_bytes,
                    sessions_c,
                );
                if let Err(e) = res {
                    eprintln!("[tbxfer recv] control error (tid={transfer_id:#x}): {e}");
                    let mut g = err_c.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
                if once {
                    done_c.store(true, Ordering::SeqCst);
                    // Poke listener to unblock accept() cleanly
                    let _ = TcpStream::connect(actual_addr);
                }
            });
            handles.push(h);
        } else if role == ROLE_DATA {
            let sessions_c = Arc::clone(&sessions);
            let h = thread::spawn(move || {
                if let Err(e) = handle_recv_data(&mut stream, transfer_id, sessions_c) {
                    eprintln!("[tbxfer recv] data worker error (tid={transfer_id:#x}): {e}");
                }
            });
            handles.push(h);
        } else {
            eprintln!("[tbxfer recv] unknown role {role} from {peer}");
        }
    }

    for h in handles {
        let _ = h.join();
    }
    if let Some(e) = once_err.lock().unwrap().take() {
        return Err(e);
    }
    Ok(())
}

fn handle_recv_control(
    stream: &mut TcpStream,
    peer: SocketAddr,
    transfer_id: u64,
    out_dir: &Path,
    buf_bytes: usize,
    sessions: SessionMap,
) -> Result<(), String> {
    let t0 = Instant::now();
    let flags = read_u8(stream).map_err(|e| format!("read flags: {e}"))?;
    let verify = (flags & FLAG_VERIFY) != 0;
    let resume = (flags & FLAG_RESUME) != 0;
    let num_streams = read_u32(stream).map_err(|e| format!("read num_streams: {e}"))?;
    let _chunk_bytes = read_u32(stream).map_err(|e| format!("read chunk_bytes: {e}"))?;

    let num_dirs = read_u32(stream).map_err(|e| format!("read num_dirs: {e}"))? as usize;
    let mut dirs = Vec::with_capacity(num_dirs);
    for _ in 0..num_dirs {
        let rel = read_string(stream).map_err(|e| format!("read dir path: {e}"))?;
        let clean = validate_rel_path(&rel)?;
        dirs.push(clean);
    }

    let num_files = read_u32(stream).map_err(|e| format!("read num_files: {e}"))? as usize;
    let mut files = Vec::with_capacity(num_files);
    for _ in 0..num_files {
        let rel = read_string(stream).map_err(|e| format!("read file path: {e}"))?;
        let clean = validate_rel_path(&rel)?;
        let size = read_u64(stream).map_err(|e| format!("read size: {e}"))?;
        let mtime_secs = read_i64(stream).map_err(|e| format!("read mtime: {e}"))?;
        let mode = read_u32(stream).map_err(|e| format!("read mode: {e}"))?;
        files.push((clean, size, mtime_secs, mode));
    }

    for d in &dirs {
        fs::create_dir_all(out_dir.join(d))
            .map_err(|e| format!("create dir '{}': {e}", d.display()))?;
    }

    // Step 2: Check existing files for --resume
    stream
        .write_all(CHK_MAGIC)
        .map_err(|e| format!("write CHK_MAGIC: {e}"))?;
    for (rel, size, _, _) in &files {
        let dst = out_dir.join(rel);
        if resume {
            if let Ok(meta) = fs::metadata(&dst) {
                if meta.is_file() && meta.len() == *size {
                    if verify {
                        if let Ok(digest) = hash_file_blake3(&dst, buf_bytes) {
                            stream
                                .write_all(&[1u8])
                                .map_err(|e| format!("write resume flag: {e}"))?;
                            stream
                                .write_all(&digest)
                                .map_err(|e| format!("write resume digest: {e}"))?;
                            continue;
                        }
                    } else {
                        stream
                            .write_all(&[2u8])
                            .map_err(|e| format!("write resume skip: {e}"))?;
                        continue;
                    }
                }
            }
        }
        stream
            .write_all(&[0u8])
            .map_err(|e| format!("write need flag: {e}"))?;
    }
    stream.flush().map_err(|e| format!("flush chk: {e}"))?;

    // Step 3: Receive sender's final skip mask & expected totals
    let mut go_magic = [0u8; 8];
    stream
        .read_exact(&mut go_magic)
        .map_err(|e| format!("read GO_MAGIC: {e}"))?;
    if &go_magic != GO_MAGIC {
        return Err(format!("bad GO_MAGIC: {go_magic:?}"));
    }
    let mut skip_flags = vec![0u8; num_files];
    stream
        .read_exact(&mut skip_flags)
        .map_err(|e| format!("read skip_flags: {e}"))?;
    let expected_chunks = read_u64(stream).map_err(|e| format!("read expected_chunks: {e}"))?;
    let expected_bytes = read_u64(stream).map_err(|e| format!("read expected_bytes: {e}"))?;

    let mut open_files = Vec::with_capacity(num_files);
    for (idx, (rel, size, _, _)) in files.iter().enumerate() {
        if skip_flags[idx] != 0 {
            open_files.push(None);
            continue;
        }
        let dst = out_dir.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create parent '{}': {e}", parent.display()))?;
        }
        let f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&dst)
            .map_err(|e| format!("open '{}': {e}", dst.display()))?;
        f.set_len(*size)
            .map_err(|e| format!("set_len '{}' to {size}: {e}", dst.display()))?;
        open_files.push(Some(Arc::new(f)));
    }

    let session = Arc::new(RecvSession {
        verify,
        buf_bytes,
        files: open_files,
        bytes_done: AtomicU64::new(0),
        chunks_done: AtomicU64::new(0),
        failed: AtomicBool::new(false),
        error_msg: Mutex::new(None),
    });

    {
        let mut map = sessions.lock().unwrap();
        map.insert(transfer_id, Arc::clone(&session));
    }

    eprintln!(
        "[tbxfer recv] peer={peer} tid={transfer_id:#x} files={num_files} xfer={} streams={num_streams} verify={verify} resume={resume}",
        fmt_bytes(expected_bytes)
    );

    stream
        .write_all(ACK_MAGIC)
        .map_err(|e| format!("write ACK_MAGIC: {e}"))?;
    stream.flush().map_err(|e| format!("flush ack: {e}"))?;

    // Wait for COMMIT from sender after all data workers finish
    let commit = read_u8(stream).map_err(|e| {
        sessions.lock().unwrap().remove(&transfer_id);
        format!("read COMMIT: {e}")
    })?;
    sessions.lock().unwrap().remove(&transfer_id);

    if commit != CTRL_COMMIT {
        return Err(format!("expected COMMIT (0xFF), got {commit:#x}"));
    }
    if session.failed.load(Ordering::SeqCst) {
        let msg = session
            .error_msg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| "data worker failed".to_string());
        return Err(msg);
    }
    let got_bytes = session.bytes_done.load(Ordering::SeqCst);
    let got_chunks = session.chunks_done.load(Ordering::SeqCst);
    if got_bytes != expected_bytes || got_chunks != expected_chunks {
        return Err(format!(
            "incomplete transfer: got {got_bytes}/{expected_bytes} bytes, {got_chunks}/{expected_chunks} chunks"
        ));
    }

    // Drop file handles before restoring permissions & mtime
    drop(session);
    for (idx, (rel, _, mtime_secs, mode)) in files.iter().enumerate() {
        if skip_flags[idx] != 0 {
            continue;
        }
        let dst = out_dir.join(rel);
        let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(*mode));
        set_mtime_unix(&dst, *mtime_secs);
    }

    stream
        .write_all(OK_MAGIC)
        .map_err(|e| format!("write OK_MAGIC: {e}"))?;
    stream.flush().map_err(|e| format!("flush ok: {e}"))?;

    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let gbps = (got_bytes as f64 * 8.0) / (dt * 1e9);
    let gbs = (got_bytes as f64) / (dt * 1e9);
    let mibs = (got_bytes as f64) / (dt * 1024.0 * 1024.0);
    eprintln!(
        "[tbxfer recv] DONE tid={transfer_id:#x} {} in {:.2}s ({:.2} MiB/s | {:.3} GB/s | {:.2} Gbps) {}",
        fmt_bytes(got_bytes),
        dt,
        mibs,
        gbs,
        gbps,
        if verify { "VERIFIED blake3" } else { "NO-VERIFY" }
    );
    Ok(())
}

fn handle_recv_data(
    stream: &mut TcpStream,
    transfer_id: u64,
    sessions: SessionMap,
) -> Result<(), String> {
    let _worker_id = read_u32(stream).map_err(|e| format!("read worker_id: {e}"))?;
    let session = {
        let map = sessions.lock().unwrap();
        map.get(&transfer_id).cloned()
    }
    .ok_or_else(|| format!("unknown transfer_id {transfer_id:#x}"))?;

    let mut buf = vec![0u8; session.buf_bytes];
    loop {
        let op = match read_u8(stream) {
            Ok(v) => v,
            Err(e) => {
                session.fail(format!("worker read op: {e}"));
                return Err(format!("worker read op: {e}"));
            }
        };
        if op == OP_DONE {
            let reply = if session.failed.load(Ordering::SeqCst) {
                WORKER_ERR
            } else {
                WORKER_OK
            };
            stream
                .write_all(&[reply])
                .map_err(|e| format!("write worker ack: {e}"))?;
            stream.flush().map_err(|e| format!("flush worker ack: {e}"))?;
            return Ok(());
        }
        if op != OP_CHUNK {
            let msg = format!("unknown chunk op: {op}");
            session.fail(msg.clone());
            return Err(msg);
        }

        let file_idx = read_u32(stream).map_err(|e| format!("read file_idx: {e}"))? as usize;
        let offset = read_u64(stream).map_err(|e| format!("read offset: {e}"))?;
        let len = read_u64(stream).map_err(|e| format!("read len: {e}"))?;

        let file = match session.files.get(file_idx).and_then(|o| o.as_ref()) {
            Some(f) => f,
            None => {
                let msg = format!("invalid file_idx {file_idx}");
                session.fail(msg.clone());
                return Err(msg);
            }
        };

        let mut hasher = if session.verify {
            Some(blake3::Hasher::new())
        } else {
            None
        };

        let mut rem = len;
        let mut cur_off = offset;
        while rem > 0 {
            let take = (rem as usize).min(buf.len());
            let slice = &mut buf[..take];
            if let Err(e) = stream.read_exact(slice) {
                let msg = format!("read chunk payload at file {file_idx} off {cur_off}: {e}");
                session.fail(msg.clone());
                return Err(msg);
            }
            if let Some(ref mut h) = hasher {
                h.update(slice);
            }
            if let Err(e) = write_all_at(file, slice, cur_off) {
                let msg = format!("write_all_at file {file_idx} off {cur_off}: {e}");
                session.fail(msg.clone());
                return Err(msg);
            }
            cur_off += take as u64;
            rem -= take as u64;
        }

        if let Some(h) = hasher {
            let mut expected = [0u8; 32];
            if let Err(e) = stream.read_exact(&mut expected) {
                let msg = format!("read blake3 trailer: {e}");
                session.fail(msg.clone());
                return Err(msg);
            }
            let got = h.finalize();
            if got.as_bytes() != &expected {
                let msg = format!(
                    "blake3 mismatch on file {file_idx} offset {offset} len {len}"
                );
                session.fail(msg.clone());
                let _ = stream.write_all(&[WORKER_ERR]);
                return Err(msg);
            }
        }

        session.bytes_done.fetch_add(len, Ordering::Relaxed);
        session.chunks_done.fetch_add(1, Ordering::Relaxed);
    }
}

fn gen_transfer_id() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let pid = std::process::id() as u64;
    nanos ^ (pid.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[allow(clippy::too_many_arguments)]
fn run_send(
    to_spec: &str,
    input: &Path,
    streams: usize,
    chunk_bytes: usize,
    buf_bytes: usize,
    sock_buf_bytes: usize,
    verify: bool,
    resume: bool,
) -> Result<(), String> {
    let to_addr = parse_sockaddr(to_spec)?;
    let (base_dir, dirs, files) = collect_inputs(input)?;
    let total_all_bytes: u64 = files.iter().map(|f| f.size).sum();
    let transfer_id = gen_transfer_id();
    let flags = (if verify { FLAG_VERIFY } else { 0 }) | (if resume { FLAG_RESUME } else { 0 });

    let t0 = Instant::now();
    let mut ctrl = connect_tuned(to_addr, sock_buf_bytes)
        .map_err(|e| format!("connect control {to_addr}: {e}"))?;

    // Step 1: Send manifest
    ctrl.write_all(&[ROLE_CONTROL])
        .and_then(|_| ctrl.write_all(MAGIC))
        .and_then(|_| ctrl.write_all(&transfer_id.to_le_bytes()))
        .and_then(|_| ctrl.write_all(&[flags]))
        .and_then(|_| ctrl.write_all(&(streams as u32).to_le_bytes()))
        .and_then(|_| ctrl.write_all(&(chunk_bytes as u32).to_le_bytes()))
        .and_then(|_| ctrl.write_all(&(dirs.len() as u32).to_le_bytes()))
        .map_err(|e| format!("write header: {e}"))?;
    for d in &dirs {
        write_string(&mut ctrl, d).map_err(|e| format!("write dir '{d}': {e}"))?;
    }
    ctrl.write_all(&(files.len() as u32).to_le_bytes())
        .map_err(|e| format!("write num_files: {e}"))?;
    for f in &files {
        write_string(&mut ctrl, &f.rel_path)
            .and_then(|_| ctrl.write_all(&f.size.to_le_bytes()))
            .and_then(|_| ctrl.write_all(&f.mtime_secs.to_le_bytes()))
            .and_then(|_| ctrl.write_all(&f.mode.to_le_bytes()))
            .map_err(|e| format!("write file entry '{}': {e}", f.rel_path))?;
    }
    ctrl.flush().map_err(|e| format!("flush manifest: {e}"))?;

    // Step 2: Receive resume candidate statuses
    let mut chk_magic = [0u8; 8];
    ctrl.read_exact(&mut chk_magic)
        .map_err(|e| format!("read CHK_MAGIC: {e}"))?;
    if &chk_magic != CHK_MAGIC {
        return Err(format!("bad CHK_MAGIC: {chk_magic:?}"));
    }

    let mut skip_flags = vec![0u8; files.len()];
    let mut skipped_files = 0usize;
    let mut skipped_bytes = 0u64;
    for (idx, f) in files.iter().enumerate() {
        let status = read_u8(&mut ctrl).map_err(|e| format!("read resume status: {e}"))?;
        if status == 1 {
            let mut remote_hash = [0u8; 32];
            ctrl.read_exact(&mut remote_hash)
                .map_err(|e| format!("read remote_hash: {e}"))?;
            let local_hash = hash_file_blake3(&base_dir.join(&f.rel_path), buf_bytes)
                .map_err(|e| format!("hash local '{}': {e}", f.rel_path))?;
            if local_hash == remote_hash {
                skip_flags[idx] = 1;
                skipped_files += 1;
                skipped_bytes += f.size;
            }
        } else if status == 2 {
            skip_flags[idx] = 1;
            skipped_files += 1;
            skipped_bytes += f.size;
        }
    }

    // Build chunk jobs for non-skipped files
    let mut jobs = Vec::new();
    let mut xfer_bytes = 0u64;
    let mut open_files: Vec<Option<Arc<File>>> = Vec::with_capacity(files.len());
    for (idx, f) in files.iter().enumerate() {
        if skip_flags[idx] != 0 {
            open_files.push(None);
            continue;
        }
        let full = base_dir.join(&f.rel_path);
        let fh = File::open(&full).map_err(|e| format!("open '{}': {e}", full.display()))?;
        open_files.push(Some(Arc::new(fh)));
        xfer_bytes += f.size;
        let mut off = 0u64;
        while off < f.size {
            let len = (f.size - off).min(chunk_bytes as u64);
            jobs.push(ChunkJob {
                file_idx: idx as u32,
                offset: off,
                len,
            });
            off += len;
        }
    }

    // Step 3: Send GO + skip_flags + totals
    ctrl.write_all(GO_MAGIC)
        .and_then(|_| ctrl.write_all(&skip_flags))
        .and_then(|_| ctrl.write_all(&(jobs.len() as u64).to_le_bytes()))
        .and_then(|_| ctrl.write_all(&xfer_bytes.to_le_bytes()))
        .map_err(|e| format!("write GO: {e}"))?;
    ctrl.flush().map_err(|e| format!("flush GO: {e}"))?;

    let mut ack = [0u8; 8];
    ctrl.read_exact(&mut ack)
        .map_err(|e| format!("read ACK_MAGIC: {e}"))?;
    if &ack != ACK_MAGIC {
        return Err(format!("bad ACK_MAGIC: {ack:?}"));
    }

    let active_streams = if jobs.is_empty() {
        0
    } else {
        streams.max(1).min(jobs.len())
    };
    eprintln!(
        "[tbxfer send] -> {to_addr} files={} (skipped={skipped_files}, {}) xfer={} chunks={} streams={active_streams} chunk={} MiB buf={} MiB verify={verify}",
        files.len(),
        fmt_bytes(skipped_bytes),
        fmt_bytes(xfer_bytes),
        jobs.len(),
        chunk_bytes / (1024 * 1024),
        buf_bytes / (1024 * 1024),
    );

    let jobs = Arc::new(jobs);
    let open_files = Arc::new(open_files);
    let next_job = Arc::new(AtomicUsize::new(0));
    let bytes_sent = Arc::new(AtomicU64::new(0));
    let abort = Arc::new(AtomicBool::new(false));
    let done_all = Arc::new(AtomicBool::new(false));

    // Progress reporter thread
    let prog_handle = {
        let bytes_c = Arc::clone(&bytes_sent);
        let done_c = Arc::clone(&done_all);
        let t_xfer = Instant::now();
        thread::spawn(move || {
            let mut last_bytes = 0u64;
            let mut last_t = t_xfer;
            while !done_c.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(250));
                if done_c.load(Ordering::Relaxed) {
                    break;
                }
                let cur = bytes_c.load(Ordering::Relaxed);
                let now = Instant::now();
                let dt_inst = now.duration_since(last_t).as_secs_f64().max(1e-6);
                let inst_gbs = ((cur.saturating_sub(last_bytes)) as f64) / (dt_inst * 1e9);
                let pct = if xfer_bytes > 0 {
                    (cur as f64 * 100.0) / (xfer_bytes as f64)
                } else {
                    100.0
                };
                eprint!(
                    "\r[tbxfer] {:5.1}% | {} / {} | {:.3} GB/s ({:.2} Gbps)   ",
                    pct,
                    fmt_bytes(cur),
                    fmt_bytes(xfer_bytes),
                    inst_gbs,
                    inst_gbs * 8.0
                );
                let _ = io::stderr().flush();
                last_bytes = cur;
                last_t = now;
            }
        })
    };

    let t_data = Instant::now();
    let mut workers = Vec::with_capacity(active_streams);
    for worker_id in 0..active_streams {
        let jobs_c = Arc::clone(&jobs);
        let files_c = Arc::clone(&open_files);
        let next_c = Arc::clone(&next_job);
        let sent_c = Arc::clone(&bytes_sent);
        let abort_c = Arc::clone(&abort);
        let h = thread::spawn(move || -> Result<(), String> {
            let mut s = connect_tuned(to_addr, sock_buf_bytes)
                .map_err(|e| format!("worker {worker_id} connect: {e}"))?;
            s.write_all(&[ROLE_DATA])
                .and_then(|_| s.write_all(MAGIC))
                .and_then(|_| s.write_all(&transfer_id.to_le_bytes()))
                .and_then(|_| s.write_all(&(worker_id as u32).to_le_bytes()))
                .map_err(|e| format!("worker {worker_id} handshake: {e}"))?;

            let mut buf = vec![0u8; buf_bytes];
            let mut hdr = [0u8; 21];
            loop {
                if abort_c.load(Ordering::Relaxed) {
                    return Err("aborted by sibling worker".to_string());
                }
                let idx = next_c.fetch_add(1, Ordering::Relaxed);
                if idx >= jobs_c.len() {
                    break;
                }
                let job = jobs_c[idx];
                let fh = files_c[job.file_idx as usize]
                    .as_ref()
                    .ok_or_else(|| format!("missing file handle {}", job.file_idx))?;

                hdr[0] = OP_CHUNK;
                hdr[1..5].copy_from_slice(&job.file_idx.to_le_bytes());
                hdr[5..13].copy_from_slice(&job.offset.to_le_bytes());
                hdr[13..21].copy_from_slice(&job.len.to_le_bytes());
                s.write_all(&hdr)
                    .map_err(|e| format!("worker {worker_id} write hdr: {e}"))?;

                let mut hasher = if verify {
                    Some(blake3::Hasher::new())
                } else {
                    None
                };

                let mut rem = job.len;
                let mut cur_off = job.offset;
                while rem > 0 {
                    let take = (rem as usize).min(buf.len());
                    let slice = &mut buf[..take];
                    read_exact_at(fh, slice, cur_off)
                        .map_err(|e| format!("worker {worker_id} read_at: {e}"))?;
                    if let Some(ref mut h) = hasher {
                        h.update(slice);
                    }
                    s.write_all(slice)
                        .map_err(|e| format!("worker {worker_id} write payload: {e}"))?;
                    sent_c.fetch_add(take as u64, Ordering::Relaxed);
                    cur_off += take as u64;
                    rem -= take as u64;
                }

                if let Some(h) = hasher {
                    let digest = h.finalize();
                    s.write_all(digest.as_bytes())
                        .map_err(|e| format!("worker {worker_id} write trailer: {e}"))?;
                }
            }

            s.write_all(&[OP_DONE])
                .map_err(|e| format!("worker {worker_id} write DONE: {e}"))?;
            s.flush()
                .map_err(|e| format!("worker {worker_id} flush: {e}"))?;
            let ack_byte = read_u8(&mut s)
                .map_err(|e| format!("worker {worker_id} read ack: {e}"))?;
            if ack_byte != WORKER_OK {
                return Err(format!(
                    "worker {worker_id} receiver reported error ({ack_byte:#x})"
                ));
            }
            Ok(())
        });
        workers.push(h);
    }

    let mut worker_err = None;
    for h in workers {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                abort.store(true, Ordering::SeqCst);
                if worker_err.is_none() {
                    worker_err = Some(e);
                }
            }
            Err(_) => {
                abort.store(true, Ordering::SeqCst);
                if worker_err.is_none() {
                    worker_err = Some("worker thread panicked".to_string());
                }
            }
        }
    }

    done_all.store(true, Ordering::SeqCst);
    let _ = prog_handle.join();
    eprintln!();

    if let Some(e) = worker_err {
        return Err(e);
    }

    let data_dt = t_data.elapsed().as_secs_f64().max(1e-6);

    ctrl.write_all(&[CTRL_COMMIT])
        .map_err(|e| format!("write COMMIT: {e}"))?;
    ctrl.flush().map_err(|e| format!("flush COMMIT: {e}"))?;

    let mut ok = [0u8; 8];
    ctrl.read_exact(&mut ok)
        .map_err(|e| format!("read OK_MAGIC: {e}"))?;
    if &ok != OK_MAGIC {
        return Err(format!("receiver did not confirm OK: {ok:?}"));
    }

    let wall_dt = t0.elapsed().as_secs_f64().max(1e-6);
    let wall_gbs = (xfer_bytes as f64) / (wall_dt * 1e9);
    let wall_mibs = (xfer_bytes as f64) / (wall_dt * 1024.0 * 1024.0);
    let data_gbs = (xfer_bytes as f64) / (data_dt * 1e9);
    println!(
        "OK | total={} xfer={} skipped={} | wall={:.3}s ({:.1} MiB/s | {:.3} GB/s | {:.2} Gbps) | wire={:.3}s ({:.3} GB/s | {:.2} Gbps) | streams={} | {}",
        fmt_bytes(total_all_bytes),
        fmt_bytes(xfer_bytes),
        fmt_bytes(skipped_bytes),
        wall_dt,
        wall_mibs,
        wall_gbs,
        wall_gbs * 8.0,
        data_dt,
        data_gbs,
        data_gbs * 8.0,
        active_streams,
        if verify { "VERIFIED blake3" } else { "NO-VERIFY" }
    );
    Ok(())
}

fn print_usage() {
    eprintln!(
        "tbxfer {} — zero-overhead parallel raw TCP transfer over Thunderbolt 4\n\n\
         USAGE:\n  \
           tbxfer recv --bind <ADDR> --out <DIR> [--once] [--buf-mb 4] [--sock-buf-mb 8]\n  \
           tbxfer send --to <ADDR> [--streams 4] [--chunk-mb 16] [--buf-mb 4] [--sock-buf-mb 8] [--resume] [--no-verify] <FILE_OR_DIR>\n\n\
         EXAMPLES:\n  \
           tbxfer recv --bind [::]:9444 --out /tmp/rx --once\n  \
           tbxfer send --to [fe80::1%bridge0]:9444 --streams 4 ./model_dir",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }

    let res = match args[0].as_str() {
        "recv" => parse_and_run_recv(&args[1..]),
        "send" => parse_and_run_send(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (expected 'recv' or 'send')")),
    };

    if let Err(e) = res {
        eprintln!("tbxfer error: {e}");
        std::process::exit(1);
    }
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_and_run_recv(args: &[String]) -> Result<(), String> {
    let mut bind = "[::]:9444".to_string();
    let mut out: Option<PathBuf> = None;
    let mut once = false;
    let mut buf_mb = DEFAULT_BUF_MB;
    let mut sock_buf_mb = DEFAULT_SOCK_BUF_MB;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" | "-b" => bind = next_arg(args, &mut i, "--bind")?,
            "--out" | "-o" => out = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--once" => once = true,
            "--buf-mb" => {
                buf_mb = next_arg(args, &mut i, "--buf-mb")?
                    .parse()
                    .map_err(|_| "invalid --buf-mb".to_string())?;
            }
            "--sock-buf-mb" => {
                sock_buf_mb = next_arg(args, &mut i, "--sock-buf-mb")?
                    .parse()
                    .map_err(|_| "invalid --sock-buf-mb".to_string())?;
            }
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            other => return Err(format!("unexpected recv arg: {other}")),
        }
        i += 1;
    }

    let out_dir = out.ok_or_else(|| "recv requires --out <DIR>".to_string())?;
    run_recv(
        &bind,
        &out_dir,
        once,
        buf_mb.max(1) * 1024 * 1024,
        sock_buf_mb.max(1) * 1024 * 1024,
    )
}

fn parse_and_run_send(args: &[String]) -> Result<(), String> {
    let mut to: Option<String> = None;
    let mut streams = DEFAULT_STREAMS;
    let mut chunk_mb = DEFAULT_CHUNK_MB;
    let mut buf_mb = DEFAULT_BUF_MB;
    let mut sock_buf_mb = DEFAULT_SOCK_BUF_MB;
    let mut verify = true;
    let mut resume = false;
    let mut target: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--to" | "-t" => to = Some(next_arg(args, &mut i, "--to")?),
            "--streams" | "-s" => {
                streams = next_arg(args, &mut i, "--streams")?
                    .parse()
                    .map_err(|_| "invalid --streams".to_string())?;
            }
            "--chunk-mb" => {
                chunk_mb = next_arg(args, &mut i, "--chunk-mb")?
                    .parse()
                    .map_err(|_| "invalid --chunk-mb".to_string())?;
            }
            "--buf-mb" => {
                buf_mb = next_arg(args, &mut i, "--buf-mb")?
                    .parse()
                    .map_err(|_| "invalid --buf-mb".to_string())?;
            }
            "--sock-buf-mb" => {
                sock_buf_mb = next_arg(args, &mut i, "--sock-buf-mb")?
                    .parse()
                    .map_err(|_| "invalid --sock-buf-mb".to_string())?;
            }
            "--no-verify" => verify = false,
            "--resume" => resume = true,
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            arg if arg.starts_with('-') => return Err(format!("unknown send flag: {arg}")),
            pos => {
                if target.is_some() {
                    return Err(format!("unexpected extra positional arg: {pos}"));
                }
                target = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let to_spec = to.ok_or_else(|| "send requires --to <ADDR>".to_string())?;
    let input = target.ok_or_else(|| "send requires <FILE_OR_DIR>".to_string())?;
    run_send(
        &to_spec,
        &input,
        streams.max(1),
        chunk_mb.max(1) * 1024 * 1024,
        buf_mb.max(1) * 1024 * 1024,
        sock_buf_mb.max(1) * 1024 * 1024,
        verify,
        resume,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sockaddr_variants() {
        assert!(parse_sockaddr("127.0.0.1:9444").is_ok());
        assert!(parse_sockaddr("[::]:9444").is_ok());
        let v6_num = parse_sockaddr("[fe80::1%7]:9444").unwrap();
        match v6_num {
            SocketAddr::V6(a) => {
                assert_eq!(a.scope_id(), 7);
                assert_eq!(a.port(), 9444);
            }
            _ => panic!("expected v6"),
        }
        let v6_lo = parse_sockaddr("[fe80::1%lo0]:9444").unwrap();
        match v6_lo {
            SocketAddr::V6(a) => assert!(a.scope_id() > 0),
            _ => panic!("expected v6"),
        }
        assert!(parse_sockaddr("[fe80::1%no_such_iface_xyz99]:9444").is_err());
    }

    #[test]
    fn test_validate_rel_path() {
        assert!(validate_rel_path("a/b/c.gguf").is_ok());
        assert!(validate_rel_path("file.bin").is_ok());
        assert!(validate_rel_path("../escape").is_err());
        assert!(validate_rel_path("a/../../escape").is_err());
        assert!(validate_rel_path("/etc/passwd").is_err());
        assert!(validate_rel_path("").is_err());
    }

    #[test]
    fn test_loopback_dir_transfer_and_resume() {
        let base = env::temp_dir().join(format!("tbxfer_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src_dir = base.join("src_bundle");
        let dst_dir = base.join("dst");
        fs::create_dir_all(src_dir.join("sub/empty_dir")).unwrap();

        // Create a 10 MiB deterministic file + 0-byte file + small nested file
        let mut big = vec![0u8; 10 * 1024 * 1024 + 12345];
        for (i, b) in big.iter_mut().enumerate() {
            *b = ((i * 31 + 7) & 0xFF) as u8;
        }
        fs::write(src_dir.join("big.bin"), &big).unwrap();
        fs::write(src_dir.join("empty.txt"), b"").unwrap();
        fs::write(src_dir.join("sub/note.txt"), b"hello thunderbolt 4").unwrap();

        // Pick an ephemeral free port
        let probe = TcpListener::bind("[::1]:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let bind = format!("[::1]:{port}");

        let dst_c = dst_dir.clone();
        let bind_c = bind.clone();
        let rx = thread::spawn(move || {
            run_recv(&bind_c, &dst_c, true, 1024 * 1024, 2 * 1024 * 1024).unwrap();
        });
        thread::sleep(Duration::from_millis(80));

        run_send(
            &bind,
            &src_dir,
            4,
            2 * 1024 * 1024,
            1024 * 1024,
            2 * 1024 * 1024,
            true,
            false,
        )
        .unwrap();
        rx.join().unwrap();

        let rx_root = dst_dir.join("src_bundle");
        assert_eq!(fs::read(rx_root.join("big.bin")).unwrap(), big);
        assert_eq!(fs::read(rx_root.join("empty.txt")).unwrap(), b"");
        assert_eq!(
            fs::read(rx_root.join("sub/note.txt")).unwrap(),
            b"hello thunderbolt 4"
        );
        assert!(rx_root.join("sub/empty_dir").is_dir());

        // Test --resume: modify note.txt, keep big.bin intact -> big.bin skipped, note.txt updated
        fs::write(src_dir.join("sub/note.txt"), b"updated payload").unwrap();
        let probe2 = TcpListener::bind("[::1]:0").unwrap();
        let port2 = probe2.local_addr().unwrap().port();
        drop(probe2);
        let bind2 = format!("[::1]:{port2}");
        let dst_c2 = dst_dir.clone();
        let bind_c2 = bind2.clone();
        let rx2 = thread::spawn(move || {
            run_recv(&bind_c2, &dst_c2, true, 1024 * 1024, 2 * 1024 * 1024).unwrap();
        });
        thread::sleep(Duration::from_millis(80));

        run_send(
            &bind2,
            &src_dir,
            4,
            2 * 1024 * 1024,
            1024 * 1024,
            2 * 1024 * 1024,
            true,
            true,
        )
        .unwrap();
        rx2.join().unwrap();
        assert_eq!(
            fs::read(rx_root.join("sub/note.txt")).unwrap(),
            b"updated payload"
        );
        assert_eq!(fs::read(rx_root.join("big.bin")).unwrap(), big);

        let _ = fs::remove_dir_all(&base);
    }
}
