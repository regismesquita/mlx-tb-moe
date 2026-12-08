use crate::protocol::{initialized, Bytes};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

pub(crate) type SlabKey = blake3::Hash;
const QUEUE_CAPACITY: usize = 64;

struct Entry {
    path: Arc<Path>,
    size: u64,
    valid: bool,
    older: Option<SlabKey>,
    newer: Option<SlabKey>,
}

#[derive(Default)]
struct Index {
    entries: HashMap<SlabKey, Entry>,
    pending: HashSet<SlabKey>,
    oldest: Option<SlabKey>,
    newest: Option<SlabKey>,
    total_bytes: u64,
}

impl Index {
    fn insert(&mut self, key: SlabKey, path: PathBuf, size: u64) {
        self.total_bytes += size;
        self.entries.insert(
            key,
            Entry {
                path: path.into(),
                size,
                valid: true,
                older: self.newest,
                newer: None,
            },
        );
        self.link_newest(key);
    }

    fn link_newest(&mut self, key: SlabKey) {
        if let Some(newest) = self.newest {
            self.entries.get_mut(&newest).unwrap().newer = Some(key);
        } else {
            self.oldest = Some(key);
        }
        self.newest = Some(key);
    }

    fn unlink(&mut self, older: Option<SlabKey>, newer: Option<SlabKey>) {
        if let Some(older) = older {
            self.entries.get_mut(&older).unwrap().newer = newer;
        } else {
            self.oldest = newer;
        }
        if let Some(newer) = newer {
            self.entries.get_mut(&newer).unwrap().older = older;
        } else {
            self.newest = older;
        }
    }

    fn touch(&mut self, key: SlabKey) {
        if self.newest != Some(key) {
            let entry = &self.entries[&key];
            self.unlink(entry.older, entry.newer);
            let entry = self.entries.get_mut(&key).unwrap();
            entry.older = self.newest;
            entry.newer = None;
            self.link_newest(key);
        }
    }

    fn remove(&mut self, key: SlabKey) {
        let entry = self.entries.remove(&key).unwrap();
        self.unlink(entry.older, entry.newer);
        self.total_bytes -= entry.size;
    }
}

#[derive(Default)]
pub(crate) struct NvmeCounters {
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub bytes_read: AtomicU64,
    pub bytes_written: AtomicU64,
    pub evictions: AtomicU64,
}

enum Job {
    Store(SlabKey, Vec<u8>),
    Flush(SyncSender<()>),
}

pub(crate) struct NvmeSlabCache {
    index: Arc<Mutex<Index>>,
    counters: Arc<NvmeCounters>,
    max_entry_bytes: u64,
    sender: Option<SyncSender<Job>>,
    writer: Option<JoinHandle<()>>,
    unbound: bool,
    _directory_lock: File,
}

impl NvmeSlabCache {
    pub(crate) fn new(
        dir: &Path,
        checkpoint: &str,
        max_bytes: u64,
        max_entry_bytes: u64,
        counters: Arc<NvmeCounters>,
    ) -> io::Result<Self> {
        let root = dir.join(checkpoint);
        fs::create_dir_all(&root)?;
        // A single owner of the on-disk index keeps the cap valid across processes.
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join(".lock"))?;
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let max_entry_bytes = max_entry_bytes.min(max_bytes);
        let unbound = checkpoint == "default";
        let mut slabs = Vec::new();
        for entry in fs::read_dir(&root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !entry.file_type()?.is_file() {
                continue;
            }
            if name.starts_with(".tmp.") {
                fs::remove_file(entry.path())?;
                continue;
            }
            let Some(key) = name
                .strip_suffix(".slab")
                .and_then(|stem| SlabKey::from_hex(stem).ok())
            else {
                continue;
            };
            let metadata = entry.metadata()?;
            // Entries fetched without HELLO are usable only by the client that fetched them.
            if unbound || metadata.len() == 0 || metadata.len() > max_entry_bytes {
                fs::remove_file(entry.path())?;
                counters.evictions.fetch_add(1, Relaxed);
            } else {
                slabs.push((metadata.modified().ok(), key, entry.path(), metadata.len()));
            }
        }
        slabs.sort_unstable_by_key(|(modified, _, _, _)| *modified);
        let mut index = Index::default();
        for (_, key, path, size) in slabs {
            while index.total_bytes > max_bytes - size {
                let oldest = index.oldest.unwrap();
                fs::remove_file(&index.entries[&oldest].path)?;
                index.remove(oldest);
                counters.evictions.fetch_add(1, Relaxed);
            }
            index.insert(key, path, size);
        }
        let index = Arc::new(Mutex::new(index));
        let writer_index = Arc::clone(&index);
        let writer_counters = Arc::clone(&counters);
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
        let writer = thread::Builder::new()
            .name("tbmoe-slab-writer".into())
            .spawn(move || {
                for job in receiver {
                    match job {
                        Job::Store(key, data) => {
                            let _ = store_slab(
                                &root,
                                &writer_index,
                                &writer_counters,
                                max_bytes,
                                key,
                                &data,
                            );
                            writer_index.lock().unwrap().pending.remove(&key);
                        }
                        Job::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })?;
        Ok(Self {
            index,
            counters,
            max_entry_bytes,
            sender: Some(sender),
            writer: Some(writer),
            unbound,
            _directory_lock: lock,
        })
    }

    pub(crate) fn load(&self, key: SlabKey, parts: &mut [Bytes<'_>]) -> bool {
        let size = parts.iter().map(|p| p.len() as u64).sum::<u64>();
        let path = self
            .index
            .lock()
            .unwrap()
            .entries
            .get(&key)
            .filter(|entry| entry.valid && entry.size == size)
            .map(|entry| Arc::clone(&entry.path));
        if let Some(path) = path {
            let loaded = File::open(&path)
                .and_then(|file| read_parts(&file, parts))
                .is_ok();
            let mut index = self.index.lock().unwrap();
            if let Some(entry) = index.entries.get_mut(&key) {
                if Arc::ptr_eq(&path, &entry.path) {
                    if loaded {
                        index.touch(key);
                    } else {
                        entry.valid = false;
                    }
                }
            }
            if loaded {
                self.counters.hits.fetch_add(1, Relaxed);
                self.counters.bytes_read.fetch_add(size, Relaxed);
                return true;
            }
        }
        self.counters.misses.fetch_add(1, Relaxed);
        false
    }

    /// The caller has filled every part with a successful, validated transport read.
    pub(crate) unsafe fn enqueue(&self, key: SlabKey, parts: &[Bytes<'_>]) {
        let size = parts.iter().map(|p| p.len()).sum::<usize>();
        if size == 0 || size as u64 > self.max_entry_bytes {
            return;
        }
        {
            // Reserve capacity before copying and collapse concurrent writes of the same slab.
            let mut index = self.index.lock().unwrap();
            if index.pending.len() >= QUEUE_CAPACITY
                || index.entries.get(&key).is_some_and(|entry| entry.valid)
                || !index.pending.insert(key)
            {
                return;
            }
        }
        let mut data = Vec::with_capacity(size);
        for part in parts {
            data.extend_from_slice(unsafe { initialized(part) });
        }
        if self
            .sender
            .as_ref()
            .unwrap()
            .try_send(Job::Store(key, data))
            .is_err()
        {
            self.index.lock().unwrap().pending.remove(&key);
        }
    }

    pub(crate) fn used_bytes(&self) -> u64 {
        self.index.lock().unwrap().total_bytes
    }

    pub(crate) fn flush(&self) -> io::Result<()> {
        let (done, completion) = mpsc::sync_channel(1);
        self.sender
            .as_ref()
            .unwrap()
            .send(Job::Flush(done))
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        completion
            .recv()
            .map_err(|_| io::ErrorKind::BrokenPipe.into())
    }
}

impl Drop for NvmeSlabCache {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        if self.unbound {
            for entry in self.index.lock().unwrap().entries.values() {
                let _ = fs::remove_file(&entry.path);
            }
        }
    }
}

fn store_slab(
    root: &Path,
    index: &Mutex<Index>,
    counters: &NvmeCounters,
    max_bytes: u64,
    key: SlabKey,
    data: &[u8],
) -> io::Result<()> {
    let size = data.len() as u64;
    let mut victim = {
        let index = index.lock().unwrap();
        // A preexisting entry can be invalid after a failed read.
        index.entries.contains_key(&key).then_some(key)
    };
    loop {
        if victim.is_none() {
            let index = index.lock().unwrap();
            if index.total_bytes <= max_bytes - size {
                break;
            }
            victim = index.oldest;
        }
        let key = victim.take().unwrap();
        let path = Arc::clone(&index.lock().unwrap().entries[&key].path);
        match fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        index.lock().unwrap().remove(key);
        counters.evictions.fetch_add(1, Relaxed);
    }
    let path = root.join(format!("{key}.slab"));
    atomic_store(&path, data)?;
    index.lock().unwrap().insert(key, path, size);
    counters.bytes_written.fetch_add(size, Relaxed);
    Ok(())
}

pub(crate) fn read_parts(source: &File, parts: &mut [Bytes<'_>]) -> io::Result<()> {
    let mut offset = 0;
    for part in parts {
        let mut rest = &mut **part;
        while !rest.is_empty() {
            // pread initializes exactly the bytes reported in its return value.
            let n = unsafe {
                libc::pread(
                    source.as_raw_fd(),
                    rest.as_mut_ptr().cast(),
                    rest.len(),
                    offset,
                )
            };
            if n < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error);
            }
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            offset += n as libc::off_t;
            rest = &mut rest[n as usize..];
        }
    }
    Ok(())
}

pub(crate) fn atomic_store(path: &Path, data: &[u8]) -> io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let temp = path.with_file_name(format!(
        ".tmp.{}.{}",
        std::process::id(),
        SERIAL.fetch_add(1, Relaxed)
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| {
        file.write_all(data)?;
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::MaybeUninit;
    use std::sync::Barrier;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target");
            fs::create_dir_all(&root).unwrap();
            loop {
                let path = root.join(format!(
                    ".nvme-test-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Relaxed)
                ));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => panic!("{error}"),
                }
            }
        }

        fn cache(&self, checkpoint: &str, cap: u64, entry_cap: u64) -> NvmeSlabCache {
            NvmeSlabCache::new(&self.0, checkpoint, cap, entry_cap, Arc::default()).unwrap()
        }

        fn disk_bytes(&self, checkpoint: &str) -> u64 {
            fs::read_dir(self.0.join(checkpoint))
                .unwrap()
                .map(|entry| {
                    let entry = entry.unwrap();
                    if entry.path().extension().is_some_and(|ext| ext == "slab") {
                        entry.metadata().unwrap().len()
                    } else {
                        0
                    }
                })
                .sum()
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn key(id: u8) -> SlabKey {
        blake3::hash(&[id])
    }

    fn store(cache: &NvmeSlabCache, id: u8, byte: u8, size: usize) {
        let mut bytes = vec![MaybeUninit::new(byte); size];
        unsafe { cache.enqueue(key(id), &[&mut bytes]) };
    }

    fn load(cache: &NvmeSlabCache, id: u8, expected: u8, size: usize) -> bool {
        let mut bytes = vec![MaybeUninit::uninit(); size];
        let (first, second) = bytes.split_at_mut(size / 2);
        let hit = cache.load(key(id), &mut [first, second]);
        if hit {
            assert!(unsafe { initialized(&bytes) }
                .iter()
                .all(|&b| b == expected));
        }
        hit
    }

    #[test]
    fn evicts_lru_and_caps_the_reopened_index() {
        let dir = TestDir::new();
        let checkpoint = "abcdef0123456789";
        let cache = dir.cache(checkpoint, 64, 32);
        store(&cache, 1, 21, 32);
        store(&cache, 2, 22, 32);
        cache.flush().unwrap();
        assert!(load(&cache, 1, 21, 32));
        store(&cache, 3, 23, 32);
        cache.flush().unwrap();
        assert!(load(&cache, 1, 21, 32));
        assert!(!load(&cache, 2, 22, 32));
        assert!(load(&cache, 3, 23, 32));
        assert_eq!(dir.disk_bytes(checkpoint), 64);
        assert_eq!(cache.used_bytes(), 64);
        assert_eq!(cache.counters.evictions.load(Relaxed), 1);
        assert_eq!(cache.counters.bytes_written.load(Relaxed), 96);
        assert_eq!(cache.counters.bytes_read.load(Relaxed), 96);
        drop(cache);

        let cache = dir.cache(checkpoint, 32, 32);
        assert_eq!(cache.used_bytes(), 32);
        assert_eq!(dir.disk_bytes(checkpoint), 32);
        assert_eq!(cache.counters.evictions.load(Relaxed), 1);
        assert!(load(&cache, 1, 21, 32) ^ load(&cache, 3, 23, 32));
    }

    #[test]
    fn skips_entries_above_either_limit() {
        let dir = TestDir::new();
        for (limit, entry_limit) in [(16, 8), (8, 16)] {
            let cache = dir.cache("abcdef0123456789", limit, entry_limit);
            store(&cache, 1, 21, 9);
            cache.flush().unwrap();
            assert!(!load(&cache, 1, 21, 9));
            assert_eq!(cache.counters.bytes_written.load(Relaxed), 0);
            assert_eq!(cache.used_bytes(), 0);
        }
    }

    #[test]
    fn separates_checkpoints_and_drains_on_drop() {
        let dir = TestDir::new();
        let first = "abcdef0123456789";
        let second = "abcdef012345678a";
        {
            let cache = dir.cache(first, 64, 32);
            store(&cache, 1, 21, 32);
        }
        let first = dir.cache(first, 64, 32);
        let second = dir.cache(second, 64, 32);
        assert!(load(&first, 1, 21, 32));
        assert!(!load(&second, 1, 21, 32));
        store(&second, 1, 22, 32);
        second.flush().unwrap();
        assert!(load(&second, 1, 22, 32));
        assert!(load(&first, 1, 21, 32));

        // An unknown checkpoint never reuses another client's unbound slabs.
        {
            let default = dir.cache("default", 64, 32);
            store(&default, 1, 23, 32);
            default.flush().unwrap();
            assert!(load(&default, 1, 23, 32));
        }
        assert!(!load(&dir.cache("default", 64, 32), 1, 23, 32));
    }

    #[test]
    fn concurrent_reads_and_writes_keep_data_and_size_consistent() {
        let dir = TestDir::new();
        let checkpoint = "abcdef0123456789";
        let cache = &dir.cache(checkpoint, 64 * 1024, 4096);
        for id in 0..16 {
            store(cache, id, id, 4096);
        }
        cache.flush().unwrap();
        let barrier = &Barrier::new(24);
        thread::scope(|scope| {
            for worker in 0..24 {
                scope.spawn(move || {
                    barrier.wait();
                    for i in 0..96 {
                        let id = ((worker * 7 + i) % 97) as u8;
                        if !load(cache, id, id, 4096) {
                            store(cache, id, id, 4096);
                        }
                        assert!(cache.used_bytes() <= 64 * 1024);
                    }
                });
            }
        });
        cache.flush().unwrap();
        assert_eq!(dir.disk_bytes(checkpoint), cache.used_bytes());
        assert!(cache.used_bytes() <= 64 * 1024);
        assert!(cache.counters.hits.load(Relaxed) > 0);
        assert!(cache.counters.misses.load(Relaxed) > 0);
        assert!(cache.counters.evictions.load(Relaxed) > 0);
    }
}
