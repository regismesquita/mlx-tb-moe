use crate::{
    index::{Span, WeightIndex},
    net,
    protocol::{self, Header, Opcode, Status, ACK_REQ, DEDUPE, ERROR_RESP, HAS_BLAKE3},
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashSet;
use std::io;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const ZERO: [u8; 64] = [0; 64];
const MAX_DATA_BYTES: usize = 512 * 1024 * 1024;
const MAX_CONNECTIONS: usize = 128;
const PREFETCH_QUEUE: usize = 32;

#[derive(Default)]
struct Stats {
    bytes_served: AtomicU64,
    expert_reqs: AtomicU64,
    engram_reqs: AtomicU64,
    prefetch_reqs: AtomicU64,
    read_ns: AtomicU64,
    read_count: AtomicU64,
}

impl Stats {
    fn record_read(&self, start: Instant) {
        self.read_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        self.read_count.fetch_add(1, Relaxed);
    }

    fn payload(&self) -> Vec<u8> {
        let mut payload = protocol::status_payload(Status::Ok);
        let count = self.read_count.load(Relaxed);
        for value in [
            self.bytes_served.load(Relaxed),
            self.expert_reqs.load(Relaxed),
            self.engram_reqs.load(Relaxed),
            self.prefetch_reqs.load(Relaxed),
            self.read_ns.load(Relaxed) / count.max(1) / 1000,
        ] {
            payload.extend(value.to_le_bytes());
        }
        payload
    }
}

struct Server {
    index: Arc<WeightIndex>,
    hello: Vec<u8>,
    prefetch: mpsc::SyncSender<Vec<Span>>,
    stats: Stats,
}

pub fn run(listener: TcpListener, index: Arc<WeightIndex>, stop: &AtomicBool) -> io::Result<()> {
    listener.set_nonblocking(true)?;
    let manifest = serde_json::to_vec(&index.manifest)?;
    let manifest_len =
        u32::try_from(manifest.len()).map_err(|_| io::Error::other("manifest exceeds u32"))?;
    let mut hello = protocol::status_payload(Status::Ok);
    hello.extend(manifest_len.to_le_bytes());
    hello.extend(manifest);
    let (prefetch, receiver) = mpsc::sync_channel::<Vec<Span>>(PREFETCH_QUEUE);
    let receiver = Arc::new(Mutex::new(receiver));

    thread::scope(|scope| {
        for _ in 0..2 {
            let index = Arc::clone(&index);
            let receiver = Arc::clone(&receiver);
            scope.spawn(move || loop {
                let job = receiver.lock().unwrap().recv();
                let Ok(spans) = job else { break };
                for span in spans {
                    if stop.load(Relaxed) {
                        break;
                    }
                    let _ = index.advise(span);
                }
            });
        }
        let state = Arc::new(Server {
            index,
            hello,
            prefetch,
            stats: Stats::default(),
        });
        let mut connections: Vec<(TcpStream, thread::ScopedJoinHandle<'_, ()>)> = Vec::new();
        let result = loop {
            if stop.load(Relaxed) {
                break Ok(());
            }
            connections.retain(|(_, handle)| !handle.is_finished());
            match listener.accept() {
                Ok((mut stream, _)) => {
                    if connections.len() >= MAX_CONNECTIONS
                        || stream.set_nonblocking(false).is_err()
                        || net::tune_stream(&stream).is_err()
                    {
                        continue;
                    }
                    let Ok(control) = stream.try_clone() else {
                        continue;
                    };
                    let state = Arc::clone(&state);
                    let handle = scope.spawn(move || {
                        let _ = state.connection(&mut stream);
                    });
                    connections.push((control, handle));
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2))
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => break Err(error),
            }
        };
        for (stream, _) in &connections {
            let _ = stream.shutdown(Shutdown::Both);
        }
        result
    })
}

struct Reply<'a> {
    metadata: Cow<'a, [u8]>,
    chunks: Vec<(usize, Cow<'a, [u8]>)>,
    data_len: usize,
}

impl<'a> Reply<'a> {
    fn plain(metadata: impl Into<Cow<'a, [u8]>>) -> Self {
        Self {
            metadata: metadata.into(),
            chunks: Vec::new(),
            data_len: 0,
        }
    }

    fn data(mut metadata: Vec<u8>, chunks: Vec<(usize, Cow<'a, [u8]>)>, data_len: usize) -> Self {
        metadata.resize(protocol::align64(metadata.len()), 0);
        Self {
            metadata: metadata.into(),
            chunks,
            data_len,
        }
    }

    fn send(self, stream: &mut TcpStream, mut header: Header) -> io::Result<u64> {
        header.payload_len = (self.metadata.len() + self.data_len) as u64;
        let mut segments = Vec::with_capacity(self.chunks.len() * 2 + 2);
        segments.push(self.metadata.as_ref());
        let mut end = 0;
        let mut bytes_served = 0;
        for (offset, bytes) in &self.chunks {
            if *offset != end {
                segments.push(&ZERO[..offset - end]);
            }
            if !bytes.is_empty() {
                segments.push(bytes);
            }
            end = offset + bytes.len();
            bytes_served += bytes.len() as u64;
        }
        if self.data_len != end {
            segments.push(&ZERO[..self.data_len - end]);
        }
        protocol::write_frame(stream, header, &segments)?;
        Ok(bytes_served)
    }
}

struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn exact(&self, header: usize, count: usize, stride: usize) -> Result<(), Status> {
        if header.checked_add(count.checked_mul(stride).ok_or(Status::BadRequest)?)
            != Some(self.0.len())
        {
            return Err(Status::BadRequest);
        }
        Ok(())
    }

    fn u16(&self, at: usize) -> u16 {
        u16::from_le_bytes(self.0[at..at + 2].try_into().unwrap())
    }

    fn u32(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.0[at..at + 4].try_into().unwrap())
    }

    fn u64(&self, at: usize) -> u64 {
        u64::from_le_bytes(self.0[at..at + 8].try_into().unwrap())
    }

    fn count(&self, at: usize, header: usize, stride: usize) -> Result<usize, Status> {
        if self.0.len() < header {
            return Err(Status::BadRequest);
        }
        let count = self.u32(at) as usize;
        self.exact(header, count, stride)?;
        Ok(count)
    }
}

type Chunks<'a> = Vec<(usize, Cow<'a, [u8]>)>;

fn extend_data(length: &mut usize, bytes: usize, aligned: bool) -> Result<usize, Status> {
    let offset = *length;
    if bytes > MAX_DATA_BYTES - offset {
        return Err(Status::OutOfRange);
    }
    let end = offset + bytes;
    *length = if aligned { protocol::align64(end) } else { end };
    Ok(offset)
}

impl Server {
    fn connection(&self, stream: &mut TcpStream) -> io::Result<()> {
        let mut payload = Vec::new();
        loop {
            let (mut header, verified) = protocol::read_request(stream, &mut payload)?;
            let result = if !verified {
                Err(Status::Checksum)
            } else if header.flags & !(HAS_BLAKE3 | ACK_REQ) != 0
                || (header.flags & ACK_REQ != 0 && !matches!(header.opcode, 3 | 4))
            {
                Err(Status::BadRequest)
            } else {
                self.dispatch(header, Bytes(&payload))
            };
            if header.opcode == Opcode::Prefetch as u8 && header.flags & ACK_REQ == 0 {
                continue;
            }
            header.flags &= HAS_BLAKE3;
            let response = match result {
                Ok(reply) => reply,
                Err(status) => {
                    header.flags |= ERROR_RESP;
                    Reply::plain(protocol::status_payload(status))
                }
            };
            let served = response.send(stream, header)?;
            self.stats.bytes_served.fetch_add(served, Relaxed);
        }
    }

    fn dispatch(&self, header: Header, bytes: Bytes<'_>) -> Result<Reply<'_>, Status> {
        match header.opcode {
            1 => {
                bytes.exact(4, 0, 0)?;
                Ok(Reply::plain(self.hello.as_slice()))
            }
            2 => self.experts(bytes),
            3 => self.engram(bytes, header.flags & DEDUPE != 0),
            4 => self.prefetch(bytes),
            5 => self.slabs(bytes),
            255 => {
                bytes.exact(0, 0, 0)?;
                Ok(Reply::plain(self.stats.payload()))
            }
            _ => Err(Status::BadRequest),
        }
    }

    fn materialize(
        &self,
        spans: Vec<(usize, Span)>,
        min_parallel_tasks: usize,
    ) -> Result<Chunks<'_>, Status> {
        let read = |(offset, span)| {
            if let Some(mapped) = self.index.mapped(span) {
                return Ok((offset, Cow::Borrowed(mapped)));
            }
            let start = Instant::now();
            let mut buffer = vec![0; span.len];
            self.index
                .read_into(span, &mut buffer)
                .map_err(|_| Status::Io)?;
            self.stats.record_read(start);
            Ok((offset, Cow::Owned(buffer)))
        };
        if spans.len() >= min_parallel_tasks
            && spans
                .iter()
                .any(|&(_, span)| self.index.mapped(span).is_none())
        {
            spans.into_par_iter().map(read).collect()
        } else {
            spans.into_iter().map(read).collect()
        }
    }

    fn experts(&self, bytes: Bytes<'_>) -> Result<Reply<'_>, Status> {
        let count = bytes.count(4, 8, 4)?;
        let layer = self.index.layer(bytes.u16(0))?;
        let mask = bytes.u16(2);
        let selected: Vec<_> = layer
            .tensors
            .iter()
            .filter(|f| mask & (1 << f.proj_id) != 0)
            .collect();
        if selected.is_empty() && count != 0 {
            return Err(Status::BadRequest);
        }
        let bytes_per_expert: usize = selected
            .iter()
            .map(|f| protocol::align64(f.bytes_per_expert as usize))
            .sum();
        if count.saturating_mul(bytes_per_expert) > MAX_DATA_BYTES {
            return Err(Status::OutOfRange);
        }
        let mut metadata = protocol::status_payload(Status::Ok);
        metadata.extend(((count * selected.len()) as u32).to_le_bytes());
        let mut spans = Vec::with_capacity(count * selected.len());
        let mut length = 0;
        for i in 0..count {
            let expert = bytes.u32(8 + i * 4);
            for f in &selected {
                let span = self.index.tensor(f.key_id)?.row(expert.into())?;
                let offset = extend_data(&mut length, span.len, true)?;
                metadata.extend(layer.layer_id.to_le_bytes());
                metadata.extend(f.proj_id.to_le_bytes());
                metadata.extend(expert.to_le_bytes());
                metadata.extend([f.field_kind, f.dtype_id as u8, 0, 0]);
                metadata.extend((offset as u64).to_le_bytes());
                metadata.extend((span.len as u64).to_le_bytes());
                spans.push((offset, span));
            }
        }
        let chunks = self.materialize(spans, 19)?;
        self.stats.expert_reqs.fetch_add(1, Relaxed);
        Ok(Reply::data(metadata, chunks, length))
    }

    fn engram(&self, bytes: Bytes<'_>, dedupe: bool) -> Result<Reply<'_>, Status> {
        let count = bytes.count(4, 8, 8)?;
        let table = self.index.table(bytes.u16(0))?;
        let mask = bytes.u16(2);
        let selected: Vec<_> = table
            .components
            .iter()
            .filter(|c| mask & (1 << c.comp_kind) != 0)
            .collect();
        if selected.is_empty() && count != 0 {
            return Err(Status::BadRequest);
        }
        let mut rows = Vec::with_capacity(count);
        let mut seen = HashSet::new();
        for i in 0..count {
            let row = bytes.u64(8 + i * 8);
            if row >= table.num_rows {
                return Err(Status::OutOfRange);
            }
            if !dedupe || seen.insert(row) {
                rows.push(row);
            }
        }
        let mut metadata = protocol::status_payload(Status::Ok);
        metadata.extend((selected.len() as u32).to_le_bytes());
        let mut length = 0;
        let mut plans = Vec::new();
        for c in selected {
            let size = rows.len().saturating_mul(c.row_bytes as usize);
            let offset = extend_data(&mut length, size, false)?;
            metadata.extend([c.comp_kind, c.dtype_id as u8, 0, 0]);
            metadata.extend(c.row_bytes.to_le_bytes());
            metadata.extend((offset as u64).to_le_bytes());
            metadata.extend((size as u64).to_le_bytes());
            plans.push((c, offset, size));
        }
        let mut chunks = Vec::with_capacity(plans.len());
        let start = Instant::now();
        let parallel = plans.len().saturating_mul(rows.len()) > 18 && rows.len() >= 16;
        for (c, offset, size) in plans {
            let tensor = self.index.tensor(c.key_id)?;
            let mut data = vec![0; size];
            let row_bytes = c.row_bytes as usize;
            let copy = |(dst, &row): (&mut [u8], &u64)| {
                self.index
                    .read_into(tensor.row(row)?, dst)
                    .map_err(|_| Status::Io)
            };
            if parallel {
                data.par_chunks_mut(row_bytes)
                    .zip(&rows)
                    .with_min_len(8)
                    .try_for_each(copy)?;
            } else {
                data.chunks_mut(row_bytes).zip(&rows).try_for_each(copy)?;
            }
            chunks.push((offset, Cow::Owned(data)));
        }
        if length != 0 {
            self.stats.record_read(start);
        }
        self.stats.engram_reqs.fetch_add(1, Relaxed);
        Ok(Reply::data(metadata, chunks, length))
    }

    fn slabs(&self, bytes: Bytes<'_>) -> Result<Reply<'_>, Status> {
        let count = bytes.count(0, 4, 20)?;
        let mut metadata = protocol::status_payload(Status::Ok);
        metadata.extend((count as u32).to_le_bytes());
        let mut spans = Vec::with_capacity(count);
        let mut length = 0;
        for i in 0..count {
            let at = 4 + i * 20;
            let span = self
                .index
                .tensor(bytes.u32(at))?
                .span(bytes.u64(at + 4), bytes.u64(at + 12))?;
            let offset = extend_data(&mut length, span.len, false)?;
            metadata.extend((offset as u64).to_le_bytes());
            spans.push((offset, span));
        }
        for (_, span) in &spans {
            metadata.extend((span.len as u64).to_le_bytes());
        }
        Ok(Reply::data(metadata, self.materialize(spans, 2)?, length))
    }

    fn prefetch(&self, bytes: Bytes<'_>) -> Result<Reply<'_>, Status> {
        let count = bytes.count(4, 8, 8)?;
        if bytes.0[1] != 0 || count > 65_536 {
            return Err(Status::BadRequest);
        }
        let id = bytes.u16(2);
        let keys: Vec<u32> = match bytes.0[0] {
            0 => self
                .index
                .layer(id)?
                .tensors
                .iter()
                .map(|tensor| tensor.key_id)
                .collect(),
            1 => self
                .index
                .table(id)?
                .components
                .iter()
                .map(|component| component.key_id)
                .collect(),
            _ => return Err(Status::BadRequest),
        };
        let mut spans = Vec::new();
        let mut seen = HashSet::new();
        for i in 0..count {
            let row = bytes.u64(8 + i * 8);
            if seen.insert(row) {
                for &key in &keys {
                    spans.push(self.index.tensor(key)?.row(row)?);
                }
            }
        }
        self.prefetch.try_send(spans).map_err(|_| Status::Io)?;
        self.stats.prefetch_reqs.fetch_add(1, Relaxed);
        Ok(Reply::plain(protocol::status_payload(Status::Ok)))
    }
}
