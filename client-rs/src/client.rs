use crate::net;
use crate::nvme::{NvmeCounters, NvmeSlabCache, SlabKey};
use crate::protocol::{self as p, u16_at, u32_at, u64_at, Bytes, Response};
use crate::{invalid, Error, Result};
use std::collections::{HashSet, VecDeque};
use std::mem::MaybeUninit;
use std::net::{SocketAddr, TcpStream};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ServerStats {
    pub bytes_served: u64,
    pub expert_reqs: u64,
    pub engram_reqs: u64,
    pub prefetch_reqs: u64,
    pub avg_pread_us: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TransferSnapshot {
    pub bytes_fetched: u64,
    pub fetched_experts: u64,
    pub fetch_ns_total: u64,
    pub fetch_calls: u64,
    pub p50_fetch_ns: u64,
    pub p99_fetch_ns: u64,
    pub p50_engram_ns: u64,
    pub p99_engram_ns: u64,
    pub engram_bytes_fetched: u64,
    pub nvme_hits: u64,
    pub nvme_misses: u64,
    pub nvme_bytes_read: u64,
    pub nvme_bytes_written: u64,
    pub nvme_evictions: u64,
    pub nvme_used_bytes: u64,
}

#[derive(Default)]
pub(crate) struct Transfers {
    totals: TransferSnapshot,
    fetch: VecDeque<u64>,
    engram: VecDeque<u64>,
}

#[derive(Clone, Copy)]
pub(crate) struct Transfer {
    pub bytes: u64,
    pub experts: u64,
    pub ns: u64,
}

impl Transfer {
    fn new(bytes: usize, experts: usize, start: Instant) -> Self {
        Self {
            bytes: bytes as u64,
            experts: experts as u64,
            ns: start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
        }
    }
}

impl Transfers {
    pub(crate) fn record(&mut self, transfer: Transfer, engram: bool) {
        self.totals.bytes_fetched += transfer.bytes;
        self.totals.fetched_experts += transfer.experts;
        let samples = if engram {
            self.totals.engram_bytes_fetched += transfer.bytes;
            &mut self.engram
        } else {
            self.totals.fetch_ns_total += transfer.ns;
            self.totals.fetch_calls += 1;
            &mut self.fetch
        };
        if samples.len() == 4096 {
            samples.pop_front();
        }
        samples.push_back(transfer.ns);
    }

    pub(crate) fn snapshot(&self) -> TransferSnapshot {
        fn percentiles(samples: &VecDeque<u64>) -> (u64, u64) {
            if samples.is_empty() {
                return (0, 0);
            }
            let mut sorted: Vec<_> = samples.iter().copied().collect();
            sorted.sort_unstable();
            (
                sorted[sorted.len().div_ceil(2) - 1],
                sorted[(sorted.len() * 99).div_ceil(100) - 1],
            )
        }
        let mut totals = self.totals;
        (totals.p50_fetch_ns, totals.p99_fetch_ns) = percentiles(&self.fetch);
        (totals.p50_engram_ns, totals.p99_engram_ns) = percentiles(&self.engram);
        totals
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Field {
    pub proj: u16,
    pub kind: u8,
    pub dtype: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Component {
    pub kind: u8,
    pub dtype: u8,
    pub row_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SlabRange {
    pub key: u32,
    pub offset: u64,
    pub len: u64,
}

impl SlabRange {
    fn cache_key(&self) -> SlabKey {
        let mut key = [0; 20];
        key[..4].copy_from_slice(&self.key.to_le_bytes());
        key[4..12].copy_from_slice(&self.offset.to_le_bytes());
        key[12..].copy_from_slice(&self.len.to_le_bytes());
        blake3::hash(&key)
    }
}

fn expert_cache_key(
    layer: u16,
    mask: u16,
    id: u32,
    fields: &[Field],
    parts: &[Bytes<'_>],
) -> SlabKey {
    let mut key = blake3::Hasher::new();
    key.update(b"expert");
    key.update(&layer.to_le_bytes());
    key.update(&mask.to_le_bytes());
    key.update(&id.to_le_bytes());
    for (field, part) in fields.iter().zip(parts) {
        key.update(&field.proj.to_le_bytes());
        key.update(&[field.kind, field.dtype]);
        key.update(&(part.len() as u64).to_le_bytes());
    }
    key.finalize()
}

fn checkpoint_namespace(json: &[u8]) -> String {
    serde_json::from_slice::<serde_json::Value>(json)
        .ok()
        .and_then(|manifest| {
            let prefix = manifest.get("checkpoint_id")?.as_str()?.get(..16)?;
            prefix
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
                .then(|| prefix.to_ascii_lowercase())
        })
        .unwrap_or_else(|| "default".into())
}

struct NvmeConfig {
    dir: PathBuf,
    max_bytes: u64,
    max_entry_bytes: u64,
    checkpoint: String,
    cache: OnceLock<Option<NvmeSlabCache>>,
}

impl NvmeConfig {
    fn open(&self, counters: &Arc<NvmeCounters>) -> Option<&NvmeSlabCache> {
        self.cache
            .get_or_init(|| {
                NvmeSlabCache::new(
                    &self.dir,
                    &self.checkpoint,
                    self.max_bytes,
                    self.max_entry_bytes,
                    Arc::clone(counters),
                )
                .ok()
            })
            .as_ref()
    }

    fn active(&self) -> Option<&NvmeSlabCache> {
        self.cache.get().and_then(Option::as_ref)
    }
}

struct Transport {
    addresses: Vec<SocketAddr>,
    timeout: Duration,
    flags: u16,
    request_id: AtomicU64,
}

type Connection = Mutex<Option<TcpStream>>;

impl Transport {
    fn with_connection<T>(
        &self,
        connection: &Connection,
        request: impl FnOnce(&TcpStream) -> Result<T>,
    ) -> Result<T> {
        let mut connection = connection.lock().unwrap();
        if connection.is_none() {
            *connection = Some(net::connect(&self.addresses, self.timeout)?);
        }
        let result = request(connection.as_ref().unwrap());
        if matches!(result, Err(Error::Local(_))) {
            *connection = None;
        }
        result
    }

    fn rpc<T>(
        &self,
        connection: &Connection,
        opcode: u8,
        flags: u16,
        payload: &[u8],
        decode: impl FnOnce(Response<'_>) -> Result<T>,
    ) -> Result<T> {
        let flags = flags | self.flags;
        self.with_connection(connection, |stream| {
            let id = self.request_id.fetch_add(1, Relaxed);
            p::send(stream, opcode, flags, id, payload)?;
            decode(Response::open(stream, opcode, flags, id)?)
        })
    }

    fn expert_request(
        &self,
        connection: &Connection,
        layer: u16,
        mask: u16,
        mut ids: &[u32],
        fields: &[Field],
        mut destinations: &mut [Bytes<'_>],
    ) -> Result<()> {
        loop {
            let mut padded = 0;
            let mut count = 0;
            for expert in destinations
                .chunks(fields.len().max(1))
                .take((p::MAX_REQUEST - 8) / 4)
            {
                if expert.iter().any(|d| d.len() > p::MAX_DATA) {
                    return Err(invalid("expert slab exceeds server response limit"));
                }
                padded += expert.iter().map(|d| p::align(d.len())).sum::<usize>();
                if padded > p::MAX_DATA {
                    break;
                }
                count += 1;
            }
            if fields.is_empty() {
                count = ids.len();
            }
            if count == 0 && !ids.is_empty() {
                return Err(invalid("expert exceeds server response limit"));
            }
            let (batch, rest) = ids.split_at(count);
            let (dest, rest_dest) = destinations.split_at_mut(count * fields.len());
            let mut payload = query(layer, mask, batch.len(), 4)?;
            for id in batch {
                payload.extend(id.to_le_bytes());
            }
            self.rpc(connection, p::EXPERTS, 0, &payload, |mut r| {
                if r.number()? != dest.len() {
                    return Err(invalid("expert response slab count mismatch"));
                }
                let meta = r.take(dest.len() * 28)?;
                let mut offset = 0;
                for (i, (m, d)) in meta.chunks_exact(28).zip(dest.iter()).enumerate() {
                    let field = fields[i % fields.len()];
                    if u16_at(m, 0) != layer
                        || u16_at(m, 2) != field.proj
                        || u32_at(m, 4) != batch[i / fields.len()]
                        || m[8..12] != [field.kind, field.dtype, 0, 0]
                        || u64_at(m, 12) != offset as u64
                        || u64_at(m, 20) != d.len() as u64
                    {
                        return Err(invalid("unexpected TBMOE expert metadata"));
                    }
                    offset = p::align(offset + d.len());
                }
                receive(r, dest, 8 + meta.len(), true)
            })?;
            if rest.is_empty() {
                return Ok(());
            }
            ids = rest;
            destinations = rest_dest;
        }
    }
}

struct ScatterPart {
    data: *mut MaybeUninit<u8>,
    len: usize,
}

// ExpertBatch keeps the originating exclusive borrow alive until the job has
// finished, including on unwind. Each destination is assigned to exactly one job.
unsafe impl Send for ScatterPart {}

struct ExpertJob {
    layer: u16,
    mask: u16,
    ids: Vec<u32>,
    fields: Vec<Field>,
    parts: Vec<ScatterPart>,
    reply: mpsc::Sender<Result<()>>,
}

impl ExpertJob {
    fn execute(self, transport: &Transport, connection: &Connection) {
        let reply = self.reply;
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut destinations: Vec<_> = self
                .parts
                .iter()
                .map(|part| {
                    // The submitting call waits for reply or dissociation from the queue.
                    unsafe { std::slice::from_raw_parts_mut(part.data, part.len) }
                })
                .collect();
            transport.expert_request(
                connection,
                self.layer,
                self.mask,
                &self.ids,
                &self.fields,
                &mut destinations,
            )
        }))
        .unwrap_or_else(|_| Err(invalid("expert stripe worker panicked")));
        let _ = reply.send(result);
    }
}

struct BulkLane {
    connection: Arc<Connection>,
    queue: Option<SyncSender<ExpertJob>>,
    thread: Option<JoinHandle<()>>,
}

impl BulkLane {
    fn new(index: usize, transport: Arc<Transport>) -> Result<Self> {
        let connection = Arc::<Connection>::default();
        let worker_connection = Arc::clone(&connection);
        let (sender, receiver) = mpsc::sync_channel::<ExpertJob>(1);
        let thread = thread::Builder::new()
            .name(format!("tbmoe-bulk-{index}"))
            .spawn(move || {
                for job in receiver {
                    job.execute(&transport, &worker_connection);
                }
            })?;
        Ok(Self {
            connection,
            queue: Some(sender),
            thread: Some(thread),
        })
    }
}

impl Drop for BulkLane {
    fn drop(&mut self) {
        self.queue.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct ExpertBatch {
    replies: Vec<Receiver<Result<()>>>,
}

impl ExpertBatch {
    fn finish(&mut self) -> Result<()> {
        let mut result = Ok(());
        for reply in self.replies.drain(..) {
            let stripe = reply
                .recv()
                .unwrap_or_else(|_| Err(invalid("bulk worker stopped")));
            result = result.and(stripe);
        }
        result
    }
}

impl Drop for ExpertBatch {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub struct Client {
    transport: Arc<Transport>,
    bulk: Vec<BulkLane>,
    next_lane: AtomicU64,
    control: Connection,
    prefetch: Option<SyncSender<Vec<u8>>>,
    background: Option<JoinHandle<()>>,
    stop_prefetch: Arc<AtomicBool>,
    transfers: Mutex<Transfers>,
    hello: Mutex<Option<Vec<u8>>>,
    nvme_enabled: AtomicBool,
    nvme: RwLock<Option<NvmeConfig>>,
    nvme_counters: Arc<NvmeCounters>,
}

impl Client {
    pub(crate) fn new(
        endpoint: &str,
        streams: usize,
        timeout: Duration,
        verify: bool,
    ) -> Result<Self> {
        if !(1..=64).contains(&streams) || timeout.is_zero() {
            return Err(invalid(
                "streams must be in 1..=64 and timeout must be positive",
            ));
        }
        let transport = Arc::new(Transport {
            addresses: net::resolve(endpoint)?,
            timeout,
            flags: if verify { p::HASH } else { 0 },
            request_id: AtomicU64::new(1),
        });
        let bulk = (0..streams)
            .map(|i| BulkLane::new(i, Arc::clone(&transport)))
            .collect::<Result<_>>()?;
        let (sender, receiver) = mpsc::sync_channel::<Vec<u8>>(16);
        let stop_prefetch = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stop_prefetch);
        let transport_bg = Arc::clone(&transport);
        let background = thread::Builder::new()
            .name("tbmoe-prefetch".into())
            .spawn(move || {
                let conn = Connection::default();
                for payload in receiver {
                    if stop.load(Relaxed) {
                        break;
                    }
                    let _ = transport_bg.with_connection(&conn, |stream| {
                        let id = transport_bg.request_id.fetch_add(1, Relaxed);
                        p::send(stream, p::PREFETCH, 0, id, &payload)
                    });
                }
            })?;
        Ok(Self {
            transport,
            bulk,
            next_lane: AtomicU64::new(0),
            control: Connection::default(),
            prefetch: Some(sender),
            background: Some(background),
            stop_prefetch,
            transfers: Mutex::default(),
            hello: Mutex::default(),
            nvme_enabled: AtomicBool::new(false),
            nvme: RwLock::default(),
            nvme_counters: Arc::default(),
        })
    }

    pub(crate) fn with_hello<T>(
        &self,
        flags: u32,
        refresh: bool,
        use_json: impl FnOnce(&[u8]) -> T,
    ) -> Result<T> {
        let mut cache = self.hello.lock().unwrap();
        if cache.is_none() || refresh || flags != 0 {
            let json =
                self.transport
                    .rpc(&self.control, p::HELLO, 0, &flags.to_le_bytes(), |mut r| {
                        let size = r.number()?;
                        let data = r.take(size)?;
                        r.finish()?;
                        serde_json::from_slice::<serde::de::IgnoredAny>(&data)
                            .map_err(|error| invalid(format!("invalid HELLO JSON: {error}")))?;
                        Ok(data)
                    })?;
            if self.nvme_enabled.load(Acquire) {
                if let Some(config) = self.nvme.write().unwrap().as_mut() {
                    let checkpoint = checkpoint_namespace(&json);
                    if config.checkpoint != checkpoint {
                        config.cache = OnceLock::new();
                        config.checkpoint = checkpoint;
                    }
                    config.open(&self.nvme_counters);
                }
            }
            *cache = Some(json);
        }
        Ok(use_json(cache.as_ref().unwrap()))
    }

    pub(crate) fn set_nvme_cache(
        &self,
        dir: Option<PathBuf>,
        max_bytes: u64,
        max_entry_bytes: u64,
    ) -> Result<()> {
        // HELLO and configuration changes agree on the namespace before any new reads.
        let hello = self.hello.lock().unwrap();
        let mut nvme = self.nvme.write().unwrap();
        if let Some(dir) = dir {
            if nvme.as_ref().is_some_and(|c| {
                c.dir == dir && c.max_bytes == max_bytes && c.max_entry_bytes == max_entry_bytes
            }) {
                return Ok(());
            }
            std::fs::create_dir_all(&dir)?;
            let checkpoint = hello
                .as_deref()
                .map_or_else(|| "default".into(), checkpoint_namespace);
            *nvme = Some(NvmeConfig {
                dir,
                max_bytes,
                max_entry_bytes,
                checkpoint,
                cache: OnceLock::new(),
            });
            if hello.is_some() {
                nvme.as_ref().unwrap().open(&self.nvme_counters);
            }
            self.nvme_enabled.store(true, Release);
        } else {
            *nvme = None;
            self.nvme_enabled.store(false, Release);
        }
        Ok(())
    }

    pub(crate) fn flush_nvme(&self) -> Result<()> {
        if let Some(cache) = self
            .nvme
            .read()
            .unwrap()
            .as_ref()
            .and_then(NvmeConfig::active)
        {
            cache.flush()?;
        }
        Ok(())
    }

    fn nvme_config(&self) -> Option<RwLockReadGuard<'_, Option<NvmeConfig>>> {
        self.nvme_enabled
            .load(Acquire)
            .then(|| self.nvme.read().unwrap())
    }

    pub(crate) fn ping(&self) -> Result<ServerStats> {
        self.transport.rpc(&self.control, p::PING, 0, &[], |mut r| {
            let bytes = r.take(40)?;
            r.finish()?;
            Ok(ServerStats {
                bytes_served: u64_at(&bytes, 0),
                expert_reqs: u64_at(&bytes, 8),
                engram_reqs: u64_at(&bytes, 16),
                prefetch_reqs: u64_at(&bytes, 24),
                avg_pread_us: u64_at(&bytes, 32),
            })
        })
    }

    pub(crate) fn prefetch(
        &self,
        kind: u8,
        id: u16,
        ids: &[u64],
        asynchronous: bool,
    ) -> Result<bool> {
        if kind > 1 || ids.len() > 65_536 {
            return Err(invalid("invalid prefetch target or count"));
        }
        let mut payload = Vec::with_capacity(8 + ids.len() * 8);
        payload.extend([kind, 0]);
        payload.extend(id.to_le_bytes());
        payload.extend((ids.len() as u32).to_le_bytes());
        for item in ids {
            payload.extend(item.to_le_bytes());
        }
        if asynchronous {
            return match self.prefetch.as_ref().unwrap().try_send(payload) {
                Ok(()) => Ok(true),
                Err(TrySendError::Full(_)) => Ok(false),
                Err(TrySendError::Disconnected(_)) => Err(invalid("prefetch worker stopped")),
            };
        }
        self.transport.rpc(
            &self.control,
            p::PREFETCH,
            p::FLAG_ACK_OR_DEDUPE,
            &payload,
            |r| r.finish(),
        )?;
        Ok(true)
    }

    fn lane(&self) -> usize {
        self.next_lane.fetch_add(1, Relaxed) as usize % self.bulk.len()
    }

    pub(crate) fn stats(&self) -> TransferSnapshot {
        let mut stats = self.transfers.lock().unwrap().snapshot();
        let counters = &self.nvme_counters;
        stats.nvme_hits = counters.hits.load(Relaxed);
        stats.nvme_misses = counters.misses.load(Relaxed);
        stats.nvme_bytes_read = counters.bytes_read.load(Relaxed);
        stats.nvme_bytes_written = counters.bytes_written.load(Relaxed);
        stats.nvme_evictions = counters.evictions.load(Relaxed);
        if let Some(config) = self.nvme_config() {
            if let Some(cache) = config.as_ref().and_then(NvmeConfig::active) {
                stats.nvme_used_bytes = cache.used_bytes();
            }
        }
        stats
    }

    pub(crate) fn experts(
        &self,
        layer: u16,
        mask: u16,
        ids: &[u32],
        fields: &[Field],
        dest: &mut [Bytes<'_>],
    ) -> Result<Option<Transfer>> {
        if fields.len() > 48 || ids.len().checked_mul(fields.len()) != Some(dest.len()) {
            return Err(invalid("expert scatter destination count mismatch"));
        }
        for f in fields {
            if f.proj >= 16 || mask & (1 << f.proj) == 0 || f.kind > 2 || f.dtype > 7 {
                return Err(invalid("invalid expert field"));
            }
        }
        let config = self.nvme_config();
        let cache = config
            .as_deref()
            .and_then(Option::as_ref)
            .and_then(|config| config.open(&self.nvme_counters));
        if let Some(cache) = cache.filter(|_| !fields.is_empty() && !ids.is_empty()) {
            let mut misses = Vec::new();
            let mut keys = Vec::new();
            let mut parts = Vec::new();
            for (&id, expert) in ids.iter().zip(dest.chunks_exact_mut(fields.len())) {
                let key = expert_cache_key(layer, mask, id, fields, expert);
                if !cache.load(key, expert) {
                    misses.push(id);
                    keys.push(key);
                    parts.extend(expert.iter_mut().map(|part| &mut **part));
                }
            }
            if misses.is_empty() {
                return Ok(None);
            }
            let transfer = self.experts_over_wire(layer, mask, &misses, fields, &mut parts)?;
            for (key, expert) in keys.into_iter().zip(parts.chunks_exact(fields.len())) {
                // The complete response passed metadata and optional wire hash checks.
                unsafe { cache.enqueue(key, expert) };
            }
            return Ok(Some(transfer));
        }
        self.experts_over_wire(layer, mask, ids, fields, dest)
            .map(Some)
    }

    fn experts_over_wire(
        &self,
        layer: u16,
        mask: u16,
        ids: &[u32],
        fields: &[Field],
        dest: &mut [Bytes<'_>],
    ) -> Result<Transfer> {
        let start = Instant::now();
        let nbytes = dest.iter().map(|d| d.len()).sum();
        let width = fields.len();
        let lanes = if width == 0 {
            1
        } else {
            self.bulk.len().min(ids.len().max(1))
        };
        let first = self.lane();
        if lanes == 1 {
            self.transport.expert_request(
                &self.bulk[first].connection,
                layer,
                mask,
                ids,
                fields,
                dest,
            )?;
        } else {
            let mut batch = ExpertBatch {
                replies: Vec::with_capacity(lanes),
            };
            let mut rest = ids;
            let mut dest = dest;
            for stripe in 0..lanes {
                let count = rest.len() / (lanes - stripe);
                let (stripe_ids, rest_ids) = rest.split_at(count);
                let (stripe_dest, rest_dest) = dest.split_at_mut(count * width);
                rest = rest_ids;
                dest = rest_dest;
                let (reply, result) = mpsc::channel();
                let job = ExpertJob {
                    layer,
                    mask,
                    ids: stripe_ids.to_vec(),
                    fields: fields.to_vec(),
                    parts: stripe_dest
                        .iter_mut()
                        .map(|d| ScatterPart {
                            data: d.as_mut_ptr(),
                            len: d.len(),
                        })
                        .collect(),
                    reply,
                };
                // Register the completion before handing out the borrowed destinations.
                batch.replies.push(result);
                let lane = &self.bulk[(first + stripe) % self.bulk.len()];
                lane.queue
                    .as_ref()
                    .unwrap()
                    .send(job)
                    .map_err(|_| invalid("bulk worker stopped"))?;
            }
            batch.finish()?;
        }
        let transfer = Transfer::new(nbytes, ids.len(), start);
        self.transfers.lock().unwrap().record(transfer, false);
        Ok(transfer)
    }

    pub(crate) fn engram(
        &self,
        table: u16,
        mask: u16,
        rows: &[u64],
        dedupe: bool,
        components: &[Component],
        dest: &mut [Bytes<'_>],
    ) -> Result<()> {
        if components.len() > 3 || components.len() != dest.len() {
            return Err(invalid("invalid Engram destination count"));
        }
        let start = Instant::now();
        let mut payload = query(table, mask, rows.len(), 8)?;
        for row in rows {
            payload.extend(row.to_le_bytes());
        }
        let count = if dedupe {
            rows.iter().collect::<HashSet<_>>().len()
        } else {
            rows.len()
        };
        let flags = if dedupe { p::FLAG_ACK_OR_DEDUPE } else { 0 };
        self.transport
            .rpc(&self.control, p::ENGRAM, flags, &payload, |mut r| {
                if r.number()? != components.len() {
                    return Err(invalid("Engram response component count mismatch"));
                }
                let meta = r.take(24 * dest.len())?;
                let mut offset = 0;
                let mut seen = 0;
                for ((m, c), d) in meta.chunks_exact(24).zip(components).zip(dest.iter()) {
                    if c.kind > 2
                        || c.dtype > 7
                        || c.row_bytes == 0
                        || mask & (1 << c.kind) == 0
                        || seen & (1 << c.kind) != 0
                        || c.row_bytes as u64 * count as u64 != d.len() as u64
                        || m[..4] != [c.kind, c.dtype, 0, 0]
                        || u32_at(m, 4) != c.row_bytes
                        || u64_at(m, 8) != offset as u64
                        || u64_at(m, 16) != d.len() as u64
                    {
                        return Err(invalid("unexpected TBMOE Engram metadata"));
                    }
                    offset += d.len();
                    seen |= 1 << c.kind;
                }
                receive(r, dest, 8 + meta.len(), false)
            })?;
        self.transfers.lock().unwrap().record(
            Transfer::new(dest.iter().map(|d| d.len()).sum(), 0, start),
            true,
        );
        Ok(())
    }

    pub(crate) fn slabs(&self, ranges: &[SlabRange], dest: &mut [Bytes<'_>]) -> Result<()> {
        if ranges.len() != dest.len()
            || ranges
                .iter()
                .zip(dest.iter())
                .any(|(r, d)| r.len != d.len() as u64)
        {
            return Err(invalid("range destination size mismatch"));
        }
        let config = self.nvme_config();
        let cache = config
            .as_deref()
            .and_then(Option::as_ref)
            .and_then(|config| config.open(&self.nvme_counters));
        if let Some(cache) = cache.filter(|_| !ranges.is_empty()) {
            p::count_limit(ranges.len(), 4, 20)?;
            let mut misses = Vec::new();
            let mut keys = Vec::new();
            let mut parts = Vec::new();
            for (range, part) in ranges.iter().zip(dest.iter_mut()) {
                let key = range.cache_key();
                if !cache.load(key, std::slice::from_mut(part)) {
                    misses.push(*range);
                    keys.push(key);
                    parts.push(&mut **part);
                }
            }
            if !misses.is_empty() {
                self.slabs_over_wire(&misses, &mut parts)?;
                for (key, part) in keys.into_iter().zip(&parts) {
                    // The complete response passed metadata and optional wire hash checks.
                    unsafe { cache.enqueue(key, std::slice::from_ref(part)) };
                }
            }
            return Ok(());
        }
        self.slabs_over_wire(ranges, dest)
    }

    fn slabs_over_wire(&self, ranges: &[SlabRange], dest: &mut [Bytes<'_>]) -> Result<()> {
        let start = Instant::now();
        let count = p::count_limit(ranges.len(), 4, 20)?;
        let mut payload = Vec::with_capacity(4 + ranges.len() * 20);
        payload.extend(count.to_le_bytes());
        for r in ranges {
            payload.extend(r.key.to_le_bytes());
            payload.extend(r.offset.to_le_bytes());
            payload.extend(r.len.to_le_bytes());
        }
        self.transport.rpc(
            &self.bulk[self.lane()].connection,
            p::SLABS,
            0,
            &payload,
            |mut r| {
                if r.number()? != dest.len() {
                    return Err(invalid("range response count mismatch"));
                }
                let meta = r.take(16 * dest.len())?;
                let mut offset = 0;
                for (i, d) in dest.iter().enumerate() {
                    if u64_at(&meta, i * 8) != offset as u64
                        || u64_at(&meta, (i + dest.len()) * 8) != d.len() as u64
                    {
                        return Err(invalid("unexpected TBMOE range metadata"));
                    }
                    offset += d.len();
                }
                receive(r, dest, 8 + meta.len(), false)
            },
        )?;
        self.transfers.lock().unwrap().record(
            Transfer::new(dest.iter().map(|d| d.len()).sum(), 0, start),
            false,
        );
        Ok(())
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.stop_prefetch.store(true, Relaxed);
        self.prefetch.take();
        if let Some(thread) = self.background.take() {
            let _ = thread.join();
        }
    }
}

fn query(id: u16, mask: u16, count: usize, width: usize) -> Result<Vec<u8>> {
    let count32 = p::count_limit(count, 8, width)?;
    let mut payload = Vec::with_capacity(8 + count * width);
    payload.extend(id.to_le_bytes());
    payload.extend(mask.to_le_bytes());
    payload.extend(count32.to_le_bytes());
    Ok(payload)
}

fn receive(
    mut response: Response<'_>,
    dest: &mut [Bytes<'_>],
    meta: usize,
    aligned: bool,
) -> Result<()> {
    response.pad(meta)?;
    for item in dest {
        response.scatter(item)?;
        if aligned {
            response.pad(item.len())?;
        }
    }
    response.finish()
}
