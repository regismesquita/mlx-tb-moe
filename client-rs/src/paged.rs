use crate::client::{Transfer, Transfers};
use crate::nvme::{atomic_store, read_parts};
use crate::protocol::{initialized, Bytes};
use crate::{invalid, Result};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Policy {
    Lru,
    Lfu,
    Slru,
}

impl TryFrom<u32> for Policy {
    type Error = crate::Error;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Lru),
            1 => Ok(Self::Lfu),
            2 => Ok(Self::Slru),
            _ => Err(invalid("unknown page replacement policy")),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BankStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_fetched: u64,
    pub fetch_ns_total: u64,
    pub fetch_calls: u64,
    pub prefetch_enqueued: u64,
    pub nvme_hits: u64,
    pub p50_fetch_ns: u64,
    pub p99_fetch_ns: u64,
}

pub struct Bank {
    layers: Vec<Mutex<Layer>>,
    pub(crate) disk: RwLock<Option<DiskCache>>,
    totals: Mutex<BankStats>,
    transfers: Mutex<Transfers>,
    pub(crate) prefetched: AtomicU64,
}

impl Bank {
    pub(crate) fn new(experts_per_layer: &[u32], k: usize, policy: Policy) -> Result<Self> {
        if experts_per_layer.is_empty()
            || experts_per_layer.len() > u16::MAX as usize + 1
            || k == 0
            || experts_per_layer
                .iter()
                .any(|&n| n == 0 || n > i32::MAX as u32)
        {
            return Err(invalid("invalid bank dimensions"));
        }
        let layers = experts_per_layer
            .iter()
            .map(|&experts| {
                let experts = experts as usize;
                Mutex::new(Layer::new(experts, k.min(experts), policy))
            })
            .collect();
        Ok(Self {
            layers,
            disk: RwLock::default(),
            totals: Mutex::default(),
            transfers: Mutex::default(),
            prefetched: AtomicU64::default(),
        })
    }

    pub(crate) fn layer(&self, index: u16) -> Result<std::sync::MutexGuard<'_, Layer>> {
        self.layers
            .get(index as usize)
            .map(|layer| layer.lock().unwrap())
            .ok_or_else(|| invalid("unknown bank layer"))
    }

    pub(crate) fn prefetch_misses(&self, index: u16, ids: &[u64]) -> Result<Vec<u64>> {
        let layer = self
            .layers
            .get(index as usize)
            .ok_or_else(|| invalid("unknown bank layer"))?;
        let Ok(layer) = layer.try_lock() else {
            return Ok(Vec::new());
        };
        let mut missing = Vec::new();
        for &id in ids {
            let slot = usize::try_from(id)
                .ok()
                .and_then(|id| layer.expert_to_slot.get(id))
                .ok_or_else(|| invalid("prefetched expert ID outside layer"))?;
            if *slot < 0 {
                missing.push(id);
            }
        }
        Ok(missing)
    }

    pub(crate) fn set_nvme_cache(&self, dir: Option<PathBuf>) -> io::Result<()> {
        let mut disk = self.disk.write().unwrap();
        if disk.as_ref().map(|cache| &cache.root) != dir.as_ref() {
            *disk = dir.map(DiskCache::new).transpose()?;
        }
        Ok(())
    }

    pub(crate) fn record_hits(&self, count: usize) {
        self.totals.lock().unwrap().hits += count as u64;
    }

    pub(crate) fn record_plan(&self, plan: &Plan) {
        let mut totals = self.totals.lock().unwrap();
        totals.hits += plan.hits;
        totals.misses += plan.slots.len() as u64 - plan.hits;
        totals.evictions += plan.evictions;
    }

    pub(crate) fn record_fetch(&self, nvme_hits: usize, transfer: Option<Transfer>) {
        self.totals.lock().unwrap().nvme_hits += nvme_hits as u64;
        if let Some(transfer) = transfer {
            self.transfers.lock().unwrap().record(transfer, false);
        }
    }

    pub(crate) fn stats(&self) -> BankStats {
        let mut stats = *self.totals.lock().unwrap();
        let transfer = self.transfers.lock().unwrap().snapshot();
        stats.bytes_fetched = transfer.bytes_fetched;
        stats.fetch_ns_total = transfer.fetch_ns_total;
        stats.fetch_calls = transfer.fetch_calls;
        stats.p50_fetch_ns = transfer.p50_fetch_ns;
        stats.p99_fetch_ns = transfer.p99_fetch_ns;
        stats.prefetch_enqueued = self.prefetched.load(Relaxed);
        stats
    }
}

pub(crate) struct Plan {
    pub slots: Vec<u32>,
    // At most one reservation per missing expert, in first-occurrence order.
    pub misses: Vec<(u32, u32)>,
    hits: u64,
    evictions: u64,
}

#[derive(Default)]
struct Usage {
    clock: u64,
    frequency: u32,
    epoch: u64,
    protected: bool,
    previous: Option<usize>,
    next: Option<usize>,
}

impl Usage {
    fn decayed(&self, epoch: u64) -> u32 {
        self.frequency
            .checked_shr((epoch - self.epoch).min(32) as u32)
            .unwrap_or(0)
    }
}

pub(crate) struct Layer {
    expert_to_slot: Vec<i32>,
    slot_to_expert: Vec<i32>,
    pin_count: Vec<u32>,
    pending: Vec<i32>,
    pending_slots: Vec<i32>,
    usage: Vec<Usage>,
    protected: usize,
    protected_head: Option<usize>,
    protected_tail: Option<usize>,
    clock: u64,
    policy: Policy,
}

impl Layer {
    fn new(experts: usize, slots: usize, policy: Policy) -> Self {
        Self {
            expert_to_slot: vec![-1; experts],
            slot_to_expert: vec![-1; slots],
            pin_count: vec![0; slots],
            pending: vec![-1; experts],
            pending_slots: vec![-1; slots],
            usage: (0..slots).map(|_| Usage::default()).collect(),
            protected: 0,
            protected_head: None,
            protected_tail: None,
            clock: 0,
            policy,
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.slot_to_expert.len()
    }

    fn epoch(&self) -> u64 {
        self.clock / (self.expert_to_slot.len() as u64 * 8).max(256)
    }

    fn touch(&mut self, slot: usize, count: u32, hit: bool) {
        self.clock += u64::from(count);
        let epoch = self.epoch();
        let usage = &mut self.usage[slot];
        usage.clock = self.clock;
        if self.policy == Policy::Lfu {
            usage.frequency = usage.decayed(epoch).saturating_add(count);
            usage.epoch = epoch;
        }
        if self.policy == Policy::Slru && hit && self.protected_tail != Some(slot) {
            self.remove_protected(slot);
            self.usage[slot].protected = true;
            self.usage[slot].previous = self.protected_tail;
            if let Some(tail) = self.protected_tail {
                self.usage[tail].next = Some(slot);
            } else {
                self.protected_head = Some(slot);
            }
            self.protected_tail = Some(slot);
            self.protected += 1;
            if self.protected > self.capacity() * 3 / 4 {
                self.remove_protected(self.protected_head.unwrap());
            }
        }
    }

    fn remove_protected(&mut self, slot: usize) {
        if self.usage[slot].protected {
            let previous = self.usage[slot].previous.take();
            let next = self.usage[slot].next.take();
            if let Some(previous) = previous {
                self.usage[previous].next = next;
            } else {
                self.protected_head = next;
            }
            if let Some(next) = next {
                self.usage[next].previous = previous;
            } else {
                self.protected_tail = previous;
            }
            self.usage[slot].protected = false;
            self.protected -= 1;
        }
    }

    fn clear(&mut self, slot: usize) {
        self.remove_protected(slot);
        self.usage[slot] = Usage::default();
    }

    pub(crate) fn try_pin_hits(
        &mut self,
        ids: &[u32],
        mut write_slot: impl FnMut(usize, u32),
    ) -> Result<bool> {
        for (i, &id) in ids.iter().enumerate() {
            match self.expert_to_slot.get(id as usize).copied() {
                Some(slot) if slot < 0 => {
                    self.undo_hit_pins(&ids[..i]);
                    return Ok(false);
                }
                Some(slot) if self.pin_count[slot as usize] < u32::MAX => {
                    self.pin_count[slot as usize] += 1;
                }
                Some(_) => {
                    self.undo_hit_pins(&ids[..i]);
                    return Err(invalid("page pin count overflow"));
                }
                None => {
                    self.undo_hit_pins(&ids[..i]);
                    return Err(invalid("expert ID outside layer"));
                }
            }
        }
        for (i, &id) in ids.iter().enumerate() {
            let slot = self.expert_to_slot[id as usize] as usize;
            self.touch(slot, 1, true);
            write_slot(i, slot as u32);
        }
        Ok(true)
    }

    fn undo_hit_pins(&mut self, ids: &[u32]) {
        for &id in ids {
            self.pin_count[self.expert_to_slot[id as usize] as usize] -= 1;
        }
    }

    pub(crate) fn plan(&mut self, ids: &[u32]) -> Result<Plan> {
        let (mut active, mut indices) = (Vec::<(usize, u32)>::new(), HashMap::new());
        for &id in ids {
            let expert = id as usize;
            if expert >= self.expert_to_slot.len() {
                return Err(invalid("expert ID outside layer"));
            }
            if self.pending[expert] >= 0 {
                return Err(invalid("expert has an outstanding page reservation"));
            }
            let index = *indices.entry(expert).or_insert_with(|| {
                active.push((expert, 0));
                active.len() - 1
            });
            active[index].1 = active[index]
                .1
                .checked_add(1)
                .ok_or_else(|| invalid("page pin count overflow"))?;
        }
        if active.len() > self.capacity() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "active expert batch exceeds layer slot capacity",
            )
            .into());
        }
        let wanted = active
            .iter()
            .filter(|&&(e, _)| self.expert_to_slot[e] < 0)
            .count();
        let mut candidates = Vec::new();
        if wanted > 0 {
            candidates.extend((0..self.capacity()).filter(|&s| {
                let e = self.slot_to_expert[s];
                self.pin_count[s] == 0 && (e < 0 || !indices.contains_key(&(e as usize)))
            }));
            if candidates.len() < wanted {
                return Err(invalid("insufficient unpinned expert slots"));
            }
            let epoch = self.epoch();
            candidates.sort_unstable_by_key(|&s| {
                let u = &self.usage[s];
                let priority = match self.policy {
                    Policy::Lru => 0,
                    Policy::Lfu => u.decayed(epoch),
                    Policy::Slru => u32::from(u.protected),
                };
                (self.slot_to_expert[s] >= 0, priority, u.clock, s)
            });
        }
        for &(expert, count) in &active {
            let slot = self.expert_to_slot[expert];
            if slot >= 0 && self.pin_count[slot as usize].checked_add(count).is_none() {
                return Err(invalid("page pin count overflow"));
            }
        }

        let mut plan = Plan {
            slots: Vec::with_capacity(ids.len()),
            misses: Vec::with_capacity(wanted),
            hits: 0,
            evictions: 0,
        };
        let mut candidates = candidates.into_iter();
        for &(expert, count) in &active {
            let resident = self.expert_to_slot[expert];
            let slot = if resident >= 0 {
                plan.hits += u64::from(count);
                resident as usize
            } else {
                let slot = candidates.next().unwrap();
                let victim = self.slot_to_expert[slot];
                if victim >= 0 {
                    self.expert_to_slot[victim as usize] = -1;
                    self.slot_to_expert[slot] = -1;
                    plan.evictions += 1;
                }
                self.clear(slot);
                self.pending[expert] = slot as i32;
                self.pending_slots[slot] = expert as i32;
                plan.misses.push((expert as u32, slot as u32));
                slot
            };
            self.pin_count[slot] += count;
        }
        for &id in ids {
            let expert = id as usize;
            let resident = self.expert_to_slot[expert];
            let slot = if resident >= 0 {
                resident
            } else {
                self.pending[expert]
            } as usize;
            self.touch(slot, 1, resident >= 0);
            plan.slots.push(slot as u32);
        }
        Ok(plan)
    }

    pub(crate) fn commit(&mut self, misses: &[(u32, u32)]) -> Result<()> {
        self.validate_reservations(misses)?;
        self.commit_reserved(misses);
        Ok(())
    }

    pub(crate) fn validate_reservations(&self, misses: &[(u32, u32)]) -> Result<()> {
        let mut seen = HashSet::with_capacity(misses.len());
        for &(expert, slot) in misses {
            if self.pending_slots.get(slot as usize).copied() != i32::try_from(expert).ok()
                || expert > i32::MAX as u32
                || !seen.insert(slot)
            {
                return Err(invalid("invalid page commit reservation"));
            }
        }
        Ok(())
    }

    pub(crate) fn commit_reserved(&mut self, misses: &[(u32, u32)]) {
        for &(expert, slot) in misses {
            let (expert, slot) = (expert as usize, slot as usize);
            self.pending[expert] = -1;
            self.pending_slots[slot] = -1;
            self.expert_to_slot[expert] = slot as i32;
            self.slot_to_expert[slot] = expert as i32;
        }
    }

    pub(crate) fn rollback(&mut self, slots: &[u32]) -> Result<()> {
        let mut seen = HashSet::with_capacity(slots.len());
        for &slot in slots {
            if self.pending_slots.get(slot as usize).is_none_or(|&e| e < 0) || !seen.insert(slot) {
                return Err(invalid("invalid page rollback reservation"));
            }
        }
        for &slot in slots {
            let slot = slot as usize;
            let expert = self.pending_slots[slot] as usize;
            self.pending[expert] = -1;
            self.pending_slots[slot] = -1;
            self.pin_count[slot] = 0;
            self.clear(slot);
        }
        Ok(())
    }

    pub(crate) fn abort(&mut self, plan: &Plan) {
        for &slot in &plan.slots {
            self.pin_count[slot as usize] -= 1;
        }
        let slots: Vec<_> = plan.misses.iter().map(|&(_, slot)| slot).collect();
        self.rollback(&slots).expect("abort owns every reservation");
    }

    pub(crate) fn unpin(&mut self, slots: &[u32]) -> Result<()> {
        for (i, &slot) in slots.iter().enumerate() {
            let slot = slot as usize;
            if self.pending_slots.get(slot) != Some(&-1) || self.pin_count[slot] == 0 {
                for &released in &slots[..i] {
                    self.pin_count[released as usize] += 1;
                }
                return Err(invalid("slot is not pinned or its page is pending"));
            }
            self.pin_count[slot] -= 1;
        }
        Ok(())
    }
}

type SlabKey = (u16, u32);
type SlabIndex = Arc<RwLock<HashSet<SlabKey>>>;

enum DiskJob {
    Store(SlabKey, Vec<u8>),
    Flush(SyncSender<()>),
}

pub(crate) struct DiskCache {
    root: PathBuf,
    index: SlabIndex,
    sender: Option<SyncSender<DiskJob>>,
    writer: Option<JoinHandle<()>>,
}

impl DiskCache {
    fn new(root: PathBuf) -> io::Result<Self> {
        std::fs::create_dir_all(&root)?;
        let mut slabs = HashSet::new();
        for entry in std::fs::read_dir(&root)? {
            let entry = entry?;
            let name = entry.file_name();
            let key = name
                .to_str()
                .and_then(|name| name.strip_suffix(".slab"))
                .and_then(|stem| stem.split_once('-'))
                .and_then(|(layer, expert)| Some((layer.parse().ok()?, expert.parse().ok()?)));
            if let Some(key) = key {
                if entry.file_type()?.is_file() {
                    slabs.insert(key);
                }
            }
        }
        let index = Arc::new(RwLock::new(slabs));
        let writer_index = Arc::clone(&index);
        let writer_root = root.clone();
        let (sender, receiver) = mpsc::sync_channel(64);
        let writer = thread::Builder::new()
            .name("tbmoe-nvme-writer".into())
            .spawn(move || {
                for job in receiver {
                    match job {
                        DiskJob::Store((layer, expert), data) => {
                            if atomic_store(&disk_path(&writer_root, layer, expert), &data).is_ok()
                            {
                                writer_index.write().unwrap().insert((layer, expert));
                            }
                        }
                        DiskJob::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })?;
        Ok(Self {
            root,
            index,
            sender: Some(sender),
            writer: Some(writer),
        })
    }

    pub(crate) fn load(&self, layer: u16, expert: u32, parts: &mut [Bytes<'_>]) -> bool {
        self.index.read().unwrap().contains(&(layer, expert))
            && load(&disk_path(&self.root, layer, expert), parts).is_ok()
    }

    pub(crate) unsafe fn enqueue(&self, layer: u16, expert: u32, parts: &[Bytes<'_>]) {
        let mut data = Vec::with_capacity(parts.iter().map(|part| part.len()).sum());
        for part in parts {
            // All scatter receives and integrity checks succeeded before enqueue.
            data.extend_from_slice(unsafe { initialized(part) });
        }
        let _ = self
            .sender
            .as_ref()
            .unwrap()
            .try_send(DiskJob::Store((layer, expert), data));
    }

    pub(crate) fn flush(&self) -> io::Result<()> {
        let (done, completion) = mpsc::sync_channel(1);
        self.sender
            .as_ref()
            .unwrap()
            .send(DiskJob::Flush(done))
            .map_err(|_| io::ErrorKind::BrokenPipe)?;
        completion
            .recv()
            .map_err(|_| io::ErrorKind::BrokenPipe.into())
    }
}

impl Drop for DiskCache {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

fn disk_path(root: &Path, layer: u16, expert: u32) -> PathBuf {
    root.join(format!("{layer}-{expert}.slab"))
}

fn load(path: &Path, parts: &mut [Bytes<'_>]) -> io::Result<()> {
    let source = File::open(path)?;
    if source.metadata()?.len() != parts.iter().map(|p| p.len() as u64).sum::<u64>() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid NVMe slab size",
        ));
    }
    read_parts(&source, parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(layer: &mut Layer, ids: &[u32]) -> u64 {
        let plan = layer.plan(ids).unwrap();
        layer.commit(&plan.misses).unwrap();
        layer.unpin(&plan.slots).unwrap();
        plan.hits
    }

    #[test]
    fn lru_replaces_oldest_and_keeps_coactive_hits() {
        let mut layer = Layer::new(8, 3, Policy::Lru);
        access(&mut layer, &[0, 1, 2]);
        access(&mut layer, &[0, 3]);
        assert_eq!(layer.expert_to_slot, [0, -1, 2, 1, -1, -1, -1, -1]);
    }

    #[test]
    fn aging_and_segmentation_keep_hot_pages_during_scans() {
        let trace = |policy| {
            let mut layer = Layer::new(64, 8, policy);
            for _ in 0..10 {
                for expert in [0, 0, 1, 2, 0, 1, 3, 0, 1, 2, 4, 5] {
                    access(&mut layer, &[expert]);
                }
            }
            for i in 6..54 {
                access(&mut layer, &[i]);
            }
            access(&mut layer, &[0, 1, 2, 3, 4, 5])
        };
        assert_eq!(trace(Policy::Lru), 0);
        assert!(trace(Policy::Lfu) > 0);
        assert_eq!(trace(Policy::Slru), 6);
        let usage = Usage {
            frequency: 64,
            epoch: 2,
            ..Usage::default()
        };
        assert_eq!((usage.decayed(3), usage.decayed(40)), (32, 0));
    }

    #[test]
    fn reservations_and_repeated_pins_are_transactional() {
        let mut layer = Layer::new(4, 2, Policy::Slru);
        let first = layer.plan(&[0, 0, 1]).unwrap();
        assert!(layer.plan(&[0]).is_err());
        assert!(layer.commit(&[(0, 9)]).is_err());
        layer.commit(&first.misses).unwrap();
        let second = layer.plan(&[0]).unwrap();
        assert!(layer.plan(&[2]).is_err());
        layer.unpin(&first.slots).unwrap();
        let miss = layer.plan(&[2]).unwrap();
        assert_eq!(miss.slots, [1]);
        layer.abort(&miss);
        assert!(layer.unpin(&[1]).is_err());
        layer.unpin(&second.slots).unwrap();
        assert_eq!(access(&mut layer, &[0, 2]), 1);
    }
}
