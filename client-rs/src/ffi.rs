use crate::client::{Client, Component, Field, ServerStats, SlabRange, TransferSnapshot};
use crate::paged::{Bank, BankStats, Layer, Policy};
use crate::protocol::Bytes;
use crate::{invalid, Error, Result};
use std::cell::RefCell;
use std::ffi::OsStr;
use std::mem::{align_of, size_of, MaybeUninit};
use std::os::unix::ffi::OsStrExt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

const FAILED: i32 = -1;
const INVALID_INPUT: i32 = -2;
const QUEUE_FULL: i32 = 6;
const BUFFER_TOO_SMALL: i32 = 7;
const CACHE_MISS: i32 = 8;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn save_error(error: impl std::fmt::Display) {
    LAST_ERROR.with(|last| *last.borrow_mut() = error.to_string());
}

fn run(action: impl FnOnce() -> Result<i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(action)) {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            save_error(&error);
            match error {
                Error::Remote(status, _) => status as i32,
                Error::Local(error) if error.kind() == std::io::ErrorKind::InvalidInput => {
                    INVALID_INPUT
                }
                Error::Local(_) => FAILED,
            }
        }
        Err(_) => {
            save_error("unexpected native client panic");
            FAILED
        }
    }
}

fn create<T>(action: impl FnOnce() -> Result<T>) -> *mut T {
    let mut handle = ptr::null_mut();
    run(|| {
        handle = Box::into_raw(Box::new(action()?));
        Ok(0)
    });
    handle
}

// The C caller owns pointer validity and lifetime. Bounds, alignment and scatter overlap
// are checked here before turning pointers into Rust references.
fn span<T>(pointer: *const T, n: usize) -> Result<(usize, usize)> {
    let start = pointer as usize;
    let size = n
        .checked_mul(size_of::<T>())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| invalid("invalid buffer length"))?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| invalid("buffer address overflow"))?;
    if n != 0 && (start == 0 || start % align_of::<T>() != 0) {
        return Err(invalid("null or misaligned buffer"));
    }
    Ok((start, end))
}

unsafe fn input<'a, T>(pointer: *const T, n: usize) -> Result<&'a [T]> {
    span(pointer, n)?;
    if n == 0 {
        return Ok(&[]);
    }
    Ok(slice::from_raw_parts(pointer, n))
}

unsafe fn handle<'a, T>(ptr: *const T) -> Result<&'a T> {
    Ok(&input(ptr, 1)?[0])
}

unsafe fn write<T>(pointer: *mut T, value: T) -> Result<()> {
    span(pointer, 1)?;
    pointer.write(value);
    Ok(())
}

#[repr(C)]
pub struct Buffer {
    pub data: *mut u8,
    pub len: usize,
}

#[repr(C)]
pub struct SlotField {
    pub field: Field,
    pub data: *mut u8,
    pub len: usize,
    pub stride: usize,
    pub nbytes: usize,
}

fn disjoint(spans: impl IntoIterator<Item = Result<(usize, usize)>>) -> Result<()> {
    let mut spans = spans.into_iter().collect::<Result<Vec<_>>>()?;
    spans.retain(|&(start, end)| start != end);
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(invalid("overlapping scatter destinations"));
    }
    Ok(())
}

unsafe fn buffer<'a>(data: *mut u8, len: usize) -> Bytes<'a> {
    if len == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(data.cast::<MaybeUninit<u8>>(), len)
    }
}

unsafe fn buffers(descriptors: &[Buffer]) -> Result<Vec<Bytes<'_>>> {
    disjoint(descriptors.iter().map(|b| span(b.data, b.len)))?;
    Ok(descriptors.iter().map(|b| buffer(b.data, b.len)).collect())
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_create(
    endpoint: *const u8,
    len: usize,
    streams: u32,
    timeout_ms: u32,
    verify: u8,
) -> *mut Client {
    create(|| {
        let endpoint = std::str::from_utf8(input(endpoint, len)?)
            .map_err(|_| invalid("invalid endpoint UTF-8"))?;
        Client::new(
            endpoint,
            streams as usize,
            Duration::from_millis(timeout_ms.into()),
            verify != 0,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_destroy(client: *mut Client) {
    if !client.is_null() {
        run(|| {
            drop(Box::from_raw(client));
            Ok(0)
        });
    }
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_last_error(
    _client: *const Client,
    out: *mut u8,
    cap: usize,
) -> usize {
    if span(out, cap).is_err() {
        return 0;
    }
    LAST_ERROR.with(|last| {
        let last = last.borrow();
        let data = last.as_bytes();
        if cap > 0 {
            let count = data.len().min(cap - 1);
            ptr::copy_nonoverlapping(data.as_ptr(), out, count);
            out.add(count).write(0);
        }
        data.len()
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_hello_json(
    client: *const Client,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    tb_client_hello_json_ex(client, out, cap, out_len, 0, 0)
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_hello_json_ex(
    client: *const Client,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
    flags: u32,
    refresh: u8,
) -> i32 {
    run(|| {
        let client = handle(client)?;
        span(out, cap)?;
        span(out_len, 1)?;
        client.with_hello(flags, refresh != 0, |json| {
            out_len.write(json.len());
            if json.len() > cap {
                BUFFER_TOO_SMALL
            } else {
                if !json.is_empty() {
                    ptr::copy_nonoverlapping(json.as_ptr(), out, json.len());
                }
                0
            }
        })
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_get_experts_scatter(
    client: *const Client,
    layer: u16,
    mask: u16,
    ids: *const u32,
    count: usize,
    fields: *const Field,
    field_count: usize,
    dest: *const Buffer,
    dest_count: usize,
) -> i32 {
    run(|| {
        let client = handle(client)?;
        let mut dest = buffers(input(dest, dest_count)?)?;
        client.experts(
            layer,
            mask,
            input(ids, count)?,
            input(fields, field_count)?,
            &mut dest,
        )?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_get_engram_scatter(
    client: *const Client,
    table: u16,
    mask: u16,
    rows: *const u64,
    count: usize,
    dedupe: u8,
    components: *const Component,
    dest: *const Buffer,
    comp_count: usize,
) -> i32 {
    run(|| {
        let client = handle(client)?;
        let mut dest = buffers(input(dest, comp_count)?)?;
        client.engram(
            table,
            mask,
            input(rows, count)?,
            dedupe != 0,
            input(components, comp_count)?,
            &mut dest,
        )?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_get_slabs_scatter(
    client: *const Client,
    ranges: *const SlabRange,
    dest: *const Buffer,
    count: usize,
) -> i32 {
    run(|| {
        handle(client)?.slabs(input(ranges, count)?, &mut buffers(input(dest, count)?)?)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_prefetch_async(
    client: *const Client,
    kind: u8,
    target: u16,
    ids: *const u64,
    count: usize,
) -> i32 {
    run(|| {
        let accepted = handle(client)?.prefetch(kind, target, input(ids, count)?, true)?;
        Ok(if accepted { 0 } else { QUEUE_FULL })
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_prefetch_ack(
    client: *const Client,
    kind: u8,
    target: u16,
    ids: *const u64,
    count: usize,
) -> i32 {
    run(|| {
        handle(client)?.prefetch(kind, target, input(ids, count)?, false)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_ping_stats(client: *const Client, out: *mut ServerStats) -> i32 {
    run(|| {
        write(out, handle(client)?.ping()?)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_transfer_stats(client: *const Client, out: *mut u64) -> i32 {
    run(|| {
        // Keep the original C ABI's output size for callers built with the old header.
        const WORDS: usize = std::mem::offset_of!(TransferSnapshot, nvme_hits) / size_of::<u64>();
        span(out, WORDS)?;
        let stats = handle(client)?.stats();
        ptr::copy_nonoverlapping(ptr::addr_of!(stats).cast::<u64>(), out, WORDS);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_transfer_stats_ex(
    client: *const Client,
    out: *mut TransferSnapshot,
) -> i32 {
    run(|| {
        write(out, handle(client)?.stats())?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_set_nvme_cache(
    client: *const Client,
    dir: *const u8,
    len: usize,
    max_bytes: u64,
    max_entry_bytes: u64,
) -> i32 {
    run(|| {
        let dir = input(dir, len)?;
        let dir = (!dir.is_empty()).then(|| PathBuf::from(OsStr::from_bytes(dir)));
        handle(client)?.set_nvme_cache(dir, max_bytes, max_entry_bytes)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_client_flush_nvme(client: *const Client) -> i32 {
    run(|| {
        handle(client)?.flush_nvme()?;
        Ok(0)
    })
}

#[no_mangle]
pub extern "C" fn tb_paged_bank_create(
    layers: u32,
    experts: u32,
    k: u32,
    policy: u32,
) -> *mut Bank {
    create(|| {
        if layers == 0 || layers > u32::from(u16::MAX) + 1 {
            return Err(invalid("invalid number of bank layers"));
        }
        Bank::new(
            &vec![experts; layers as usize],
            k as usize,
            Policy::try_from(policy)?,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_create_layout(
    experts: *const u32,
    layers: usize,
    k: u32,
    policy: u32,
) -> *mut Bank {
    create(|| {
        Bank::new(
            input(experts, layers)?,
            k as usize,
            Policy::try_from(policy)?,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_destroy(bank: *mut Bank) {
    if !bank.is_null() {
        run(|| {
            drop(Box::from_raw(bank));
            Ok(0)
        });
    }
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_set_nvme_cache(
    bank: *const Bank,
    path: *const u8,
    len: usize,
) -> i32 {
    run(|| {
        let bank = handle(bank)?;
        let path = input(path, len)?;
        let dir = if path.is_empty() {
            None
        } else {
            Some(PathBuf::from(OsStr::from_bytes(path)))
        };
        bank.set_nvme_cache(dir)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_flush_nvme(bank: *const Bank) -> i32 {
    run(|| {
        if let Some(disk) = handle(bank)?.disk.read().unwrap().as_ref() {
            disk.flush()?;
        }
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_try_pin_hits(
    bank: *const Bank,
    layer: u16,
    ids: *const u32,
    count: usize,
    out_slots: *mut u32,
) -> i32 {
    run(|| {
        let (src, dst) = (span(ids, count)?, span(out_slots, count)?);
        if src.0 < dst.1 && dst.0 < src.1 {
            return Err(invalid("overlapping input and output slots"));
        }
        let bank = handle(bank)?;
        let hit = bank
            .layer(layer)?
            .try_pin_hits(input(ids, count)?, |i, slot| {
                out_slots.add(i).write(slot);
            })?;
        if hit {
            bank.record_hits(count);
            Ok(0)
        } else {
            Ok(CACHE_MISS)
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_plan_and_pin(
    bank: *const Bank,
    layer: u16,
    ids: *const u32,
    count: usize,
    out_slots: *mut u32,
    out_miss_experts: *mut u32,
    out_miss_slots: *mut u32,
    out_miss_count: *mut usize,
) -> i32 {
    run(|| {
        disjoint([
            span(out_slots, count),
            span(out_miss_experts, count),
            span(out_miss_slots, count),
            span(out_miss_count, 1),
        ])?;
        let bank = handle(bank)?;
        let plan = bank.layer(layer)?.plan(input(ids, count)?)?;
        for (i, &slot) in plan.slots.iter().enumerate() {
            out_slots.add(i).write(slot);
        }
        for (i, &(expert, slot)) in plan.misses.iter().enumerate() {
            out_miss_experts.add(i).write(expert);
            out_miss_slots.add(i).write(slot);
        }
        out_miss_count.write(plan.misses.len());
        bank.record_plan(&plan);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_commit_misses(
    bank: *const Bank,
    layer: u16,
    experts: *const u32,
    slots: *const u32,
    count: usize,
) -> i32 {
    run(|| {
        let misses: Vec<_> = input(experts, count)?
            .iter()
            .copied()
            .zip(input(slots, count)?.iter().copied())
            .collect();
        handle(bank)?.layer(layer)?.commit(&misses)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_rollback_misses(
    bank: *const Bank,
    layer: u16,
    slots: *const u32,
    count: usize,
) -> i32 {
    run(|| {
        handle(bank)?.layer(layer)?.rollback(input(slots, count)?)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_unpin(
    bank: *const Bank,
    layer: u16,
    slots: *const u32,
    count: usize,
) -> i32 {
    run(|| {
        handle(bank)?.layer(layer)?.unpin(input(slots, count)?)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_stats(bank: *const Bank, out: *mut BankStats) -> i32 {
    run(|| {
        write(out, handle(bank)?.stats())?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_prefetch_async(
    bank: *const Bank,
    client: *const Client,
    wire_layer: u16,
    ids: *const u64,
    count: usize,
) -> i32 {
    tb_paged_bank_prefetch_layer_async(bank, client, wire_layer, wire_layer, ids, count)
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_prefetch_layer_async(
    bank: *const Bank,
    client: *const Client,
    bank_layer: u16,
    wire_layer: u16,
    ids: *const u64,
    count: usize,
) -> i32 {
    run(|| {
        let bank = handle(bank)?;
        let client = handle(client)?;
        let ids = bank.prefetch_misses(bank_layer, input(ids, count)?)?;
        if ids.is_empty() {
            return Ok(0);
        }
        let accepted = client.prefetch(0, wire_layer, &ids, true)?;
        if accepted {
            bank.prefetched.fetch_add(1, Relaxed);
        }
        Ok(if accepted { 0 } else { QUEUE_FULL })
    })
}

fn check_layout(layer: &Layer, banks: &[SlotField]) -> Result<u16> {
    if banks.is_empty()
        || banks.len() > 48
        || banks
            .windows(2)
            .any(|w| (w[0].field.proj, w[0].field.kind) >= (w[1].field.proj, w[1].field.kind))
    {
        return Err(invalid("slot fields must be ordered and unique"));
    }
    disjoint(banks.iter().map(|b| span(b.data, b.len)))?;
    let mut mask = 0;
    for b in banks {
        if b.field.proj >= 16
            || b.field.kind > 2
            || b.field.dtype > 7
            || b.nbytes > b.stride
            || b.stride
                .checked_mul(layer.capacity() - 1)
                .and_then(|n| n.checked_add(b.nbytes))
                .is_none_or(|required| required > b.len)
        {
            return Err(invalid("invalid slot buffer layout"));
        }
        mask |= 1 << b.field.proj;
    }
    Ok(mask)
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_bank_fetch_and_commit(
    bank: *const Bank,
    client: *const Client,
    bank_layer: u16,
    wire_layer: u16,
    experts: *const u32,
    slots: *const u32,
    count: usize,
    fields: *const SlotField,
    field_count: usize,
) -> i32 {
    run(|| {
        let bank = handle(bank)?;
        let client = handle(client)?;
        let mut layer = bank.layer(bank_layer)?;
        let misses: Vec<_> = input(experts, count)?
            .iter()
            .copied()
            .zip(input(slots, count)?.iter().copied())
            .collect();
        layer.validate_reservations(&misses)?;
        let fields = input(fields, field_count)?;
        let mask = check_layout(&layer, fields)?;
        fetch(bank, client, wire_layer, mask, fields, &misses)?;
        layer.commit_reserved(&misses);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn tb_paged_ensure_and_fetch(
    bank: *const Bank,
    client: *const Client,
    bank_layer: u16,
    wire_layer: u16,
    ids: *const u32,
    count: usize,
    fields: *const SlotField,
    field_count: usize,
    out_slots: *mut u32,
) -> i32 {
    run(|| {
        span(out_slots, count)?;
        let bank = handle(bank)?;
        let client = handle(client)?;
        let mut layer = bank.layer(bank_layer)?;
        let banks = input(fields, field_count)?;
        let mask = check_layout(&layer, banks)?;
        // The combined API permits the IDs and output slots to share a buffer.
        let (src, dst) = (span(ids, count)?, span(out_slots, count)?);
        let ids = input(ids, count)?;
        if (src.1 <= dst.0 || dst.1 <= src.0)
            && layer.try_pin_hits(ids, |i, slot| out_slots.add(i).write(slot))?
        {
            bank.record_hits(count);
            return Ok(0);
        }
        let plan = layer.plan(ids)?;
        bank.record_plan(&plan);
        if !plan.misses.is_empty() {
            // Reserve and fetch while holding the layer lock. A different layer can
            // page in concurrently, and existing pins keep their individual slices intact.
            let result = fetch(bank, client, wire_layer, mask, banks, &plan.misses);
            if let Err(error) = result {
                layer.abort(&plan);
                return Err(error);
            }
            layer
                .commit(&plan.misses)
                .expect("fetch owns all reservations");
        }
        for (i, &slot) in plan.slots.iter().enumerate() {
            out_slots.add(i).write(slot);
        }
        Ok(0)
    })
}

unsafe fn fetch(
    bank: &Bank,
    client: &Client,
    layer: u16,
    mask: u16,
    banks: &[SlotField],
    misses: &[(u32, u32)],
) -> Result<()> {
    let disk = bank.disk.read().unwrap();
    let mut pending = Vec::new();
    let mut nvme_hits = 0;
    for &(expert, slot) in misses {
        let mut parts: Vec<_> = banks
            .iter()
            .map(|b| {
                // Layout is checked, each slot is uniquely reserved, and fields do not overlap.
                let data = b.data.wrapping_add(slot as usize * b.stride);
                buffer(data, b.nbytes)
            })
            .collect();
        if disk
            .as_ref()
            .is_some_and(|cache| cache.load(layer, expert, &mut parts))
        {
            nvme_hits += 1;
        } else {
            pending.push((expert, parts));
        }
    }
    let transfer = if pending.is_empty() {
        None
    } else {
        let fields: Vec<_> = banks.iter().map(|b| b.field).collect();
        let ids: Vec<_> = pending.iter().map(|(expert, _)| *expert).collect();
        let mut destinations: Vec<_> = pending
            .iter_mut()
            .flat_map(|(_, fields)| fields.iter_mut().map(|part| &mut **part))
            .collect();
        let transfer = client.experts(layer, mask, &ids, &fields, &mut destinations)?;
        if let Some(cache) = disk.as_ref() {
            for (expert, fields) in pending {
                cache.enqueue(layer, expert, &fields);
            }
        }
        transfer
    };
    bank.record_fetch(nvme_hits, transfer);
    Ok(())
}
