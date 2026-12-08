"""Zero-GIL TBMOE transport and page tables backed by the native C ABI."""

import ctypes as C
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import threading
import weakref

import numpy as np

from . import protocol as p
from ._arrays import mx
from .cache import _CompletedReaders, _bank_layout, _flush_slot_readers, _slot_storage
from .client import EngramComponent, ExpertSlab, TbWeightClient, _Range, _endpoint

_PTR = C.c_void_p
_SIZE = C.c_size_t
_U8, _U16, _U32, _U64 = C.c_uint8, C.c_uint16, C.c_uint32, C.c_uint64
_POLICIES = {"lru": 0, "lfu": 1, "slru": 2}


class _Field(C.Structure):
    _fields_ = [("proj", _U16), ("kind", _U8), ("dtype", _U8)]


class _Component(C.Structure):
    _fields_ = [("kind", _U8), ("dtype", _U8), ("row_bytes", _U32)]


class _SlabRange(C.Structure):
    _fields_ = [("key", _U32), ("offset", _U64), ("size", _U64)]


class _Buffer(C.Structure):
    _fields_ = [("data", _PTR), ("size", _SIZE)]


class _SlotField(C.Structure):
    _fields_ = [("field", _Field), ("data", _PTR), ("size", _SIZE),
                ("stride", _SIZE), ("slot_bytes", _SIZE)]


class _ServerStats(C.Structure):
    _fields_ = [(name, _U64) for name in (
        "bytes_served", "expert_reqs", "engram_reqs", "prefetch_reqs", "avg_pread_us")]


class _TransferStats(C.Structure):
    _fields_ = [(name, _U64) for name in (
        "bytes_fetched", "fetched_experts", "fetch_ns_total", "fetch_calls",
        "p50_fetch_ns", "p99_fetch_ns", "p50_engram_ns", "p99_engram_ns", "engram_bytes_fetched",
        "nvme_hits", "nvme_misses", "nvme_bytes_read", "nvme_bytes_written", "nvme_evictions",
        "nvme_used_bytes")]


class _BankStats(C.Structure):
    _fields_ = [(name, _U64) for name in (
        "hits", "misses", "evictions", "bytes_fetched", "fetch_ns_total",
        "fetch_calls", "prefetch_enqueued", "nvme_hits", "p50_fetch_ns", "p99_fetch_ns")]


def _library():
    package = Path(__file__).resolve().parent
    override = os.environ.get("TBMOE_CLIENT_LIB")
    filename = "libtbmoe_client.dylib"
    paths = [Path(override).expanduser()] if override else [
        package.parents[1] / "client-rs" / "target" / "release" / filename,
        package / filename,
        package / "lib" / filename,
    ]
    errors = []
    for path in paths:
        try:
            lib = C.CDLL(str(path))
            break
        except OSError as error:
            errors.append(str(error))
    else:
        raise OSError("could not load the native TBMOE client\n" + "\n".join(errors))

    sigs = {
        "tb_client_create": (_PTR, _PTR, _SIZE, _U32, _U32, _U8),
        "tb_client_destroy": (None, _PTR),
        "tb_client_last_error": (_SIZE, _PTR, _PTR, _SIZE),
        "tb_client_hello_json_ex": (C.c_int, _PTR, _PTR, _SIZE, C.POINTER(_SIZE), _U32, _U8),
        "tb_client_get_experts_scatter": (C.c_int, _PTR, _U16, _U16, C.POINTER(_U32), _SIZE,
                                          C.POINTER(_Field), _SIZE, C.POINTER(_Buffer), _SIZE),
        "tb_client_get_engram_scatter": (C.c_int, _PTR, _U16, _U16, C.POINTER(_U64), _SIZE,
                                         _U8, C.POINTER(_Component), C.POINTER(_Buffer), _SIZE),
        "tb_client_get_slabs_scatter": (C.c_int, _PTR, C.POINTER(_SlabRange), C.POINTER(_Buffer), _SIZE),
        "tb_client_prefetch_async": (C.c_int, _PTR, _U8, _U16, C.POINTER(_U64), _SIZE),
        "tb_client_prefetch_ack": (C.c_int, _PTR, _U8, _U16, C.POINTER(_U64), _SIZE),
        "tb_client_ping_stats": (C.c_int, _PTR, C.POINTER(_ServerStats)),
        "tb_client_transfer_stats_ex": (C.c_int, _PTR, C.POINTER(_TransferStats)),
        "tb_client_set_nvme_cache": (C.c_int, _PTR, _PTR, _SIZE, _U64, _U64),
        "tb_client_flush_nvme": (C.c_int, _PTR),
        "tb_paged_bank_create_layout": (_PTR, C.POINTER(_U32), _SIZE, _U32, _U32),
        "tb_paged_bank_destroy": (None, _PTR),
        "tb_paged_bank_set_nvme_cache": (C.c_int, _PTR, _PTR, _SIZE),
        "tb_paged_bank_flush_nvme": (C.c_int, _PTR),
        "tb_paged_bank_try_pin_hits": (C.c_int, _PTR, _U16, _PTR, _SIZE, _PTR),
        "tb_paged_bank_plan_and_pin": (C.c_int, _PTR, _U16, _PTR, _SIZE, _PTR, _PTR, _PTR,
                                       C.POINTER(_SIZE)),
        "tb_paged_bank_rollback_misses": (C.c_int, _PTR, _U16, _PTR, _SIZE),
        "tb_paged_bank_fetch_and_commit": (C.c_int, _PTR, _PTR, _U16, _U16, _PTR, _PTR, _SIZE,
                                           C.POINTER(_SlotField), _SIZE),
        "tb_paged_bank_unpin": (C.c_int, _PTR, _U16, _PTR, _SIZE),
        "tb_paged_bank_stats": (C.c_int, _PTR, C.POINTER(_BankStats)),
        "tb_paged_bank_prefetch_layer_async": (C.c_int, _PTR, _PTR, _U16, _U16,
                                               C.POINTER(_U64), _SIZE),
        "tb_paged_ensure_and_fetch": (C.c_int, _PTR, _PTR, _U16, _U16, _PTR, _SIZE,
                                      C.POINTER(_SlotField), _SIZE, _PTR),
    }
    for name, (returns, *args) in sigs.items():
        try:
            fn = getattr(lib, name)
        except AttributeError as exc:
            raise OSError(f"native TBMOE library is missing {name}") from exc
        fn.restype = returns
        fn.argtypes = args
    return lib


def _error(lib, handle=None):
    out = C.create_string_buffer(1024)
    lib.tb_client_last_error(handle, out, len(out))
    return out.value.decode(errors="replace") or "native TBMOE call failed"


def _check(lib, handle, status, opcode=None):
    if status == 0:
        return
    if 1 <= status <= 5 and opcode is not None:
        raise p.RemoteError(status, opcode)
    raise p.ProtocolError(_error(lib, handle))


class _Lifetime:
    def __init__(self, handle, destroy):
        self._handle = handle
        self._condition = threading.Condition()
        self._leases = {}
        self._closing = False
        self._finalize = weakref.finalize(self, destroy, handle)

    @contextmanager
    def lease(self):
        tid = threading.get_ident()
        with self._condition:
            if self._closing:
                raise RuntimeError("native TBMOE handle is closed")
            self._leases[tid] = self._leases.get(tid, 0) + 1
        try:
            yield self._handle
        finally:
            with self._condition:
                self._leases[tid] -= 1
                if not self._leases[tid]:
                    del self._leases[tid]
                self._condition.notify_all()

    def close(self):
        with self._condition:
            if threading.get_ident() in self._leases:
                raise RuntimeError("cannot close a native TBMOE handle from its active operation")
            if self._closing:
                self._condition.wait_for(lambda: not self._finalize.alive)
                return
            self._closing = True
            self._condition.wait_for(lambda: not self._leases)
            self._finalize()
            self._condition.notify_all()


def _uint(value, bits):
    value = operator.index(value)
    if not 0 <= value < 1 << bits:
        raise ValueError(f"value is outside unsigned {bits}-bit range")
    return value


def _ids(values, ctype, bits):
    values = tuple(_uint(value, bits) for value in values)
    return values, (ctype * len(values))(*values)


def _destinations(meta, destinations):
    if destinations is not None and not callable(destinations) and len(destinations) != len(meta):
        # A mapping can use the same key for each occurrence of a repeated expert.
        keys = getattr(destinations, "keys", None)
        if keys is None or set(keys()) != {item.key for item in meta}:
            raise ValueError("destination count does not match response fields")
    output, views, descriptors = [], [], []
    for i, item in enumerate(meta):
        if destinations is None:
            dst = bytearray(item.nbytes)
        elif callable(destinations):
            dst = destinations(item)
        elif hasattr(destinations, "keys"):
            dst = destinations[item.key]
        else:
            dst = destinations[i]
        view = p.writable_bytes(dst)
        if view.nbytes != item.nbytes:
            raise ValueError(f"expected destination of {item.nbytes} bytes, got {view.nbytes}")
        address = C.addressof(_U8.from_buffer(view)) if view.nbytes else None
        descriptors.append(_Buffer(address, view.nbytes))
        output.append(dst)
        views.append(view)
    return output, views, (_Buffer * len(descriptors))(*descriptors)


def _scatter(meta, destinations, receive):
    output, views, descriptors = _destinations(meta, destinations)
    spans = sorted((item.data, item.data + item.size) for item in descriptors if item.size)
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
        # Keep ordered writes for the Python API when caller buffers alias.
        _, staged, descriptors = _destinations(meta, None)
        receive(descriptors)
        for view, source in zip(views, staged):
            view[:] = source
    else:
        receive(descriptors)
    return output


def _struct_dict(obj):
    return {name: getattr(obj, name) for name, _ in obj._fields_}


def _wire_stats(values, nbytes):
    return {
        "wire_gbps": nbytes * 8 / values.fetch_ns_total if values.fetch_ns_total else 0.0,
        "p50_fetch_ms": values.p50_fetch_ns / 1e6,
        "p99_fetch_ms": values.p99_fetch_ns / 1e6,
    }


class _ClientTelemetry:
    def __init__(self, client):
        self._client = weakref.proxy(client)

    def snapshot(self):
        values = self._client._stats()
        stats = _struct_dict(values)
        stats.update(_wire_stats(values, values.bytes_fetched - values.engram_bytes_fetched))
        stats.update(miss_count=values.fetched_experts, engram_rtt_ms=values.p50_engram_ns / 1e6,
                     p99_engram_rtt_ms=values.p99_engram_ns / 1e6)
        return stats


class RustTbWeightClient:
    """Persistent IPv4/IPv6 connections and direct native scatter receives."""

    get_shard_headers = TbWeightClient.get_shard_headers
    get_experts = TbWeightClient.get_experts
    get_engram = TbWeightClient.get_engram
    get_slabs = TbWeightClient.get_slabs

    def __init__(self, endpoint="127.0.0.1:9555", *, streams=4, timeout=30.0, verify=False,
                 nvme_cache_dir=None, nvme_max_bytes=None, nvme_max_entry_bytes=32 * 1024 * 1024):
        self.endpoint = _endpoint(endpoint)
        self.timeout, self.verify = timeout, verify
        host, port = self.endpoint
        address = (f"[{host}]:{port}" if ":" in host else f"{host}:{port}").encode()
        self._lib = _library()
        timeout_ms = _uint(math.ceil(timeout * 1000), 32)
        handle = self._lib.tb_client_create(address, len(address), _uint(streams, 32),
                                             timeout_ms, bool(verify))
        if not handle:
            raise ValueError(_error(self._lib))
        self._lifetime = _Lifetime(handle, self._lib.tb_client_destroy)
        if nvme_cache_dir:
            try:
                path = os.fsencode(Path(nvme_cache_dir).expanduser())
                limit = 64 * 1024**3 if nvme_max_bytes is None else nvme_max_bytes
                self._invoke("tb_client_set_nvme_cache", path, len(path), _uint(limit, 64),
                             _uint(nvme_max_entry_bytes, 64))
            except BaseException:
                self._lifetime.close()
                raise
        self._background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tb-engram")
        self._background_slots = threading.BoundedSemaphore(16)
        self._manifest_lock = threading.Lock()
        self._manifest = None
        self.telemetry = _ClientTelemetry(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._background.shutdown(wait=True, cancel_futures=True)
        self._lifetime.close()

    def flush_nvme(self):
        self._invoke("tb_client_flush_nvme")

    def _invoke(self, name, *args, opcode=None):
        with self._lifetime.lease() as handle:
            status = getattr(self._lib, name)(handle, *args)
            _check(self._lib, handle, status, opcode)

    def hello(self, client_flags=0, *, refresh=False):
        client_flags = _uint(client_flags, 32)
        with self._manifest_lock, self._lifetime.lease() as handle:
            if self._manifest is None or refresh or client_flags:
                fetch = self._lib.tb_client_hello_json_ex
                length = _SIZE()
                status = fetch(handle, None, 0, C.byref(length), client_flags, bool(refresh))
                if status != 7:
                    _check(self._lib, handle, status, p.Opcode.HELLO)
                out = C.create_string_buffer(length.value)
                _check(self._lib, handle, fetch(handle, out, len(out), C.byref(length), 0, 0),
                       p.Opcode.HELLO)
                self._manifest = json.loads(out.raw[:length.value])
            return self._manifest

    def get_experts_into(self, layer, expert_ids, destinations, proj_mask=0xFFFF):
        layer, mask = _uint(layer, 16), _uint(proj_mask, 16)
        ids, native_ids = _ids(expert_ids, _U32, 32)
        fields = [f for desc in self.hello()["layers"] if desc["layer_id"] == layer
                  for f in desc["tensors"] if mask & (1 << f["proj_id"])]
        spec = (_Field * len(fields))(*(_Field(f["proj_id"], f["field_kind"], f["dtype_id"])
                                          for f in fields))
        meta, offset = [], 0
        for expert in ids:
            for field in fields:
                size = field["bytes_per_expert"]
                meta.append(ExpertSlab(layer, field["proj_id"], expert, field["field_kind"],
                                       p.Dtype(field["dtype_id"]), offset, size))
                offset = p.align64(offset + size)
        def receive(buffers):
            self._invoke("tb_client_get_experts_scatter", layer, mask, native_ids, len(ids),
                         spec, len(spec), buffers, len(buffers), opcode=p.Opcode.GET_EXPERTS)

        return list(zip(meta, _scatter(meta, destinations, receive)))

    def get_engram_into(self, table, rows, destinations, comp_mask=0xFFFF, *, dedupe=False):
        table, mask = _uint(table, 16), _uint(comp_mask, 16)
        rows, native_rows = _ids(rows, _U64, 64)
        count = len(set(rows)) if dedupe else len(rows)
        fields = [f for desc in self.hello()["engram_tables"] if desc["table_id"] == table
                  for f in desc["components"] if mask & (1 << f["comp_kind"])]
        meta, offset = [], 0
        components = (_Component * len(fields))()
        for i, f in enumerate(fields):
            row_bytes = f["row_bytes"]
            size = row_bytes * count
            meta.append(EngramComponent(f["comp_kind"], p.Dtype(f["dtype_id"]), row_bytes, offset, size))
            components[i] = _Component(f["comp_kind"], f["dtype_id"], row_bytes)
            offset += size
        def receive(buffers):
            self._invoke("tb_client_get_engram_scatter", table, mask, native_rows, len(rows), bool(dedupe),
                         components, buffers, len(fields), opcode=p.Opcode.GET_ENGRAM)

        output = _scatter(meta, destinations, receive)
        return {item.comp_kind: dst for item, dst in zip(meta, output)}

    def get_slabs_into(self, ranges, destinations):
        ranges = [(_uint(key, 32), _uint(offset, 64), _uint(size, 64)) for key, offset, size in ranges]
        spec = (_SlabRange * len(ranges))(*(_SlabRange(*item) for item in ranges))
        meta, offset = [], 0
        for i, (_, _, size) in enumerate(ranges):
            meta.append(_Range(i, offset, size))
            offset += size
        def receive(buffers):
            self._invoke("tb_client_get_slabs_scatter", spec, buffers, len(buffers),
                         opcode=p.Opcode.GET_SLABS)

        return _scatter(meta, destinations, receive)

    def _enqueue_prefetch(self, kind, target, ids):
        _, native = _ids(ids, _U64, 64)
        target = _uint(target, 16)
        with self._lifetime.lease() as handle:
            status = self._lib.tb_client_prefetch_async(handle, kind, target, native, len(native))
            if status == 6:
                return False
            _check(self._lib, handle, status, p.Opcode.PREFETCH)
            return True

    def _prefetch(self, kind, target, ids, ack):
        if not ack:
            self._enqueue_prefetch(kind, target, ids)
            return None
        _, native = _ids(ids, _U64, 64)
        self._invoke("tb_client_prefetch_ack", kind, _uint(target, 16), native, len(native),
                     opcode=p.Opcode.PREFETCH)
        return True

    def prefetch_experts(self, layer, ids, *, ack=False):
        return self._prefetch(0, layer, ids, ack)

    def prefetch_engram(self, table, rows, *, ack=False):
        return self._prefetch(1, table, rows, ack)

    def submit_prefetch(self, fn, *args):
        if fn == self.prefetch_experts or fn == self.prefetch_engram:
            if not self._enqueue_prefetch(int(fn == self.prefetch_engram), *args):
                return None
            submitted = Future()
            submitted.set_result(None)
            return submitted
        # RemoteEngramTable can submit a fetch-and-decode callback as well.
        return TbWeightClient.submit_prefetch(self, fn, *args)

    def ping_stats(self):
        stats = _ServerStats()
        self._invoke("tb_client_ping_stats", C.byref(stats), opcode=p.Opcode.PING)
        return _struct_dict(stats)

    def stats(self):
        return self.telemetry.snapshot()

    def _stats(self):
        stats = _TransferStats()
        self._invoke("tb_client_transfer_stats_ex", C.byref(stats))
        return stats


@dataclass
class _LayerStorage:
    native_layer: int
    num_experts: int
    host: dict
    compute: dict
    descriptors: dict
    fields: object
    slot_readers: dict = field(default_factory=dict)
    reader_lock: object = field(default_factory=threading.Lock)
    page_lock: object = field(default_factory=threading.RLock)


class RustPagedExpertBank(_CompletedReaders):
    """Preallocated unified-RAM slots with Rust eviction, pinning and scatter."""

    def __init__(self, client, cache_gb=None, *, k_slots=None, nvme_cache_dir=None,
                 use_mlx=None, policy="lru", layer_ids=None):
        if policy not in _POLICIES:
            raise ValueError("policy must be lru, lfu or slru")
        self.client, self.policy = client, policy
        self.manifest = client.hello()
        self.use_mlx = mx is not None if use_mlx is None else use_mlx
        if self.use_mlx and mx is None:
            raise RuntimeError("MLX is unavailable")
        layers, self.k_slots, self.allocated_bytes = _bank_layout(
            self.manifest, cache_gb, k_slots, layer_ids)
        self._lib = client._lib
        _, counts = _ids((layer["num_experts"] for layer in layers), _U32, 32)
        handle = self._lib.tb_paged_bank_create_layout(counts, len(counts), self.k_slots,
                                                       _POLICIES[policy])
        if not handle:
            raise ValueError(_error(self._lib))
        self._lifetime = _Lifetime(handle, self._lib.tb_paged_bank_destroy)
        self.nvme_cache_dir = None
        if nvme_cache_dir is not None:
            identity = self.manifest.get("checkpoint_id")
            if not identity:
                identity = json.dumps((client.endpoint, self.manifest), sort_keys=True)
            key = hashlib.sha256(identity.encode()).hexdigest()
            self.nvme_cache_dir = Path(nvme_cache_dir) / key
            path = os.fsencode(self.nvme_cache_dir)
            _check(self._lib, None, self._lib.tb_paged_bank_set_nvme_cache(handle, path, len(path)))
        self.layers = {}
        self._transition_lock = threading.Lock()
        for dense_id, desc in enumerate(layers):
            experts = desc["num_experts"]
            host, compute, descriptors = _slot_storage(desc, min(self.k_slots, experts), self.use_mlx)
            fields = [
                _SlotField(_Field(*key, descriptors[key]["dtype_id"]), host[key].ctypes.data,
                           host[key].nbytes, host[key].strides[0], descriptors[key]["bytes_per_expert"])
                for key in sorted(host)
            ]
            self.layers[desc["layer_id"]] = _LayerStorage(
                dense_id, experts, host, compute, descriptors, (_SlotField * len(fields))(*fields))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._lifetime.close()

    def flush_nvme(self):
        with self._lifetime.lease() as bank:
            _check(self._lib, None, self._lib.tb_paged_bank_flush_nvme(bank))

    def _plan_and_fetch(self, bank, client, layer, state, ids, slots, before_overwrite):
        native = state.native_layer
        status = self._lib.tb_paged_bank_try_pin_hits(
            bank, native, ids.ctypes.data, ids.size, slots.ctypes.data)
        if status != 8:  # CACHE_MISS
            _check(self._lib, None, status)
            return
        miss_experts = np.empty(ids.size, dtype=np.uint32)
        miss_slots = np.empty_like(miss_experts)
        count = _SIZE()
        status = self._lib.tb_paged_bank_plan_and_pin(
            bank, native, ids.ctypes.data, ids.size, slots.ctypes.data,
            miss_experts.ctypes.data, miss_slots.ctypes.data, C.byref(count))
        if status == -2:
            raise ValueError(_error(self._lib))
        _check(self._lib, None, status)
        if not count.value:
            return

        victims = miss_slots[:count.value]
        try:
            if self.use_mlx:
                _flush_slot_readers(state, victims)
            if before_overwrite is not None:
                before_overwrite(victims.tolist())
            status = self._lib.tb_paged_bank_fetch_and_commit(
                bank, client, native, layer, miss_experts.ctypes.data, victims.ctypes.data,
                count.value, state.fields, len(state.fields))
            _check(self._lib, client, status, p.Opcode.GET_EXPERTS)
        except BaseException:
            _check(self._lib, None, self._lib.tb_paged_bank_rollback_misses(
                bank, native, victims.ctypes.data, count.value))
            hits = slots[~np.isin(slots, victims)]
            self._unpin(bank, state, hits)
            raise

    def _unpin(self, bank, state, slots):
        _check(self._lib, None, self._lib.tb_paged_bank_unpin(
            bank, state.native_layer, slots.ctypes.data, slots.size))

    @contextmanager
    def pinned_batch(self, layer, expert_ids, *, before_overwrite=None):
        state = self.layers[layer]
        ids = np.asarray(expert_ids)
        if ids.size:
            if ids.dtype.kind not in "iu":
                values, _ = _ids(ids.flat, _U32, 32)
                ids = np.asarray(values, dtype=np.uint32).reshape(ids.shape)
            if np.any(ids < 0) or np.any(ids >= state.num_experts):
                raise IndexError("expert id outside layer")
        flat = np.ascontiguousarray(ids, dtype=np.uint32)
        slots = np.empty(ids.shape, dtype=np.uint32)
        with self._lifetime.lease() as bank:
            # Serialize split reservations through commit, while allowing
            # concurrent consumers to hold pins on already acquired slots.
            with state.page_lock, self.client._lifetime.lease() as client:
                if self.use_mlx or before_overwrite is not None:
                    self._plan_and_fetch(bank, client, layer, state, flat, slots, before_overwrite)
                else:
                    status = self._lib.tb_paged_ensure_and_fetch(
                        bank, client, state.native_layer, layer, flat.ctypes.data, flat.size,
                        state.fields, len(state.fields), slots.ctypes.data)
                    if status == -2:
                        raise ValueError(_error(self._lib, client))
                    _check(self._lib, client, status, p.Opcode.GET_EXPERTS)
            slots.setflags(write=False)
            try:
                yield slots.view()
            finally:
                self._unpin(bank, state, slots)

    pinned = pinned_batch

    def ensure_and_remap(self, layer, expert_ids):
        with self.pinned_batch(layer, expert_ids) as slots:
            return slots

    def prefetch_next(self, layer, ids):
        state = self.layers.get(layer)
        if state is None:
            return
        _, native = _ids(ids, _U64, 64)
        with self._lifetime.lease() as bank, self.client._lifetime.lease() as client:
            status = self._lib.tb_paged_bank_prefetch_layer_async(
                bank, client, state.native_layer, layer, native, len(native))
            if status != 6:
                _check(self._lib, client, status, p.Opcode.PREFETCH)

    def stats(self):
        values = _BankStats()
        with self._lifetime.lease() as bank:
            _check(self._lib, None, self._lib.tb_paged_bank_stats(bank, C.byref(values)))
        stats = _struct_dict(values)
        total = values.hits + values.misses
        stats.update(hit_rate=values.hits / total if total else 0.0)
        stats.update(_wire_stats(values, values.bytes_fetched))
        return stats

    @property
    def hit_rate(self):
        return self.stats()["hit_rate"]

    @property
    def wire_gbps(self):
        return self.stats()["wire_gbps"]

    @property
    def p50_fetch_ms(self):
        return self.stats()["p50_fetch_ms"]

    @property
    def p99_fetch_ms(self):
        return self.stats()["p99_fetch_ms"]
