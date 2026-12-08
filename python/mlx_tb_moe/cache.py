"""Fixed-size paged expert slot banks with a positional disk spill tier."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import operator
import os
from pathlib import Path
import tempfile
import threading
import time

import numpy as np

from ._arrays import allocate, layout, mx
from .client import Telemetry
from .protocol import ProtocolError, writable_bytes


@dataclass
class LayerSlots:
    expert_to_slot: list
    slot_to_expert: list
    slot_clock: list
    host: dict
    compute: dict
    descriptors: dict
    lock: object
    clock: int = 0
    slot_readers: dict = field(default_factory=dict)
    reader_lock: object = field(default_factory=threading.Lock)


def _flush_slot_readers(state, slots):
    with state.reader_lock:
        dirty = {id(reader): reader for slot in slots for reader in state.slot_readers.get(slot, ())}
        if dirty:
            mx.eval(*dirty.values())
            for slot in slots:
                state.slot_readers.pop(slot, None)


class _CompletedReaders:
    _last_layer = None

    def clear_completed_readers(self, current_layer=None):
        """Release readers after the decoder has evaluated through the next router."""
        with self._transition_lock:
            previous = self._last_layer
            if current_layer is None:
                completed = self.layers.values()
            elif previous is None or current_layer == previous:
                completed = ()
            elif current_layer > previous:
                completed = (self.layers[previous],)
            else:
                completed = (state for layer, state in self.layers.items() if layer >= current_layer)
            for state in completed:
                with state.reader_lock:
                    state.slot_readers.clear()
            self._last_layer = current_layer


def _bank_layout(manifest, cache_gb, k_slots, layer_ids):
    layers = manifest["layers"]
    if layer_ids is not None:
        selected = set(layer_ids)
        layers = [layer for layer in layers if layer["layer_id"] in selected]
        if len(layers) != len(selected):
            raise ValueError("unknown expert layer")
    if not layers:
        raise ValueError("checkpoint contains no routed experts")
    per_slot = sum(layer["bytes_per_expert"] for layer in layers)
    limit = int(cache_gb * 1024**3) if cache_gb is not None else None
    if k_slots is None:
        if limit is None:
            raise ValueError("set cache_gb or k_slots")
        k_slots = limit // per_slot
    k_slots = operator.index(k_slots)
    if k_slots < 1:
        raise ValueError("cache budget cannot hold one slot per layer")
    k_slots = min(k_slots, max(layer["num_experts"] for layer in layers))
    allocated = sum(min(k_slots, d["num_experts"]) * d["bytes_per_expert"] for d in layers)
    if limit is not None and allocated > limit:
        raise ValueError("requested slots exceed cache_gb")
    return layers, k_slots, allocated


def _slot_storage(descriptor, slots, use_mlx):
    host, compute, fields = {}, {}, {}
    for field in descriptor["tensors"]:
        key = field["proj_id"], field["field_kind"]
        dt, shape = layout(field["dtype"], field["shape"], field["bytes_per_expert"])
        dtype = field["dtype"] if dt.kind != "u" or dt.itemsize != 1 else "U8"
        host[key], owner = allocate((slots, *shape), dtype, use_mlx=use_mlx)
        compute[key] = owner if owner is not None else host[key]
        fields[key] = field
    return host, compute, fields


class PagedExpertBank(_CompletedReaders):
    def __init__(self, client, cache_gb=None, *, k_slots=None, nvme_cache_dir=None,
                 use_mlx=None, layer_ids=None):
        self.client = client
        self.manifest = client.hello()
        self.use_mlx = mx is not None if use_mlx is None else use_mlx
        if self.use_mlx and mx is None:
            raise RuntimeError("MLX is unavailable")
        layers, self.k_slots, self.allocated_bytes = _bank_layout(
            self.manifest, cache_gb, k_slots, layer_ids)

        self.nvme_cache_dir = None
        if nvme_cache_dir is not None:
            # The serving endpoint and manifest identify the immutable checkpoint.
            descriptor = (getattr(client, "endpoint", None), self.manifest)
            key = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
            self.nvme_cache_dir = Path(nvme_cache_dir) / key
            self.nvme_cache_dir.mkdir(parents=True, exist_ok=True)
        self.layers = {}
        self._transition_lock = threading.Lock()
        self.hits = self.misses = self.nvme_hits = self.evictions = self.bytes_fetched = 0
        self._stats_lock = threading.Lock()
        self._telemetry = Telemetry()
        for descriptor in layers:
            n_experts = descriptor["num_experts"]
            slots = min(self.k_slots, n_experts)
            host, compute, fields = _slot_storage(descriptor, slots, self.use_mlx)
            self.layers[descriptor["layer_id"]] = LayerSlots(
                [-1] * n_experts, [-1] * slots, [0] * slots,
                host, compute, fields, threading.RLock(),
            )

    def _nvme_path(self, layer, expert):
        return self.nvme_cache_dir / f"{layer}-{expert}.slab"

    def _load(self, layer, expert, views):
        if self.nvme_cache_dir is None:
            return False
        path = self._nvme_path(layer, expert)
        try:
            with path.open("rb", buffering=0) as source:
                if os.fstat(source.fileno()).st_size != sum(v.nbytes for v in views):
                    return False
                for view in views:
                    while view:
                        received = source.readinto(view)
                        if not received:
                            return False
                        view = view[received:]
            return True
        except OSError:
            return False

    def _store(self, layer, expert, views):
        if self.nvme_cache_dir is None:
            return
        path = self._nvme_path(layer, expert)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temp = Path(target.name)
                for view in views:
                    target.write(view)
            temp.replace(path)
        except OSError:
            # The disk tier is opportunistic and may be full or unavailable.
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def ensure_and_remap(self, layer, expert_ids, *, before_overwrite=None):
        state = self.layers[layer]
        ids = np.asarray(expert_ids)
        with state.lock:
            flat = tuple(operator.index(i) for i in ids.flat)
            if any(i < 0 or i >= len(state.expert_to_slot) for i in flat):
                raise IndexError("expert id outside layer")
            active = tuple(dict.fromkeys(flat))
            if len(active) > len(state.slot_to_expert):
                raise ValueError("active expert batch exceeds layer slot capacity")
            slot_ids = [state.expert_to_slot[i] for i in flat]
            misses = [i for i in active if state.expert_to_slot[i] == -1]
            hit_count = sum(slot >= 0 for slot in slot_ids)
            with self._stats_lock:
                self.hits += hit_count
                self.misses += len(slot_ids) - hit_count
            if misses:
                self._page_in(layer, state, misses, {slot for slot in slot_ids if slot >= 0},
                              before_overwrite)
                slot_ids = [state.expert_to_slot[i] for i in flat]
            for slot in slot_ids:
                state.clock += 1
                state.slot_clock[slot] = state.clock
            return np.asarray(slot_ids, dtype=np.uint32).reshape(ids.shape)

    def _page_in(self, layer, state, misses, protected, before_overwrite):
        candidates = sorted((i for i in range(len(state.slot_to_expert)) if i not in protected),
                            key=lambda i: (state.slot_to_expert[i] >= 0, state.slot_clock[i]))
        slots = candidates[:len(misses)]
        if self.use_mlx:
            _flush_slot_readers(state, slots)
        if before_overwrite is not None:
            before_overwrite(slots)
        pending, destinations = {}, {}
        evicted = nvme = 0
        for expert, slot in zip(misses, slots):
            victim = state.slot_to_expert[slot]
            if victim >= 0:
                state.expert_to_slot[victim] = -1
                evicted += 1
            state.slot_to_expert[slot] = -1
            views = {(expert, *field): writable_bytes(bank[slot:slot + 1])
                     for field, bank in state.host.items()}
            if self._load(layer, expert, views.values()):
                state.expert_to_slot[expert] = slot
                state.slot_to_expert[slot] = expert
                nvme += 1
            else:
                pending[expert] = slot
                destinations.update(views)
        with self._stats_lock:
            self.evictions += evicted
            self.nvme_hits += nvme
        if not pending:
            return
        start = time.perf_counter()
        received = set()

        def destination(meta):
            field = state.descriptors.get((meta.proj_id, meta.field_kind))
            if (meta.key not in destinations or meta.key in received
                    or field["dtype_id"] != meta.dtype_id):
                raise ProtocolError("unexpected expert slab for slot bank")
            received.add(meta.key)
            return destinations[meta.key]

        self.client.get_experts_into(layer, pending, destination)
        if received != destinations.keys():
            raise ProtocolError("expert response omitted slot fields")
        nbytes = sum(view.nbytes for view in destinations.values())
        self._telemetry.record(nbytes, time.perf_counter() - start, experts=len(pending))
        with self._stats_lock:
            self.bytes_fetched += nbytes
        for expert, slot in pending.items():
            state.expert_to_slot[expert] = slot
            state.slot_to_expert[slot] = expert
            self._store(layer, expert, (destinations[(expert, *key)] for key in state.host))

    @contextmanager
    def pinned(self, layer, expert_ids, *, before_overwrite=None):
        with self.layers[layer].lock:
            yield self.ensure_and_remap(layer, expert_ids, before_overwrite=before_overwrite)

    def prefetch_next(self, layer, ids):
        state = self.layers.get(layer)
        if state is None:
            return
        # Prefetch is optional. Skip it if another inference is paging in this layer.
        if not state.lock.acquire(blocking=False):
            return
        try:
            missing = []
            for expert in ids:
                if expert < 0 or expert >= len(state.expert_to_slot):
                    raise IndexError("prefetched expert ID outside layer")
                if state.expert_to_slot[expert] < 0:
                    missing.append(expert)
        finally:
            state.lock.release()
        if missing:
            self.client.submit_prefetch(self.client.prefetch_experts, layer, tuple(missing))

    @property
    def hit_rate(self):
        with self._stats_lock:
            return self.hits / (self.hits + self.misses) if self.hits + self.misses else 0.0

    @property
    def wire_gbps(self):
        return self._telemetry.snapshot()["wire_gbps"]

    @property
    def p50_fetch_ms(self):
        return self._telemetry.snapshot()["p50_fetch_ms"]

    @property
    def p99_fetch_ms(self):
        return self._telemetry.snapshot()["p99_fetch_ms"]

    def stats(self):
        stats = self._telemetry.snapshot()
        with self._stats_lock:
            stats.update(hits=self.hits, misses=self.misses, nvme_hits=self.nvme_hits,
                         evictions=self.evictions, bytes_fetched=self.bytes_fetched,
                         hit_rate=self.hits / (self.hits + self.misses) if self.hits + self.misses else 0.0)
        return stats


ExpertSlotCache = PagedExpertBank
