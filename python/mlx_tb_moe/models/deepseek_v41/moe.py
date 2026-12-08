# SPDX-License-Identifier: Apache-2.0
"""Route experts and page local weights through the native Rust bank.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import ctypes as C
import threading
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_tb_moe.cache import _flush_slot_readers
from mlx_tb_moe.client import Telemetry
from mlx_tb_moe.rust_client import RustPagedExpertBank, _U32, _check, _error, _ids, _library

from .quant import MXFP_BATCH_ROWS, MXSwitchLinear, quantize_activation


class LocalSlruExpertBank(RustPagedExpertBank):
    """Native page tables with positional reads into preallocated MLX slots."""

    def __init__(self, source, config, cache_gb=None, *, k_slots=None, policy="slru", workers=4):
        manifest = source.expert_manifest(config)
        lib = _library()
        commit = lib.tb_paged_bank_commit_misses
        commit.argtypes = [C.c_void_p, C.c_uint16, C.c_void_p, C.c_void_p, C.c_size_t]
        commit.restype = C.c_int
        super().__init__(SimpleNamespace(hello=lambda: manifest, _lib=lib), cache_gb,
                         k_slots=k_slots, use_mlx=True, policy=policy)
        self._source = source
        self._reads = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="expert-pread")
        self._prefetch = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-advise")
        self._pending = None
        self._io_lock = threading.Lock()
        self._advice_calls = 0
        self._local_io = Telemetry()

    def close(self):
        super().close()
        self._prefetch.shutdown(wait=True, cancel_futures=True)
        self._reads.shutdown(wait=True, cancel_futures=True)

    def _read_expert(self, state, expert, slot):
        nbytes = 0
        for field, info in state.descriptors.items():
            name = self.manifest["tensors"][info["key_id"]]["key"]
            size = info["bytes_per_expert"]
            self._source.read_into(name, int(expert) * size, state.host[field][slot:slot + 1])
            nbytes += size
        return nbytes

    def _page_local(self, bank, state, ids, slots, before_overwrite):
        native = state.native_layer
        status = self._lib.tb_paged_bank_try_pin_hits(bank, native, ids.ctypes.data, ids.size,
                                                     slots.ctypes.data)
        if status != 8:
            _check(self._lib, None, status)
            return
        experts = np.empty(ids.size, dtype=np.uint32)
        victims = np.empty_like(experts)
        count = C.c_size_t()
        status = self._lib.tb_paged_bank_plan_and_pin(
            bank, native, ids.ctypes.data, ids.size, slots.ctypes.data,
            experts.ctypes.data, victims.ctypes.data, C.byref(count))
        if status == -2:
            raise ValueError(_error(self._lib))
        _check(self._lib, None, status)
        if not count.value:
            return

        experts, victims = experts[:count.value], victims[:count.value]
        try:
            _flush_slot_readers(state, victims)
            if before_overwrite is not None:
                before_overwrite(victims.tolist())
            start = time.perf_counter_ns()
            if count.value == 1:
                size = self._read_expert(state, experts[0], victims[0])
            else:
                pending = []
                try:
                    for expert, slot in zip(experts, victims):
                        pending.append(self._reads.submit(self._read_expert, state, expert, slot))
                finally:
                    # Even when one read fails, all writes must finish before releasing slots.
                    wait(pending)
                size = sum(future.result() for future in pending)
            _check(self._lib, None, self._lib.tb_paged_bank_commit_misses(
                bank, native, experts.ctypes.data, victims.ctypes.data, count.value))
        except BaseException:
            _check(self._lib, None, self._lib.tb_paged_bank_rollback_misses(
                bank, native, victims.ctypes.data, count.value))
            self._unpin(bank, state, slots[~np.isin(slots, victims)])
            raise
        self._local_io.record(size, (time.perf_counter_ns() - start) / 1e9, experts=count.value)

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
        native_ids = np.ascontiguousarray(ids, dtype=np.uint32)
        slots = np.empty(ids.shape, dtype=np.uint32)
        with self._lifetime.lease() as bank:
            with state.page_lock:
                self._page_local(bank, state, native_ids, slots, before_overwrite)
            slots.setflags(write=False)
            try:
                yield slots.view()
            finally:
                self._unpin(bank, state, slots)

    pinned = pinned_batch

    def prefetch_next(self, layer, ids):
        state = self.layers.get(layer)
        if state is None:
            return
        ids = tuple(dict.fromkeys(ids))
        if any(not 0 <= i < state.num_experts for i in ids):
            raise IndexError("prefetched expert ID outside layer")
        with self._lifetime.lease(), self._io_lock:
            if self._pending is None or self._pending.done():
                self._pending = self._prefetch.submit(self._advise, state, ids)
                self._advice_calls += 1

    def _advise(self, state, ids):
        for info in state.descriptors.values():
            name = self.manifest["tensors"][info["key_id"]]["key"]
            size = info["bytes_per_expert"]
            for expert in ids:
                self._source.advise(name, expert * size, size)

    def stats(self):
        stats = super().stats()
        disk = self._local_io.snapshot()
        for key in ("bytes_fetched", "fetch_calls", "fetch_ns_total", "p50_fetch_ms", "p99_fetch_ms"):
            stats[key] = disk[key]
        stats["disk_gbps"] = disk["wire_gbps"]
        with self._io_lock:
            stats["prefetch_enqueued"] = self._advice_calls
        return stats


class Gate:
    def __init__(self, config, weight, bias, bias_vl=None, *, top_k=None):
        self.config = config
        self.weight, self.bias, self.bias_vl = weight, bias, bias_vl
        self.top_k = config.top_k if top_k is None else top_k

    def __call__(self, x, image_mask=None):
        raw = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sqrt(mx.logaddexp(raw, 0.0))
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            bias = mx.where(image_mask[..., None], self.bias_vl, bias)
        ids = mx.argsort(-(scores + bias), axis=-1)[..., :self.top_k]
        weights = mx.take_along_axis(scores, ids, axis=-1)
        if self.config.norm_topk_prob and self.top_k > 1:
            weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
        return ids, weights * self.config.routed_scaling_factor


def _swiglu(gate, up, limit):
    gate = mx.minimum(gate.astype(mx.float32), limit)
    up = mx.clip(up.astype(mx.float32), -limit, limit)
    return nn.silu(gate) * up


class SharedExpert:
    def __init__(self, w1, w3, w2, limit=10.0):
        self.w1, self.w3, self.w2, self.limit = w1, w3, w2, limit

    def __call__(self, x_q8):
        hidden = _swiglu(self.w1(x_q8), self.w3(x_q8), self.limit)
        return self.w2(quantize_activation(hidden.astype(x_q8.dtype)))


def _routed(projections, x, ids, weights, limit):
    w1, w3, w2 = projections
    if x.shape[1] >= 32:
        # Sort by expert, retaining a gather index into the unexpanded token matrix.
        flat = ids.flatten()
        order = mx.argsort(flat)
        sorted_ids = flat[order]
        lhs = (order // ids.shape[-1]).astype(mx.uint32)
        x_flat = x.reshape(-1, 1, x.shape[-1])
        sorted_weights = weights.flatten()[order, None, None]
        parts = []
        for start in range(0, flat.size, MXFP_BATCH_ROWS):
            part = slice(start, start + MXFP_BATCH_ROWS)
            routes = sorted_ids[part]
            options = dict(lhs_indices=lhs[part], sorted_indices=True)
            gate, up = w1(x_flat, routes, **options), w3(x_flat, routes, **options)
            hidden = (_swiglu(gate, up, limit) * sorted_weights[part]).astype(x.dtype)
            parts.append(w2(quantize_activation(hidden), routes, sorted_indices=True))
        down = mx.concatenate(parts, axis=0)
        return down[mx.argsort(order)].reshape(*ids.shape, x.shape[-1])

    expanded = x[..., None, None, :]
    gate, up = w1(expanded, ids), w3(expanded, ids)
    hidden = (_swiglu(gate, up, limit) * weights[..., None, None]).astype(x.dtype)
    return w2(quantize_activation(hidden), ids).squeeze(-2)


class ResidentRoutedExperts:
    def __init__(self, w1, w3, w2, limit=10.0):
        self.projections, self.limit = (w1, w3, w2), limit

    def __call__(self, x, ids, weights):
        return _routed(self.projections, x, ids, weights, self.limit)


def _chunks(rows, capacity):
    start, active = 0, set()
    for pos, row in enumerate(rows):
        routes = set(row.tolist())
        if len(active | routes) > capacity:
            yield slice(start, pos)
            start, active = pos, set()
        active.update(routes)
    yield slice(start, len(rows))


class PagedRoutedExperts:
    def __init__(self, bank, layer, limit=10.0):
        self.bank, self.layer, self.limit = bank, layer, limit
        state = bank.layers[layer]
        self._slot_readers = state.slot_readers
        self.projections = []
        for proj in range(3):
            weight, scales = state.compute[proj, 0], state.compute[proj, 1]
            input_dims = scales.shape[-1] * 32
            bits = weight.shape[-1] * 32 // input_dims
            self.projections.append(MXSwitchLinear(weight, scales, bits=bits))

    def __call__(self, x, ids, weights):
        cpu_ids = np.asarray(ids)
        state = self.bank.layers[self.layer]
        capacity = min(self.bank.k_slots, state.num_experts)
        if ids.shape[-1] > capacity:
            raise ValueError("expert slot capacity is below the router's top_k")

        def forward(x_part, ids_part, w_part):
            with self.bank.pinned(self.layer, ids_part) as slots:
                out = _routed(self.projections, x_part, mx.array(slots), w_part, self.limit)
                with state.reader_lock:
                    for slot in np.unique(slots):
                        self._slot_readers.setdefault(int(slot), []).append(out)
                return out

        if np.unique(cpu_ids).size <= capacity:
            return forward(x, cpu_ids, weights)
        batches = []
        for b in range(x.shape[0]):
            pieces = [forward(x[b:b + 1, part], cpu_ids[b:b + 1, part], weights[b:b + 1, part])
                      for part in _chunks(cpu_ids[b], capacity)]
            batches.append(mx.concatenate(pieces, axis=1))
        return mx.concatenate(batches, axis=0)


class MoELayer:
    def __init__(self, gate, shared, routed):
        self.gate, self.shared, self.routed = gate, shared, routed

    def __call__(self, x, image_mask=None):
        ids, weights = self.gate(x, image_mask)
        if isinstance(self.routed, PagedRoutedExperts):
            # The next router observes the preceding layer's output. Model forwards
            # serialize this transition and finish the final layer before clearing it.
            mx.eval(ids)
            self.routed.bank.clear_completed_readers(self.routed.layer)
        x_q8 = quantize_activation(x)
        routed = self.routed(x_q8, ids, weights).astype(mx.float32).sum(axis=-2)
        return (routed + self.shared(x_q8).astype(mx.float32)).astype(x.dtype)
