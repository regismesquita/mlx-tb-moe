# SPDX-License-Identifier: Apache-2.0
"""Compute causal sparse attention and maintain its rollback state.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import mlx.core as mx
import numpy as np

from .quant import pack_activation, quantize_activation, unpack_activation
from .rope import rope


class DeepSeekV41Cache:
    """Seven slots per layer with an append journal for speculative verification."""

    def __init__(self, config):
        self.config = config
        self.layers = [[self._offset(0), None, None, None, None, None, None]
                       for _ in range(config.n_layers)]
        self._snapshot = None
        self._appends = {}

    @staticmethod
    def _offset(value):
        return np.array([value], dtype=np.int32)

    @property
    def offset(self):
        return int(self.layers[0][0][0])

    def __getitem__(self, layer):
        return self.layers[layer]

    def snapshot(self, layer_start=0):
        if not 0 <= layer_start < len(self.layers):
            raise ValueError("invalid snapshot layer")
        self._snapshot = {i: self.layers[i].copy() for i in range(layer_start, len(self.layers))}
        self._appends = {i: {} for i in self._snapshot}
        return self.offset

    def _record(self, layer, slot, value):
        if layer in self._appends:
            self._appends[layer].setdefault(slot, []).append(value)

    def advance_local(self, layer, start, new):
        state = self[layer]
        self._record(layer, 1, new)
        window = _append(state[1], new)
        state[1] = window[:, -self.config.window_size:]
        state[0] = self._offset(start + new.shape[1])
        return window

    def rollback(self, target_offset):
        if self._snapshot is None:
            raise ValueError("rollback requires an active snapshot")
        for i, old in self._snapshot.items():
            if not int(old[0][0]) <= target_offset <= int(self[i][0][0]):
                raise ValueError("rollback offset is outside the snapshot")
        for i, old in self._snapshot.items():
            state = self[i]
            start = int(old[0][0])
            if target_offset == int(state[0][0]):
                continue
            if target_offset == start:
                self.layers[i] = old
                continue
            accepted = target_offset - start
            journal = self._appends[i]
            local = _append(old[1], mx.concatenate(journal[1], axis=1)[:, :accepted])
            state[1] = local[:, -self.config.window_size:]
            if self.config.is_kv_source(i):
                ratio = self.config.compress_ratio(i)
                for slot in (2, 3):
                    count = target_offset // ratio
                    state[slot] = state[slot][:, :count] if count else old[slot]
                if ratio == 2:
                    for slot in (4, 5):
                        source = mx.concatenate(journal[slot], axis=1)
                        state[slot] = source[:, accepted - target_offset % 2:accepted]
            if 6 in journal:
                depth = self.config.engram_max_ngram_size - 1
                tokens = np.concatenate(journal[6], axis=1)[:, :accepted]
                history = old[6]
                if history is None:
                    history = np.full((len(tokens), depth), -1, dtype=np.int64)
                state[6] = np.concatenate((history, tokens), axis=1)[:, -depth:]
            state[0] = self._offset(target_offset)
        self.discard_snapshot()

    def discard_snapshot(self):
        self._snapshot = None
        self._appends.clear()

    def restore_snapshot(self):
        """Restore the start of a verification pass that failed partway through."""
        for i, state in self._snapshot.items():
            self.layers[i] = state
        self.discard_snapshot()


def _append(old, new):
    if old is None:
        return new
    return old if new is None else mx.concatenate((old, new), axis=1)


class Compressor:
    def __init__(self, ratio, wkv, norm, wgate=None):
        self.ratio, self.wkv, self.norm, self.wgate = ratio, wkv, norm, wgate

    def __call__(self, x, cache, layer, start):
        if self.ratio == 1:
            return self.norm(self.wkv(x))
        state = cache[layer]
        xf = x.astype(mx.float32)
        kv, gate = self.wkv(xf), self.wgate(xf)
        cache._record(layer, 4, kv)
        cache._record(layer, 5, gate)
        if start % 2:
            kv, gate = _append(state[4], kv), _append(state[5], gate)
        cutoff = kv.shape[1] // 2 * 2
        state[4], state[5] = kv[:, cutoff:], gate[:, cutoff:]
        if not cutoff:
            return None
        shape = (kv.shape[0], cutoff // 2, 2, kv.shape[-1])
        weights = mx.softmax(gate[:, :cutoff].reshape(shape), axis=2)
        return self.norm(mx.sum(kv[:, :cutoff].reshape(shape) * weights, axis=2).astype(x.dtype))


def _gather(data, ids):
    batch = mx.arange(data.shape[0])[:, None, None]
    return data[batch, mx.maximum(ids, 0)]


def _top_indices(scores, ids, k):
    chosen = mx.argsort(-scores, axis=-1)[..., :k]
    values = mx.take_along_axis(scores, chosen, axis=-1)
    ids = mx.take_along_axis(mx.broadcast_to(ids, scores.shape), chosen, axis=-1)
    valid = values != -float("inf")
    # Keep chronological valid entries first and use -1 only for trailing padding.
    sentinel = np.iinfo(np.int32).max
    ordered = mx.sort(mx.where(valid, ids, sentinel), axis=-1)
    return mx.where(ordered == sentinel, -1, ordered)


class Indexer:
    def __init__(self, config, layer, wq_b, weights_proj, wk=None, k_norm=None):
        self.config, self.layer = config, layer
        self.wq_b, self.weights_proj, self.wk, self.k_norm = wq_b, weights_proj, wk, k_norm

    def update_keys(self, latent, positions, state):
        if latent is not None:
            keys = rope(self.k_norm(self.wk(latent)), positions, self.config, compressed=True)
            state[3] = _append(state[3], pack_activation(keys, 4, 32))
        return state[3]

    @staticmethod
    def _score(q, k_transpose, weights):
        dots = (q.astype(mx.float32) @ k_transpose).astype(mx.bfloat16)
        weighted = (mx.maximum(dots.astype(mx.float32), 0.0) * weights[..., None]).astype(mx.bfloat16)
        return mx.sum(weighted.astype(mx.float32), axis=-2).astype(mx.bfloat16).astype(mx.float32)

    def __call__(self, x, qr_q8, positions, keys, ratio, candidates=None):
        if keys is None:
            return None, None
        c = self.config
        heads, dims = c.index_n_heads, c.index_head_dim
        q = self.wq_b(qr_q8).reshape(*x.shape[:2], heads, dims)
        q = quantize_activation(rope(q, positions, c, compressed=True), 4, 32)
        weights = (self.weights_proj(x) * (dims**-0.5 * heads**-0.5)).astype(x.dtype).astype(mx.float32)
        total = keys.shape[1]
        scan_all = self.layer <= c.candidate_source_layer_id
        if scan_all:
            all_keys = unpack_activation(keys, 4, 32).astype(mx.float32).swapaxes(-1, -2)[:, None]
        selected, blocks = [], []
        # Bound score and candidate-gather memory independently of the prompt width.
        width = max(1, min(32, 2**20 // (max(total, 1) * heads)))
        for left in range(0, x.shape[1], width):
            part = slice(left, left + width)
            visible = mx.array((positions[part] + 1) // ratio)[None, :, None]
            if scan_all:
                ids = mx.arange(total)
                kt = all_keys
            else:
                size = c.candidate_block_size
                block = candidates[:, part, :, None]
                expanded = mx.where(block < 0, -1, block * size + mx.arange(size))
                ids = expanded.reshape(*expanded.shape[:2], -1)
                ids = mx.where(ids < total, ids, -1)
                kt = unpack_activation(_gather(keys, ids), 4, 32).astype(mx.float32).swapaxes(-1, -2)
            scores = self._score(q[:, part], kt, weights[:, part])
            scores = mx.where((ids >= 0) & (ids < visible), scores, -float("inf"))
            selected.append(_top_indices(scores, ids, min(c.index_topk, scores.shape[-1])))
            if self.layer == c.candidate_source_layer_id:
                size = c.candidate_block_size
                padded = mx.pad(scores, [(0, 0), (0, 0), (0, -total % size)],
                                constant_values=-float("inf"))
                block_scores = mx.max(padded.reshape(*scores.shape[:-1], -1, size), axis=-1)
                block_ids = mx.arange(block_scores.shape[-1])
                block_scores = mx.where((visible > 0) & (block_ids == (visible - 1) // size),
                                        float("inf"), block_scores)
                blocks.append(_top_indices(block_scores, block_ids,
                                           min(c.candidate_topk_blocks, block_scores.shape[-1])))
        return mx.concatenate(selected, axis=1), mx.concatenate(blocks, axis=1) if blocks else None


class AttentionProjections:
    def __init__(self, config, wq_a, q_norm, wq_b, wkv, kv_norm, wo_a, wo_b, attn_sink):
        self.config = config
        self.wq_a, self.q_norm, self.wq_b = wq_a, q_norm, wq_b
        self.wkv, self.kv_norm = wkv, kv_norm
        self.wo_a, self.wo_b, self.attn_sink = wo_a, wo_b, attn_sink

    def queries(self, x_q8, positions, compressed):
        c = self.config
        qr = quantize_activation(self.q_norm(self.wq_a(x_q8)))
        q = self.wq_b(qr).reshape(*x_q8.shape[:2], c.n_heads, c.head_dim)
        return rope(q, positions, c, compressed=compressed), qr

    def latent_kv(self, x_q8, positions, compressed=False):
        return rope(self.kv_norm(self.wkv(x_q8)), positions, self.config, compressed=compressed)

    def output(self, o, positions, compressed=False):
        c = self.config
        grouped = quantize_activation(rope(o, positions, c, compressed=compressed, inverse=True))
        grouped = grouped.reshape(*o.shape[:2], c.o_groups, -1)
        w = self.wo_a.weight.reshape(c.o_groups, c.o_lora_rank, -1)
        mid = mx.einsum("bsgd,grd->bsgr", grouped, w).reshape(*o.shape[:2], -1)
        return self.wo_b(quantize_activation(mid))


class CSA2Attention(AttentionProjections):
    def __init__(self, config, layer, *, compressor=None, indexer=None, **projections):
        super().__init__(config, **projections)
        self.layer, self.compressor, self.indexer = layer, compressor, indexer

    def __call__(self, x, cache, shared, start):
        c, layer = self.config, self.layer
        ratio = c.compress_ratio(layer)
        positions = np.arange(start, start + x.shape[1], dtype=np.int32)
        x_q8 = quantize_activation(x)
        q, qr_q8 = self.queries(x_q8, positions, bool(ratio))
        new = pack_activation(self.latent_kv(x_q8, positions, bool(ratio)))
        local = cache.advance_local(layer, start, new)
        old_len = local.shape[1] - new.shape[1]
        state = cache[layer]
        if self.compressor is not None:
            latent = self.compressor(x, cache, layer, start)
            comp_pos = np.arange(start // ratio * ratio, (start + x.shape[1]) // ratio * ratio,
                                 ratio, dtype=np.int32)
            shared.update(index_k=self.indexer.update_keys(latent, comp_pos, state), candidates=None)
        if self.indexer is not None:
            shared["idx"], blocks = self.indexer(x, qr_q8, positions, shared["index_k"], ratio,
                                                  shared.get("candidates"))
            if blocks is not None:
                shared["candidates"] = blocks
        if self.compressor is not None:
            if latent is not None:
                rotated = rope(latent, comp_pos, c, compressed=True)
                state[2] = _append(state[2], pack_activation(rotated, 4, 16, True))
            shared["kv"] = state[2]

        comp, indices = (shared.get("kv"), shared.get("idx")) if ratio else (None, None)
        outputs = []
        # Keep the gathered FP32 attention working set bounded during prefill.
        for left in range(0, x.shape[1], 16):
            right = min(left + 16, x.shape[1])
            wi = mx.arange(left + old_len, right + old_len)[None, :, None] + mx.arange(1-c.window_size, 1)
            wi = mx.broadcast_to(wi, (x.shape[0], right - left, c.window_size))
            kv = unpack_activation(_gather(local, wi), dtype=x.dtype)
            valid = wi >= 0
            if comp is not None and indices is not None:
                ci = indices[:, left:right]
                compressed = unpack_activation(_gather(comp, ci), 4, 16, True, dtype=x.dtype)
                kv = mx.concatenate((kv, compressed), axis=-2)
                valid = mx.concatenate((valid, ci >= 0), axis=-1)
            kv = kv.astype(mx.float32)
            scores = (q[:, left:right].astype(mx.float32) @ kv.swapaxes(-1, -2)) * c.head_dim**-0.5
            scores = mx.where(valid[..., None, :], scores, -float("inf"))
            sink = mx.broadcast_to(self.attn_sink[:, None], (*scores.shape[:-1], 1))
            weights = mx.softmax(mx.concatenate((scores, sink), axis=-1), axis=-1, precise=True)[..., :-1]
            outputs.append((weights @ kv).astype(x.dtype))
        return self.output(mx.concatenate(outputs, axis=1), positions, bool(ratio))
