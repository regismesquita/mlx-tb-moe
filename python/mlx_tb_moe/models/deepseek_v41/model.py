# SPDX-License-Identifier: Apache-2.0
"""Run the DeepSeek-V4.1-Flash text backbone in MLX.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import threading

import mlx.core as mx
import numpy as np

from mlx_tb_moe.cache import _flush_slot_readers

from .attention import DeepSeekV41Cache
from .hyper_connection import hc_mixes, hc_post, hc_pre, init_streams
from .quant import linear_f32


class Block:
    def __init__(self, config, attn, ffn, attn_norm, ffn_norm, hc_attn, hc_ffn, engram=None):
        self.config, self.attn, self.ffn = config, attn, ffn
        self.attn_norm, self.ffn_norm = attn_norm, ffn_norm
        self.hc_attn, self.hc_ffn, self.engram = hc_attn, hc_ffn, engram

    def _sublayers(self, h, pre, attn_forward, image_mask=None):
        c = self.config
        options = dict(norm_eps=c.norm_eps, hc_eps=c.hc_eps, iters=c.hc_sinkhorn_iters)
        ap, ao, ac = hc_mixes(h, *self.hc_attn, **options)
        attn_out = attn_forward(self.attn_norm(hc_pre(h, pre)))
        h = hc_post(attn_out, h, ao, ac)
        fp, fo, fc = hc_mixes(h, *self.hc_ffn, **options)
        ffn_out = self.ffn(self.ffn_norm(hc_pre(h, ap)), image_mask)
        return hc_post(ffn_out, h, fo, fc), fp

    def __call__(self, h, pre, cache, shared, start, image_mask=None):
        return self._sublayers(h, pre, lambda x: self.attn(x, cache, shared, start), image_mask)


class DeepSeekV41Model:
    def __init__(self, config, embed, layers, norm, head, *, dspark=None, ngram_hash=None,
                 engram_tables=None, expert_bank=None, tokenizer=None, client=None, resources=None):
        self.config = config
        self.embed, self.layers, self.norm, self.head = embed, layers, norm, head
        self.dspark, self.ngram_hash = dspark, ngram_hash
        self.engram_tables = engram_tables or {}
        self.expert_bank, self.tokenizer, self.client = expert_bank, tokenizer, client
        self._resources = resources
        self._forward_lock = threading.RLock()
        self._closed = False

    def make_cache(self):
        return DeepSeekV41Cache(self.config)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._forward_lock:
            if not self._closed:
                self._closed = True
                if self._resources is not None:
                    self._resources.close()

    def __call__(self, input_ids, cache=None, *, return_dspark_hidden=False, image_mask=None,
                 last_logits_only=False):
        with self._forward_lock:
            if self._closed:
                raise RuntimeError("model is closed")
            try:
                result = self._forward(input_ids, cache, return_dspark_hidden, image_mask, last_logits_only)
                if self.expert_bank is not None:
                    # No next router observes the last layer, and another request may
                    # reuse its slots before the caller evaluates this result.
                    mx.eval(result)
                    self.expert_bank.clear_completed_readers()
                return result
            except BaseException:
                if self.expert_bank is not None:
                    for state in self.expert_bank.layers.values():
                        _flush_slot_readers(state, range(next(iter(state.host.values())).shape[0]))
                    self.expert_bank.clear_completed_readers()
                raise

    def _forward(self, input_ids, cache, capture, image_mask, last_logits_only):
        c = self.config
        ids = input_ids if isinstance(input_ids, mx.array) else mx.array(input_ids)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2 or not ids.shape[0] or not ids.shape[1] or ids.dtype not in (
                mx.int32, mx.uint32, mx.int64, mx.uint64):
            raise ValueError("input_ids must be a nonempty integer array of shape [B,S]")
        cache = cache if cache is not None else self.make_cache()
        start = cache.offset
        if start + ids.shape[1] > c.max_position_embeddings:
            raise ValueError("input exceeds the configured context length")
        if image_mask is None and 0 <= c.image_token_id < c.vocab_size:
            image_mask = ids == c.image_token_id
        if image_mask is not None:
            image_mask = mx.broadcast_to(mx.array(image_mask), ids.shape)

        hashes = None
        if self.ngram_hash is not None:
            host_ids = np.asarray(ids)
            mask = None if image_mask is None else np.asarray(image_mask)
            history = cache[0][6]
            hashes, next_history = self.ngram_hash(host_ids, history, mask)
            if cache._snapshot is not None:
                tokens = self.ngram_hash.token_map[host_ids]
                cache._record(0, 6, tokens if mask is None else np.where(mask, -1, tokens))
            cache[0][6] = next_history

        def prefetch(index):
            if hashes is None or index >= len(c.engram_layer_ids):
                return
            table = self.engram_tables[c.engram_layer_ids[index]]
            if hasattr(table, "prefetch_rows"):
                table.prefetch_rows(hashes[..., index, :])

        prefetch(0)
        h, pre = init_streams(self.embed(ids), c.hc_mult)
        captured, shared = {}, {}
        engram_index = 0
        for i, layer in enumerate(self.layers):
            if layer.engram is not None:
                h = layer.engram(h, hashes[..., engram_index, :], image_mask)
                engram_index += 1
            if capture and i in c.dspark_target_layer_ids:
                captured[i] = mx.mean(h, axis=2)
            h, pre = layer(h, pre, cache, shared, start, image_mask)
            if layer.engram is not None:
                prefetch(engram_index)
        if last_logits_only:
            h, pre = h[:, -1:], pre[:, -1:]
        logits = linear_f32(self.norm(hc_pre(h, pre)), self.head.weight)
        if capture:
            hidden = mx.concatenate([captured[i] for i in c.dspark_target_layer_ids], axis=-1)
            return logits, hidden
        return logits
