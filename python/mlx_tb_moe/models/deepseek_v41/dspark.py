# SPDX-License-Identifier: Apache-2.0
"""Draft and verify speculative tokens with DeepSeek-V4.1-Flash DSpark.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .attention import AttentionProjections
from .hyper_connection import hc_pre, init_streams
from .model import Block
from .quant import linear_f32, quantize_activation


class DSparkContextCache:
    def __init__(self, max_size=128):
        if max_size < 1:
            raise ValueError("DSpark ring size must be positive")
        self.max_size, self.offset = max_size, 0
        self._keys = None

    @property
    def keys(self):
        return None if self._keys is None else self._keys[:, None, :min(self.offset, self.max_size)]

    def append(self, kv, start=None):
        start = self.offset if start is None else start
        self._keys, self.offset = self._updated(kv, start)

    def _updated(self, kv, start):
        if start != self.offset or kv.ndim != 3:
            raise ValueError("DSpark KV must be contiguous [B,S,D] at the ring offset")
        end = start + kv.shape[1]
        if end == start:
            return self._keys, end
        storage = self._keys
        if storage is None:
            storage = mx.zeros((kv.shape[0], self.max_size, kv.shape[-1]), dtype=kv.dtype)
        if (storage.shape[0] != kv.shape[0] or storage.shape[-1] != kv.shape[-1]
                or storage.dtype != kv.dtype):
            raise ValueError("DSpark KV dimensions changed")
        start = max(start, end - self.max_size)
        kv = kv[:, -(end - start):]
        slot = start % self.max_size
        left = min(self.max_size - slot, end - start)
        wrap = end - start - left
        prefix = mx.concatenate((kv[:, left:], storage[:, wrap:slot]), axis=1) if wrap else storage[:, :slot]
        return mx.concatenate((prefix, kv[:, :left], storage[:, slot + left:]), axis=1), end


class DSparkAttention(AttentionProjections):
    def __call__(self, x, ring):
        positions = np.arange(ring.offset, ring.offset + x.shape[1], dtype=np.int32)
        x_q8 = quantize_activation(x)
        q, _ = self.queries(x_q8, positions, False)
        draft = quantize_activation(self.latent_kv(x_q8, positions))
        kv = draft if ring.keys is None else mx.concatenate((ring.keys[:, 0], draft), axis=1)
        kv = kv[:, None].astype(mx.float32)
        out = mx.fast.scaled_dot_product_attention(q.swapaxes(1, 2).astype(mx.float32), kv, kv,
                                                    scale=self.config.head_dim**-0.5,
                                                    sinks=self.attn_sink.astype(mx.float32))
        return self.output(out.swapaxes(1, 2).astype(x.dtype), positions)


class DSparkBlock(Block):
    def __call__(self, h, pre, ring):
        return self._sublayers(h, pre, lambda x: self.attn(x, ring))


class MarkovHead:
    def __init__(self, embed, head):
        self.embed, self.head = embed, head


class ConfidenceHead:
    def __init__(self, proj):
        self.proj = proj

    def __call__(self, hidden, embeds):
        return linear_f32(mx.concatenate((hidden, embeds), axis=-1), self.proj.weight).squeeze(-1)


def sample(logits, temp):
    return mx.argmax(logits, axis=-1) if temp == 0 else mx.random.categorical(logits / temp)


@dataclass
class SpeculativeStep:
    tokens: list[int]
    accepted: int
    proposed: int


class DSparkHead:
    def __init__(self, config, main_proj, main_norm, stages, norm, markov_head, confidence_head):
        self.config = config
        self.main_proj, self.main_norm, self.stages = main_proj, main_norm, stages
        self.norm, self.markov_head, self.confidence_head = norm, markov_head, confidence_head

    def make_caches(self):
        return [DSparkContextCache(self.config.window_size) for _ in self.stages]

    def append_context(self, main_hidden, start, caches):
        updates = self._context_updates(main_hidden, start, caches)
        self._commit_context(caches, updates)

    def _context_updates(self, main_hidden, start, caches):
        if len(caches) != len(self.stages) or any(ring.offset != start for ring in caches):
            raise ValueError("DSpark rings do not match the target cache offset")
        positions = np.arange(start, start + main_hidden.shape[1], dtype=np.int32)
        main_x = self.main_norm(self.main_proj(quantize_activation(main_hidden)))
        x_q8 = quantize_activation(main_x)
        updates = [ring._updated(quantize_activation(stage.attn.latent_kv(x_q8, positions)), start)
                   for stage, ring in zip(self.stages, caches)]
        mx.eval([keys for keys, _ in updates])
        return updates

    @staticmethod
    def _commit_context(caches, updates):
        for ring, (keys, offset) in zip(caches, updates):
            ring._keys, ring.offset = keys, offset

    def draft_block(self, last_tok, embed_fn, head_weight, caches, temp=0.0):
        c = self.config
        noise = mx.full((last_tok.shape[0], c.dspark_block_size - 1), c.dspark_noise_token_id,
                        dtype=last_tok.dtype)
        ids = mx.concatenate((last_tok, noise), axis=1)
        h, pre = init_streams(embed_fn(ids), c.hc_mult)
        for stage, ring in zip(self.stages, caches):
            h, pre = stage(h, pre, ring)
        hidden = hc_pre(h, pre)
        base_logits = linear_f32(self.norm(hidden), head_weight)

        proposed, step_logits, embeds = [last_tok[:, 0]], [], []
        for i in range(c.dspark_block_size):
            emb = self.markov_head.embed(proposed[-1])
            logits = base_logits[:, i] + linear_f32(emb, self.markov_head.head.weight)
            proposed.append(sample(logits, temp).astype(last_tok.dtype))
            step_logits.append(logits)
            embeds.append(emb)
        confidence = self.confidence_head(hidden, mx.stack(embeds, axis=1))
        return mx.stack(proposed, axis=1), mx.stack(step_logits, axis=1), confidence

    def speculative_verify_step(self, model, last_tok, cache, dspark_caches, temp=0.0, *,
                                max_draft=None):
        if last_tok.shape != (1, 1):
            raise ValueError("DSpark verification expects one seed token for one request")
        if len(dspark_caches) != len(self.stages) or any(ring.offset != cache.offset for ring in dspark_caches):
            raise ValueError("DSpark rings do not match the target cache offset")
        limit = self.config.dspark_block_size if max_draft is None else max_draft
        limit = min(limit, self.config.dspark_block_size, self.config.max_position_embeddings - cache.offset - 1)
        if limit < 0:
            raise ValueError("DSpark verification exceeds the configured context length")
        if limit:
            proposed, _, _ = self.draft_block(last_tok, model.embed, model.head.weight,
                                              dspark_caches, temp)
            proposed = proposed[:, :limit + 1]
        else:
            proposed = last_tok

        start = cache.snapshot()
        try:
            logits, hidden = model(proposed, cache, return_dspark_hidden=True)
            targets = np.asarray(sample(logits[0], temp))
            drafts = np.asarray(proposed[0, 1:])
            mismatch = np.flatnonzero(drafts != targets[:len(drafts)])
            accepted = int(mismatch[0]) if mismatch.size else len(drafts)
            updates = self._context_updates(hidden[:, :accepted + 1], start, dspark_caches)
            cache.rollback(start + accepted + 1)
        except BaseException:
            cache.restore_snapshot()
            raise
        self._commit_context(dspark_caches, updates)
        return SpeculativeStep(targets[:accepted + 1].tolist(), accepted, len(drafts))
