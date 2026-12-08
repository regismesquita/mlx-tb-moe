# SPDX-License-Identifier: Apache-2.0
"""Mix and collapse the DeepSeek-V4.1-Flash residual streams.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=16)
def _sinkhorn(eps, iters):
    @mx.compile
    def normalize(comb):
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
            comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        return comb
    return normalize


def sinkhorn(comb, eps=1e-6, iters=20):
    return _sinkhorn(eps, iters)(comb)


def hc_mixes(h, fn, scale, base, *, norm_eps=1e-20, hc_eps=1e-6, iters=20):
    mult = h.shape[-2]
    flat = h.reshape(*h.shape[:-2], -1).astype(mx.float32)
    mixes = (flat @ fn.T) * mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + norm_eps)
    pre = mx.sigmoid(mixes[..., :mult] * scale[0] + base[:mult]) + hc_eps
    post = 2 * mx.sigmoid(mixes[..., mult:2*mult] * scale[1] + base[mult:2*mult])
    comb = (mixes[..., 2*mult:] * scale[2] + base[2*mult:]).reshape(*h.shape[:-2], mult, mult)
    return pre, post, sinkhorn(mx.softmax(comb, axis=-1) + hc_eps, hc_eps, iters)


def hc_pre(h, pre):
    return mx.sum(h.astype(mx.float32) * pre[..., None], axis=-2).astype(h.dtype)


def hc_post(sublayer_out, h, post, comb):
    mixed = mx.einsum("bsij,bsid->bsjd", comb, h.astype(mx.float32))
    return (post[..., None] * sublayer_out.astype(mx.float32)[..., None, :] + mixed).astype(sublayer_out.dtype)


def init_streams(x, mult):
    h = mx.repeat(x[..., None, :], mult, axis=-2)
    pre = mx.broadcast_to((mx.arange(mult) == 0).astype(mx.float32), h.shape[:-1])
    return h, pre
