# SPDX-License-Identifier: Apache-2.0
"""Rotate interleaved attention channels with local or YaRN frequencies.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from functools import lru_cache
import math

import mlx.core as mx
import numpy as np


@lru_cache(maxsize=32)
def _frequencies(dim, base, original=0, factor=1, beta_fast=32, beta_slow=1):
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    freqs = np.float32(1) / np.power(np.float64(base), exponents.astype(np.float64)).astype(np.float32)
    if original:
        def correction(rotations):
            return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(correction(beta_fast)), 0)
        high = min(math.ceil(correction(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0, 1)
        smooth = np.float32(1) - ramp
        freqs = (freqs / np.float32(factor)) * (1 - smooth) + freqs * smooth
    return freqs


def rope(x, positions, config, *, compressed=False, inverse=False):
    """Rotate the trailing adjacent pairs of [B,S,...,D] or [S,D] activations."""
    dim = config.qk_rope_head_dim
    if not dim:
        return x
    if dim % 2 or dim > x.shape[-1]:
        raise ValueError("invalid rotary width")
    scaling = config.rope_scaling or {}
    freqs = (_frequencies(dim, config.compress_rope_theta,
                          scaling.get("original_max_position_embeddings", 0), scaling.get("factor", 1),
                          scaling.get("beta_fast", 32), scaling.get("beta_slow", 1))
             if compressed else _frequencies(dim, config.rope_theta))
    pos = np.asarray(positions, dtype=np.float32)
    if x.ndim > 2 and pos.ndim == 1 and x.shape[1] == len(pos):
        pos = pos[None, :]
    shape = (*pos.shape, *(1,) * (x.ndim - 1 - pos.ndim), dim // 2)
    angles = (pos[..., None] * freqs).astype(np.float64)
    cos = mx.array(np.cos(angles).astype(np.float32).reshape(shape))
    sin = mx.array(np.sin(angles).astype(np.float32).reshape(shape))
    if inverse:
        sin = -sin
    tail = x[..., -dim:].astype(mx.float32).reshape(*x.shape[:-1], dim // 2, 2)
    a, b = tail[..., 0], tail[..., 1]
    rotated = mx.stack((a * cos - b * sin, a * sin + b * cos), axis=-1)
    return mx.concatenate((x[..., :-dim], rotated.reshape(*x.shape[:-1], dim).astype(x.dtype)), axis=-1)
