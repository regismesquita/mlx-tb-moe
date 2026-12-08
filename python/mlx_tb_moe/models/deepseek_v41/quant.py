# SPDX-License-Identifier: Apache-2.0
"""Implement normalization, activation formats and MXFP projections.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import mlx.core as mx


# Batch size that preserves the M4's token-at-a-time MXFP rounding.
MXFP_BATCH_ROWS = 8


def linear_f32(x, weight):
    """Keep the per-token FP32 dot product order across prefill and decode."""
    inputs = x.astype(mx.float32)[..., None, :]
    matrix = weight.astype(mx.float32).T[None]
    ids = mx.zeros(x.shape[:-1], dtype=mx.uint32)
    return mx.gather_mm(inputs, matrix, rhs_indices=ids).squeeze(-2)


class RMSNorm:
    def __init__(self, dims=None, eps=1e-20, *, weight=None):
        self.weight = mx.ones((dims,)) if weight is None and dims is not None else weight
        self.eps = eps

    def __call__(self, x):
        xf = x.astype(mx.float32)
        out = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        if self.weight is not None:
            out = out * self.weight.astype(mx.float32)
        return out.astype(x.dtype)


def round_fp8(x):
    """Round finite activations to the saturated E4M3FN grid in FP32."""
    x = x.astype(mx.float32)
    a = mx.minimum(mx.abs(x), 448.0)
    exponent = ((a.view(mx.uint32) >> 23) & 255).astype(mx.int32) - 127
    step = _power_of_two(mx.maximum(exponent - 3, -9) + 127)
    return mx.sign(x) * mx.minimum(mx.round(a / step) * step, 448.0)


def _power_of_two(exponent_code):
    return (exponent_code.astype(mx.uint32) << 23).view(mx.float32)


def _mode(bits, group_size, e4m3_scale):
    try:
        return {(8, 32, False): (448.0, 1e-4),
                (4, 16, True): (6.0, 6 * 2.0**-9),
                (4, 32, False): (6.0, 6 * 2.0**-126)}[bits, group_size, e4m3_scale]
    except KeyError:
        raise ValueError("unsupported DeepSeek-V4.1 activation format") from None


def _e2m1(x):
    a = mx.minimum(mx.abs(x), 6.0)
    code = (a > .25).astype(mx.uint8)
    for threshold, inclusive in ((.75, True), (1.25, False), (1.75, True),
                                 (2.50, False), (3.50, True), (5.00, False)):
        code = code + (a >= threshold if inclusive else a > threshold).astype(mx.uint8)
    return code | ((x < 0).astype(mx.uint8) << 3)


def _from_e2m1(code):
    grid = mx.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=mx.float32)
    a = grid[code & 7]
    return mx.where((code & 8) != 0, -a, a)


def _quant_groups(x, bits, group_size, e4m3_scale):
    limit, floor = _mode(bits, group_size, e4m3_scale)
    if x.shape[-1] % group_size:
        raise ValueError("activation width must be divisible by the quantization group size")
    groups = x.astype(mx.float32).reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    amax = mx.maximum(mx.max(mx.abs(groups), axis=-1), floor)
    if e4m3_scale:
        # Force division with an FP32 numerator and denominator before E4M3 rounding.
        scale = round_fp8(amax / 6.0)
        scale_bytes = mx.to_fp8(scale)
    else:
        raw = (amax * (1.0 / limit)).view(mx.uint32)
        scale_bytes = (((raw >> 23) & 255) + ((raw & 0x7fffff) != 0)).astype(mx.uint8)
        scale = _power_of_two(scale_bytes)
    scaled = groups / scale[..., None]
    q = round_fp8(scaled) if bits == 8 else _e2m1(scaled)
    return q, scale, scale_bytes


def quantize_activation(x, bits=8, group_size=32, e4m3_scale=False):
    q, scale, _ = _quant_groups(x, bits, group_size, e4m3_scale)
    values = q if bits == 8 else _from_e2m1(q)
    return (values * scale[..., None]).reshape(x.shape).astype(x.dtype)


def pack_activation(x, bits=8, group_size=32, e4m3_scale=False):
    q, _, scale_bytes = _quant_groups(x, bits, group_size, e4m3_scale)
    q = q.reshape(x.shape)
    if bits == 8:
        values = mx.to_fp8(q)
    else:
        values = q[..., ::2] | (q[..., 1::2] << 4)
    return mx.concatenate((values, scale_bytes), axis=-1)


def unpack_activation(packed, bits=8, group_size=32, e4m3_scale=False, dtype=mx.bfloat16):
    _mode(bits, group_size, e4m3_scale)
    n_groups, rem = divmod(packed.shape[-1], group_size * bits // 8 + 1)
    if rem:
        raise ValueError("invalid packed activation width")
    width = n_groups * group_size
    count = width * bits // 8
    values, scale_bytes = packed[..., :count], packed[..., count:]
    if bits == 8:
        values = mx.from_fp8(values, mx.float32)
    else:
        codes = mx.stack((values & 15, values >> 4), axis=-1).reshape(*values.shape[:-1], width)
        values = _from_e2m1(codes)
    scale = mx.from_fp8(scale_bytes, mx.float32) if e4m3_scale else _power_of_two(scale_bytes)
    values = values.reshape(*packed.shape[:-1], n_groups, group_size) * scale[..., None]
    return values.reshape(*packed.shape[:-1], width).astype(dtype)


class MXLinear:
    def __init__(self, weight, scales=None, *, mode=None, bits=None, group_size=32, act_quant=False):
        self.weight = weight
        self.scales = scales
        self.act_quant = act_quant
        if scales is not None:
            if bits is None:
                bits = weight.shape[-1] * 32 // (scales.shape[-1] * group_size)
            mode = mode or f"mxfp{bits}"
            if mode != f"mxfp{bits}" or bits not in (4, 8) or group_size != 32:
                raise ValueError("invalid MXFP projection")
            if (weight.dtype != mx.uint32 or scales.dtype != mx.uint8
                    or weight.shape[:-1] != scales.shape[:-1]
                    or weight.shape[-1] * 32 != scales.shape[-1] * group_size * bits):
                raise ValueError("invalid MXFP weight or scale layout")
        self.mode, self.bits, self.group_size = mode, bits, group_size

    def __call__(self, x):
        if self.act_quant:
            x = quantize_activation(x)
        if self.scales is None:
            return linear_f32(x, self.weight) if x.dtype == mx.float32 else x @ self.weight.T
        # MLX 0.31.2 dispatches different MXFP kernels on wide batches.
        # Small batches preserve the decode kernel's rounding on the M4.
        flat = x.reshape(-1, x.shape[-1])
        parts = [mx.quantized_matmul(part, self.weight, self.scales, transpose=True,
                                     group_size=self.group_size, bits=self.bits, mode=self.mode)
                 for part in mx.split(flat, list(range(MXFP_BATCH_ROWS, flat.shape[0], MXFP_BATCH_ROWS)),
                                      axis=0)]
        return mx.concatenate(parts, axis=0).reshape(*x.shape[:-1], self.weight.shape[0])


class MXSwitchLinear(MXLinear):
    def __call__(self, x, ids, *, lhs_indices=None, sorted_indices=False):
        if self.act_quant:
            x = quantize_activation(x)
        if self.scales is None:
            return mx.gather_mm(x, self.weight.swapaxes(-1, -2), lhs_indices=lhs_indices, rhs_indices=ids)
        return mx.gather_qmm(x, self.weight, self.scales, lhs_indices=lhs_indices,
                             rhs_indices=ids, transpose=True, group_size=self.group_size,
                             bits=self.bits, mode=self.mode, sorted_indices=sorted_indices)
