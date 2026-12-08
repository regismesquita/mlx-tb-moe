"""Shared checkpoint storage and quantization operations."""

from math import prod

import numpy as np

try:
    import mlx.core as mx
except ImportError:
    mx = None

_DTYPES = {
    "U8": "u1", "U16": "<u2", "U32": "<u4", "U64": "<u8",
    "I8": "i1", "I16": "<i2", "I32": "<i4", "I64": "<i8",
    "BOOL": "?", "F16": "<f2", "BF16": "<u2", "F32": "<f4", "F64": "<f8",
    "F8_E4M3": "u1", "F8_E4M3FN": "u1", "F8_E5M2": "u1", "F8_E8M0": "u1", "F8_E8M0FNU": "u1",
}


def layout(dtype, shape, nbytes):
    dt = np.dtype(_DTYPES.get(dtype, "u1"))
    if dtype in _DTYPES and prod(shape) * dt.itemsize == nbytes:
        return dt, tuple(shape)
    return np.dtype("u1"), (nbytes,)


def allocate(shape, dtype, *, use_mlx):
    if not use_mlx:
        return np.empty(shape, dtype=_DTYPES.get(dtype, "u1")), None
    dtype_name = {
        "U8": "uint8", "U16": "uint16", "U32": "uint32", "U64": "uint64",
        "I8": "int8", "I16": "int16", "I32": "int32", "I64": "int64",
        "BOOL": "bool_", "F16": "float16", "F32": "float32", "BF16": "bfloat16",
    }.get(dtype, "uint8")
    owner = mx.contiguous(mx.zeros(shape, dtype=getattr(mx, dtype_name)))
    if owner.size == 0:
        return np.empty(shape, dtype=_DTYPES.get(dtype, "u1")), owner
    alias = owner.view(mx.uint16) if dtype == "BF16" else owner
    mx.eval(owner, alias)
    host = np.asarray(memoryview(alias))
    if not host.flags.writeable or not host.flags.c_contiguous or host.flags.owndata:
        raise BufferError("MLX did not expose a writable contiguous slot buffer")
    return host, owner


def floats(values, dtype):
    if dtype == "BF16":
        return (values.astype(np.uint32) << 16).view(np.float32)
    return values


def _fp8(values):
    exponent = ((values >> 3) & 15).astype(np.int32)
    mantissa = (values & 7).astype(np.float32)
    magnitude = np.where(exponent == 0, np.ldexp(mantissa, -9),
                         np.ldexp(1 + mantissa / 8, exponent - 7))
    magnitude = np.where((exponent == 15) & (mantissa == 7), np.nan, magnitude)
    return np.where(values & 128, -magnitude, magnitude)


def dequantize_numpy(weight, scales, biases, *, bits, group_size, mode):
    if weight.shape[:-1] != scales.shape[:-1] or group_size <= 0 or weight.dtype != np.uint32:
        raise ValueError("invalid packed weight or scale shape")
    width = scales.shape[-1] * group_size
    if bits < 2 or bits > 8 or weight.shape[-1] * 32 != width * bits:
        raise ValueError("packed weights do not match the group size and bit width")
    positions = np.arange(width, dtype=np.int64) * bits
    word, shift = positions // 32, positions % 32
    low = np.take(weight, word, axis=-1).astype(np.uint64)
    high = np.take(weight, np.minimum(word + 1, weight.shape[-1] - 1), axis=-1).astype(np.uint64)
    codes = (((low | (high << np.uint64(32))) >> shift.astype(np.uint64)) & ((1 << bits) - 1)).astype(np.uint8)
    codes = codes.reshape(*scales.shape, group_size)
    if mode == "affine":
        if biases is None or biases.shape != scales.shape:
            raise ValueError("affine quantization requires one bias per scale")
        values = codes.astype(np.float32) * scales[..., None] + biases[..., None]
    elif mode in ("mxfp4", "mxfp8"):
        if (mode == "mxfp4" and bits != 4) or (mode == "mxfp8" and bits != 8):
            raise ValueError("invalid microscaling bit width")
        if group_size != 32 or scales.dtype != np.uint8 or biases is not None:
            raise ValueError("MXFP quantization requires E8M0 scales and 32-element groups")
        multiplier = np.ldexp(np.ones_like(scales, dtype=np.float32), scales.astype(np.int32) - 127)
        multiplier = np.where(scales == 255, np.nan, multiplier)
        if mode == "mxfp4":
            levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
            magnitude = levels[codes & 7]
            decoded = np.where(codes & 8, -magnitude, magnitude)
        else:
            decoded = _fp8(codes)
        values = decoded * multiplier[..., None]
    else:
        raise ValueError(f"unsupported quantization mode {mode!r}")
    return values.reshape(*scales.shape[:-1], width)
