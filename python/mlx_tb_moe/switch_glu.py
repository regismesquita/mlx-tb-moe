"""Paged SwiGLU with MLX gather kernels and a NumPy implementation."""

from math import prod

import numpy as np

from ._arrays import dequantize_numpy, floats, mx

_Module = object
if mx is not None:
    from mlx.nn import Module as _Module


class PagedSwitchGLU(_Module):
    def __init__(self, bank, layer, *, mode=None, bits=None, group_size=None,
                 predict_next=None, swiglu_limit=None, activation=None):
        super().__init__()
        self._bank = bank
        self._layer = layer
        self._predict_next = predict_next
        self._activation = activation
        self._specs = {}
        config = bank.manifest.get("config") or {}
        text = config.get("text_config", config)
        self._swiglu_limit = text.get("swiglu_limit") if swiglu_limit is None else swiglu_limit
        quantization = config.get("quantization") or config.get("quantization_config") or {}
        state = bank.layers[layer]
        self._slot_readers = state.slot_readers
        self._reader_lock = state.reader_lock
        fields = state.descriptors
        for proj in range(3):
            weight = fields.get((proj, 0))
            scales = fields.get((proj, 1))
            if weight is None or len(weight["shape"]) != 2:
                raise ValueError(f"missing matrix for projection {proj}")
            if scales is None:
                if weight["dtype"] not in ("F16", "BF16", "F32"):
                    raise ValueError("packed GGUF tensors can be served as bytes but need GGML kernels")
                self._specs[proj] = None
                continue
            key = bank.manifest["tensors"][weight["key_id"]]["key"].removesuffix(".weight")
            native = config.get("omlx_deepseek_v41") or {}
            per_weight = native.get("quantized_modules", {}).get(key, quantization.get(key, {}))
            cfg = {**quantization, **per_weight} if isinstance(per_weight, dict) else quantization
            affine = (proj, 2) in fields
            input_size = fields[(2 if proj < 2 else 0, 0)]["shape"][0]
            default_group = input_size // scales["shape"][-1]
            default_bits = weight["shape"][-1] * 32 // input_size
            bit_width = bits or cfg.get("bits", default_bits)
            projection_mode = mode or cfg.get("mode") or ("affine" if affine else f"mxfp{bit_width}")
            if projection_mode not in ("affine", "mxfp4", "mxfp8"):
                raise ValueError(f"unknown quantization mode {projection_mode!r}")
            if affine != (projection_mode == "affine"):
                raise ValueError("quantization mode and bias fields disagree")
            self._specs[proj] = (projection_mode, group_size or cfg.get("group_size", default_group), bit_width)

    def _project(self, x, slots, proj):
        state = self._bank.layers[self._layer]
        weight = state.compute[(proj, 0)]
        spec = self._specs[proj]
        if self._bank.use_mlx:
            if spec is None:
                return mx.gather_mm(x, weight.swapaxes(-1, -2), rhs_indices=slots)
            mode, group, bits = spec
            return mx.gather_qmm(x, weight, state.compute[(proj, 1)], state.compute.get((proj, 2)),
                                 rhs_indices=slots, transpose=True, group_size=group, bits=bits, mode=mode)

        raw = weight[slots]
        weight = floats(raw, state.descriptors[(proj, 0)]["dtype"])
        out_dtype = np.result_type(x.dtype, weight.dtype) if spec is None else x.dtype
        if spec is not None:
            mode, group, bits = spec
            scales = floats(state.compute[(proj, 1)][slots], state.descriptors[(proj, 1)]["dtype"])
            biases = None
            if (proj, 2) in state.compute:
                biases = floats(state.compute[(proj, 2)][slots], state.descriptors[(proj, 2)]["dtype"])
            weight = dequantize_numpy(weight, scales, biases, bits=bits, group_size=group, mode=mode)
            if mode == "affine":
                out_dtype = np.result_type(x.dtype, scales.dtype, biases.dtype)
        return np.matmul(x.astype(np.float32, copy=False),
                         weight.swapaxes(-1, -2).astype(np.float32, copy=False)).astype(out_dtype, copy=False)

    def __call__(self, x, inds, *, predicted_ids=None):
        use_mlx = self._bank.use_mlx
        xp = mx if use_mlx else np
        x = mx.array(x) if use_mlx and not isinstance(x, mx.array) else x
        x = x if use_mlx else np.asarray(x)
        ids = np.asarray(inds)
        if use_mlx and self._layer != self._bank._last_layer:
            self._bank.clear_completed_readers(self._layer)
        if ids.ndim == 0 or ids.shape[:-1] != tuple(x.shape[:-1]):
            raise ValueError("inds must match the input batch dimensions followed by top_k")
        with self._bank.pinned(self._layer, ids) as slot_ids:
            if prod(ids.shape[:-1]) == 1:
                if predicted_ids is None and self._predict_next is not None:
                    predicted_ids = self._predict_next(self._layer + 1, ids)
                if predicted_ids is not None:
                    unique = tuple(dict.fromkeys(np.asarray(predicted_ids).reshape(-1).tolist()))
                    self._bank.prefetch_next(self._layer + 1, unique)
            slots = mx.array(slot_ids) if use_mlx else slot_ids
            expanded = xp.expand_dims(x, (-2, -3))
            gate = self._project(expanded, slots, 0)
            up = self._project(expanded, slots, 1)
            if self._swiglu_limit is not None:
                limit = self._swiglu_limit
                gate = xp.minimum(gate, limit)
                up = xp.clip(up, -limit, limit)
            if self._activation is not None:
                hidden = self._activation(up, gate)
            elif use_mlx:
                hidden = (gate * mx.sigmoid(gate)) * up
            else:
                with np.errstate(over="ignore"):
                    hidden = (gate / (1 + np.exp(-gate))) * up
            output = self._project(hidden, slots, 2).squeeze(-2)
            if use_mlx:
                used_slots = set(map(int, slot_ids.flat))
                with self._reader_lock:
                    for slot in used_slots:
                        self._slot_readers.setdefault(slot, []).append(output)
            return output


OnDemandSwitchGLU = PagedSwitchGLU
