"""Remote backing for oMLX's positional expert reads and Engram tensor reader."""

from dataclasses import dataclass
import logging
import operator
import os
from pathlib import Path

import numpy as np

from ._arrays import allocate, layout, mx
from .client import TbWeightClient
from .protocol import writable_bytes

_logger = logging.getLogger("mlx_tb_moe.omlx_adapter")
_READ_CHUNK = 64 * 1024 * 1024


def local_first_enabled(default=False):
    """Return True when OMLX_TB4_LOCAL_FIRST enables native local-shard fast path."""
    raw = os.environ.get("OMLX_TB4_LOCAL_FIRST")
    if raw is None:
        return bool(default)
    return raw.strip().lower() in ("1", "true", "yes", "on")


def all_expert_shards_local(model_dir, mapping):
    """Return True iff every routed-expert and MTP shard in `mapping` exists locally."""
    if model_dir is None or not isinstance(mapping, dict):
        return False
    root = Path(model_dir).expanduser()
    needed = {
        fname
        for key, fname in mapping.items()
        if isinstance(fname, str)
        and (
            ".ffn.experts." in key
            or ".mlp.switch_mlp." in key
            or key.startswith("language_model.mtp.")
            or key.startswith("mtp.")
        )
    }
    return bool(needed) and all((root / fname).is_file() for fname in needed)


def open_tb_client(endpoint="127.0.0.1:9555", *, streams=8, timeout=30.0, verify=False, backend=None):
    """Select RustTbWeightClient (default) or TbWeightClient via OMLX_TB4_CLIENT=rust|python."""
    choice = (backend if backend is not None else os.environ.get("OMLX_TB4_CLIENT", "rust")).strip().lower()
    if choice not in ("rust", "python", "auto"):
        raise ValueError(f"unsupported OMLX_TB4_CLIENT={choice!r}; expected 'rust' or 'python'")
    if choice == "python":
        return TbWeightClient(endpoint, streams=streams, timeout=timeout, verify=verify)
    options = {}
    if directory := os.environ.get("OMLX_TB4_NVME_CACHE_DIR"):
        options["nvme_cache_dir"] = directory
        options["nvme_max_bytes"] = int(os.environ.get("OMLX_TB4_NVME_MAX_GB", "64")) * 1024**3
    try:
        from .rust_client import RustTbWeightClient

        return RustTbWeightClient(endpoint, streams=streams, timeout=timeout, verify=verify, **options)
    except OSError as exc:
        _logger.warning("RustTbWeightClient unavailable (%s); falling back to Python TbWeightClient", exc)
        return TbWeightClient(endpoint, streams=streams, timeout=timeout, verify=verify)


class _MetalBackedArray(np.ndarray):
    """NumPy ndarray view that pins its backing MLX Metal buffer for its exact lifetime."""

    _owner = None


def _pin_owner(dst, owner):
    if owner is None:
        return dst
    view = dst.view(_MetalBackedArray)
    view._owner = owner
    return view


@dataclass(frozen=True)
class RemoteSlab:
    key: str
    key_id: int
    expert: int | None
    offset: int
    nbytes: int
    dtype: str
    shape: tuple


class RemoteExpertOffloadPlan:
    def __new__(
        cls,
        client,
        path=None,
        raw=None,
        mapping=None,
        config=None,
        fraction=None,
        *,
        mtp_resident=False,
        base_cls=None,
    ):
        if cls is RemoteExpertOffloadPlan and config is not None and fraction is not None:
            return cls.for_omlx(
                client,
                config,
                fraction,
                path=path,
                raw=raw,
                mapping=mapping,
                mtp_resident=mtp_resident,
                base_cls=base_cls,
            )
        return super().__new__(cls)

    def __init__(
        self,
        client,
        path=None,
        raw=None,
        mapping=None,
        config=None,
        fraction=None,
        *,
        mtp_resident=False,
        base_cls=None,
    ):
        if getattr(self, "_tb_initialized", False):
            return
        self.client = client
        self.tensors = {t["key"]: t for t in client.hello()["tensors"]}
        self._closed = False
        self._tb_initialized = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @classmethod
    def for_omlx(
        cls,
        client,
        config,
        fraction,
        *,
        path=None,
        raw=None,
        mapping=None,
        mtp_resident=False,
        base_cls=None,
        local_first=None,
    ):
        """Keep oMLX's native validation, projection decode and slot policy."""
        if base_cls is None:
            from omlx.patches.deepseek_v41.moe_offload import ExpertOffloadPlan as base_cls
        if not isinstance(base_cls, type):
            raise TypeError(
                f"ExpertOffloadPlan base_cls must be a class, got {type(base_cls).__name__}; "
                "pass base_cls=orig_plan_cls when patching omlx.patches.deepseek_v41.moe_offload.ExpertOffloadPlan"
            )
        use_local = local_first_enabled() if local_first is None else bool(local_first)
        if use_local and all_expert_shards_local(path, mapping):
            return base_cls(
                str(path),
                raw if raw is not None else {},
                mapping,
                config,
                fraction,
                mtp_resident=mtp_resident,
            )

        class Plan(cls, base_cls):
            def _header(self, filename):
                return self._remote_headers[filename]

        manifest = client.hello()
        if manifest["format"] != "safetensors":
            raise ValueError("oMLX expert projections require a safetensors checkpoint")
        plan = super(RemoteExpertOffloadPlan, Plan).__new__(Plan)
        RemoteExpertOffloadPlan.__init__(plan, client)
        remote_mapping = {}
        plan._remote_headers = {}
        for key, tensor in plan.tensors.items():
            shard = manifest["shards"][tensor["shard"]]
            remote_mapping[key] = shard
            plan._remote_headers.setdefault(shard, {})[key] = {
                "dtype": tensor["dtype"], "shape": tensor["shape"],
                "data_offsets": [0, tensor["nbytes"]],
            }
        # The native constructor reads through _header. All positional reads use TBMOE.
        base_cls.__init__(
            plan,
            str(path) if path is not None else ".",
            raw if raw is not None else (manifest.get("config") or {}),
            mapping if mapping is not None else remote_mapping,
            config,
            fraction,
            mtp_resident=mtp_resident,
        )
        return plan

    def slab(self, key, expert=None):
        tensor = self.tensors[key]
        shape = tuple(tensor["shape"])
        nbytes = tensor["nbytes"]
        offset = 0
        if expert is not None:
            expert = operator.index(expert)
            if not shape or not 0 <= expert < shape[0]:
                raise IndexError(f"expert {expert} outside {key}")
            if nbytes % shape[0]:
                raise ValueError(f"{key} does not have byte-aligned expert slices")
            nbytes //= shape[0]
            offset = expert * nbytes
            shape = shape[1:]
        return RemoteSlab(key, tensor["key_id"], expert, offset, nbytes, tensor["dtype"], shape)

    def read(self, slab):
        dst = bytearray(slab.nbytes)
        self.read_into(slab, dst)
        return dst

    def read_into(self, slab, dst):
        if self._closed:
            raise RuntimeError("MoE expert store is closed")
        view = writable_bytes(dst)
        if len(view) != slab.nbytes:
            raise ValueError(f"slot size does not match tensor data: {slab.key}")
        for offset in range(0, slab.nbytes, _READ_CHUNK):
            end = min(offset + _READ_CHUNK, slab.nbytes)
            self.client.get_slabs_into([(slab.key_id, slab.offset + offset, end - offset)], [view[offset:end]])
        return len(view)

    def prefetch_experts(self, layer, experts):
        return self.client.prefetch_experts(layer, experts)

    def close(self):
        """Close this plan while leaving the shared client available to other readers."""
        self._closed = True


class RemoteTensorFile:
    def __init__(self, client, path=None, filename=None):
        self.client = client
        self.path = path
        self.filename = filename
        manifest = client.hello()
        shards = manifest.get("shards") or []
        self.plan = RemoteExpertOffloadPlan(client)
        shard_idx = shards.index(filename) if filename is not None and filename in shards else None
        self.header = {
            key: {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [0, t["nbytes"]]}
            for key, t in self.plan.tensors.items()
            if shard_idx is None or t["shard"] == shard_idx
        }
        tensors = {t["key_id"]: t["key"] for t in manifest["tensors"]}
        self._tables = {tensors[c["key_id"]]: (table["table_id"], table["num_rows"], c)
                        for table in manifest["engram_tables"] for c in table["components"]}
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Engram tensor file is closed")

    def advise_rows(self, key, rows):
        self._check_open()
        table, _, _ = self._tables[key]
        ids = tuple(int(i) for i in np.asarray(rows).flat)
        return self.client.submit_prefetch(self.client.prefetch_engram, table, ids)

    def read(self, key, rows=None, *, metal_backed=False):
        self._check_open()
        if rows is None:
            slab = self.plan.slab(key)
            dt, shape = layout(slab.dtype, slab.shape, slab.nbytes)
            dtype = slab.dtype if dt.itemsize > 1 or dt.kind != "u" else "U8"
            dst, owner = allocate(shape, dtype, use_mlx=metal_backed and mx is not None)
            self.plan.read_into(slab, dst)
            return _pin_owner(dst, owner), slab.dtype
        table, num_rows, component = self._tables[key]
        indices = np.asarray(rows)
        if indices.size and (indices.dtype.kind not in "ui" or indices.min() < 0 or indices.max() >= num_rows):
            raise IndexError("Engram row outside table")
        dt, shape = layout(component["dtype"], component["shape"], component["row_bytes"])
        dst = np.empty((*indices.shape, *shape), dtype=dt)
        kind = component["comp_kind"]
        self.client.get_engram_into(table, indices.flat, {kind: dst}, 1 << kind)
        return dst, component["dtype"]

    def close(self):
        self._closed = True
