#!/usr/bin/env python3
"""
Non-destructive in-memory TB4 integration launcher for oMLX 0.8.5 (`omlx.cli.main`).

Installs surgical in-memory hooks ONLY for a single remote-backed DeepSeek-V4.1 model
directory (`--tb4-model-dir`) so `omlx 0.8.5` streams Engram tables & cold MoE experts
from the Rust `tb-weight-srv` over Thunderbolt 4 (`mlx_tb_moe.omlx_adapter`) while:
  - Making ZERO edits to installed oMLX package files
  - Leaving all other local models 100% untouched
  - Never touching an existing default `:8000` oMLX daemon or `~/.omlx`

Verified oMLX 0.8.5 hook seams (inspected 2026-12-06):
  1. omlx.patches.deepseek_v41.residency.{checkpoint_signature, header_with_offset}
  2. omlx.patches.deepseek_v41.storage.TensorFile (DiskEngramEmbedding & shared-shard reads)
  3. omlx.patches.deepseek_v41.moe_offload.ExpertOffloadPlan (_ExpertSlots DMA via read/read_into)
  4. omlx.model_discovery.estimate_model_size (memory admission & fit_resident_fraction)
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any

logger = logging.getLogger("omlx_tb4_launcher")


def _install_eviction_and_stats_hooks(dsv41_moe: Any) -> dict[str, Any]:
    """
    Non-destructive in-memory hook on `dsv41_moe._ExpertSlots`:
      1. Tracks aggregate `(hits, misses, fetched_bytes)` across all 40 expert banks
         and logs periodic + atexit `hit_rate=<pct>%` telemetry for `run_dsv41_bench.py`.
      2. When `OMLX_TB4_EVICTION=slru`, replaces `_ExpertSlots`'s decayed-LFU eviction
         (`_score`, `_hotness`, `_victim`, `_resize`) with Segmented LRU (`SLRU`:
         default 20% probation + 80% protected, configurable via
         `OMLX_TB4_SLRU_PROTECTED_FRAC`) while keeping `slot_of`, `free`, `hits`,
         `misses`, and `fetched_bytes` 100% intact.
    """
    policy = os.environ.get("OMLX_TB4_EVICTION", "lfu").strip().lower() or "lfu"
    prot_frac = float(os.environ.get("OMLX_TB4_SLRU_PROTECTED_FRAC", "0.80"))
    prot_frac = max(0.0, min(0.95, prot_frac))
    log_interval_s = float(os.environ.get("OMLX_TB4_STATS_INTERVAL_S", "15.0"))

    slots_cls = dsv41_moe._ExpertSlots
    if getattr(slots_cls, "_omlx_tb4_eviction_hooked", False):
        return {"policy": policy, "protected_frac": prot_frac, "already_hooked": True}

    orig_init = slots_cls.__init__
    orig_ensure_ids = slots_cls.ensure_ids
    orig_resize = slots_cls._resize

    banks: weakref.WeakSet[Any] = weakref.WeakSet()
    stats_lock = threading.Lock()
    stats_state = {"calls": 0, "last_log": time.monotonic(), "last_total": 0}

    def _emit_slot_stats(force: bool = False) -> None:
        live = [b for b in list(banks) if b is not None]
        if not live:
            return
        total_hits = sum(int(getattr(b, "hits", 0)) for b in live)
        total_misses = sum(int(getattr(b, "misses", 0)) for b in live)
        total = total_hits + total_misses
        if total == 0 or (not force and total == stats_state["last_total"]):
            return
        fetched_bytes = sum(int(getattr(b, "fetched_bytes", 0)) for b in live)
        hit_pct = 100.0 * total_hits / total
        stats_state["last_total"] = total
        stats_state["last_log"] = time.monotonic()
        logger.info(
            "[omlx_tb4_launcher] expert_slots policy=%s banks=%d hits=%d misses=%d hit_rate=%.2f%% fetched_gib=%.3f",
            policy,
            len(live),
            total_hits,
            total_misses,
            hit_pct,
            fetched_bytes / (1024**3),
        )

    atexit.register(_emit_slot_stats, True)

    def _prot_cap(capacity: int) -> int:
        if capacity <= 1:
            return 0
        return max(1, min(capacity - 1, int(round(capacity * prot_frac))))

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._slru_prob: dict[int, None] = {}
        self._slru_prot: dict[int, None] = {}
        with stats_lock:
            banks.add(self)

    def patched_ensure_ids(self, ids):
        res = orig_ensure_ids(self, ids)
        stats_state["calls"] += 1
        if (stats_state["calls"] & 255) == 0:
            now = time.monotonic()
            if now - stats_state["last_log"] >= log_interval_s:
                with stats_lock:
                    if time.monotonic() - stats_state["last_log"] >= log_interval_s:
                        _emit_slot_stats(force=False)
        return res

    slots_cls.__init__ = patched_init
    slots_cls.ensure_ids = patched_ensure_ids

    if policy == "slru":
        def slru_score(self, needed):
            self._clock += 1
            slot_of = self.slot_of
            prob = self._slru_prob
            prot = self._slru_prot
            pcap = _prot_cap(self.capacity)
            for expert in needed:
                if expert in slot_of:
                    # Resident hit: refresh MRU in protected, or promote probation -> protected
                    if expert in prot:
                        prot[expert] = prot.pop(expert)
                    else:
                        prob.pop(expert, None)
                        if pcap > 0:
                            prot[expert] = None
                            while len(prot) > pcap:
                                demoted = next(iter(prot))
                                prot.pop(demoted)
                                if demoted in slot_of:
                                    prob[demoted] = None
                        else:
                            prob[expert] = None
                else:
                    # Cold miss about to be installed: enter MRU of probation (scan-resistant)
                    prot.pop(expert, None)
                    prob.pop(expert, None)
                    prob[expert] = None

        def slru_hotness(self, expert, decay):
            # Used by _resize / release_slots: higher score is hotter (protected > probation).
            prot = self._slru_prot
            if expert in prot:
                # Preserve exact LRU -> MRU order within protected
                for idx, e in enumerate(prot):
                    if e == expert:
                        return 2.0 + (idx + 1) / (len(prot) + 1.0)
            prob = self._slru_prob
            if expert in prob:
                for idx, e in enumerate(prob):
                    if e == expert:
                        return 1.0 + (idx + 1) / (len(prob) + 1.0)
            return 0.0

        def slru_victim(self, protected):
            # 1. Evict LRU from probation first (scan-resistant)
            slot_of = self.slot_of
            prob = self._slru_prob
            stale_prob = []
            victim = None
            for expert in prob:
                if expert not in slot_of:
                    if expert not in protected:
                        stale_prob.append(expert)
                    continue
                if expert in protected:
                    continue
                victim = expert
                break
            for s in stale_prob:
                prob.pop(s, None)
            if victim is not None:
                prob.pop(victim, None)
                return victim

            # 2. Fallback: evict LRU from protected segment
            prot = self._slru_prot
            stale_prot = []
            for expert in prot:
                if expert not in slot_of:
                    if expert not in protected:
                        stale_prot.append(expert)
                    continue
                if expert in protected:
                    continue
                victim = expert
                break
            for s in stale_prot:
                prot.pop(s, None)
            if victim is not None:
                prot.pop(victim, None)
                return victim

            # 3. Defensive fallback: LRU order of slot_of
            for expert in slot_of:
                if expert not in protected:
                    return expert
            return None

        def slru_resize(self, capacity):
            orig_resize(self, capacity)
            slot_of = self.slot_of
            self._slru_prob = {e: None for e in self._slru_prob if e in slot_of}
            self._slru_prot = {e: None for e in self._slru_prot if e in slot_of}
            pcap = _prot_cap(self.capacity)
            while len(self._slru_prot) > pcap:
                demoted = next(iter(self._slru_prot))
                self._slru_prot.pop(demoted)
                self._slru_prob[demoted] = None

        slots_cls._score = slru_score
        slots_cls._hotness = slru_hotness
        slots_cls._victim = slru_victim
        slots_cls._resize = slru_resize
        logger.info(
            "[omlx_tb4_launcher] Installed SLRU eviction hook on _ExpertSlots (protected=%.0f%%, probation=%.0f%%)",
            prot_frac * 100.0,
            (1.0 - prot_frac) * 100.0,
        )
    else:
        logger.info(
            "[omlx_tb4_launcher] Keeping stock oMLX decayed-LFU eviction on _ExpertSlots (with slot hit-rate telemetry)",
        )

    slots_cls._omlx_tb4_eviction_hooked = True
    return {"policy": policy, "protected_frac": prot_frac}


def _load_remote_headers(model_dir: Path, client: Any) -> dict[str, tuple[dict[str, Any], int, int]]:
    """
    Load per-shard safetensors headers for remote shards.
    Checks local `<model_dir>/tb4_shard_headers.json` first (fast offline metadata cache),
    or falls back to querying `client.get_shard_headers()` if exposed by mlx_tb_moe.
    Returns: { filename: (header_dict, data_start_offset, virtual_file_size) }
    """
    cache_file = model_dir / "tb4_shard_headers.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text())
        out: dict[str, tuple[dict[str, Any], int, int]] = {}
        for fname, rec in raw.items():
            out[fname] = (rec["header"], int(rec["data_start"]), int(rec["file_size"]))
        return out
    if hasattr(client, "get_shard_headers"):
        return client.get_shard_headers()
    return {}


def install_tb4_hooks(
    tb4_model_dir: Path,
    tb4_addr: str,
    mlx_tb_moe_python: Path | None = None,
) -> dict[str, Any]:
    """Install in-memory oMLX 0.8.5 hooks scoped strictly to `tb4_model_dir`."""
    if mlx_tb_moe_python is not None and str(mlx_tb_moe_python) not in sys.path:
        sys.path.insert(0, str(mlx_tb_moe_python))

    target_root = tb4_model_dir.expanduser().resolve()

    import omlx.model_discovery as model_discovery
    import omlx.patches.deepseek_v41.loading as dsv41_loading
    import omlx.patches.deepseek_v41.moe_offload as dsv41_moe
    import omlx.patches.deepseek_v41.residency as dsv41_residency
    import omlx.patches.deepseek_v41.storage as dsv41_storage
    from mlx_tb_moe.omlx_adapter import RemoteExpertOffloadPlan, RemoteTensorFile, open_tb_client

    streams = int(os.environ.get("OMLX_TB4_STREAMS", "8"))
    client = open_tb_client(tb4_addr, streams=streams)
    remote_headers = _load_remote_headers(target_root, client)

    def _is_target_dir(p: str | Path) -> bool:
        try:
            return Path(p).expanduser().resolve() == target_root
        except Exception:
            return False

    def _is_remote_shard(p: str | Path) -> str | None:
        pp = Path(p).expanduser()
        try:
            parent = pp.parent.resolve()
        except Exception:
            return None
        if parent == target_root and not pp.exists():
            return pp.name
        return None

    # 1. Residency & header_with_offset hooks
    orig_header_with_offset = dsv41_residency.header_with_offset
    orig_checkpoint_sig = dsv41_residency.checkpoint_signature

    def patched_header_with_offset(filename: str, size: int, mtime_ns: int):
        fname = _is_remote_shard(filename)
        if fname is not None and fname in remote_headers:
            hdr, start, _fsize = remote_headers[fname]
            return hdr, start
        return orig_header_with_offset(filename, size, mtime_ns)

    def patched_checkpoint_signature(model_path: str | Path):
        if _is_target_dir(model_path):
            sig = list(orig_checkpoint_sig(model_path))
            present = {Path(item[0]).name for item in sig}
            for fname, (_hdr, _start, fsize) in sorted(remote_headers.items()):
                if fname not in present:
                    sig.append((str(target_root / fname), fsize, 0))
            return tuple(sorted(sig))
        return orig_checkpoint_sig(model_path)

    dsv41_residency.header_with_offset = patched_header_with_offset
    dsv41_residency.checkpoint_signature = patched_checkpoint_signature
    dsv41_moe.header_with_offset = patched_header_with_offset
    dsv41_moe.checkpoint_signature = patched_checkpoint_signature

    # 2. TensorFile hook (DiskEngramEmbedding + shared-shard normal_keys reads)
    orig_tensor_file = dsv41_storage.TensorFile

    def tensor_file_factory(path: str | Path):
        fname = _is_remote_shard(path)
        if fname is not None:
            return RemoteTensorFile(client=client, path=Path(path), filename=fname)
        return orig_tensor_file(path)

    dsv41_storage.TensorFile = tensor_file_factory
    dsv41_loading.TensorFile = tensor_file_factory

    # 3. ExpertOffloadPlan hook (_ExpertSlots DMA over TB4; pass orig_plan_cls to prevent subclassing recursion)
    #    When OMLX_TB4_LOCAL_FIRST=1 and all routed-expert + MTP shards exist locally on M1 Max NVMe,
    #    delegate directly to native orig_plan_cls (pure 6 GB/s NVMe direct-to-Metal DMA) while keeping
    #    remote Engram shards (00001..00002) streaming over TB4 via RemoteTensorFile!
    orig_plan_cls = dsv41_moe.ExpertOffloadPlan
    local_first = os.environ.get("OMLX_TB4_LOCAL_FIRST", "0").strip().lower() in ("1", "true", "yes")

    def plan_factory(path, raw, mapping, config, fraction, mtp_resident=False):
        if _is_target_dir(path):
            if local_first and isinstance(mapping, dict):
                needed_shards = {
                    fname
                    for key, fname in mapping.items()
                    if ".ffn.experts." in key or key.startswith("language_model.mtp.")
                }
                if needed_shards and all((target_root / fname).is_file() for fname in needed_shards):
                    logger.info(
                        "[omlx_tb4_launcher] OMLX_TB4_LOCAL_FIRST=1: all %d expert/MTP shards local -> native ExpertOffloadPlan (remote Engram stays on TB4)",
                        len(needed_shards),
                    )
                    return orig_plan_cls(path, raw, mapping, config, fraction, mtp_resident=mtp_resident)
            return RemoteExpertOffloadPlan.for_omlx(
                client,
                config,
                fraction,
                path=path,
                raw=raw,
                mapping=mapping,
                mtp_resident=mtp_resident,
                base_cls=orig_plan_cls,
            )
        return orig_plan_cls(path, raw, mapping, config, fraction, mtp_resident=mtp_resident)

    dsv41_moe.ExpertOffloadPlan = plan_factory
    eviction_info = _install_eviction_and_stats_hooks(dsv41_moe)

    # 4. Model discovery hooks (allow 0-shard remote stub dirs + accurate 1.05x size estimate)
    orig_missing_shards = model_discovery._missing_weight_shards
    orig_estimate_size = model_discovery.estimate_model_size

    def patched_missing_shards(model_dir: Path):
        if _is_target_dir(model_dir) and remote_headers:
            idx_path = Path(model_dir) / "model.safetensors.index.json"
            if idx_path.is_file():
                try:
                    index = json.loads(idx_path.read_text())
                    weight_map = index.get("weight_map") if isinstance(index, dict) else None
                except (OSError, ValueError):
                    weight_map = None
                if isinstance(weight_map, dict) and weight_map:
                    referenced = {
                        v for v in weight_map.values() if isinstance(v, str) and v.endswith(".safetensors")
                    }
                    missing = sorted(
                        v for v in referenced if not (Path(model_dir) / v).is_file() and v not in remote_headers
                    )
                    if not missing:
                        return None
                    return len(missing), missing[:3], "model.safetensors.index.json"
            return None
        return orig_missing_shards(model_dir)

    def patched_estimate_size(path: Path):
        if _is_target_dir(path) and remote_headers:
            local_bytes = sum(f.stat().st_size for f in Path(path).glob("*.safetensors") if f.is_file())
            remote_only = sum(
                fsize
                for fname, (_hdr, _start, fsize) in remote_headers.items()
                if not (target_root / fname).is_file()
            )
            total = local_bytes + remote_only
            if total <= 0:
                raise ValueError(f"No model weights found in {path}")
            return int(total * 1.05)
        return orig_estimate_size(path)

    model_discovery._missing_weight_shards = patched_missing_shards
    model_discovery.estimate_model_size = patched_estimate_size

    logger.info(
        "[omlx_tb4_launcher] Installed in-memory TB4 hooks for %s -> %s (%d remote shard headers)",
        target_root,
        tb4_addr,
        len(remote_headers),
    )
    return {
        "target_root": str(target_root),
        "tb4_addr": tb4_addr,
        "remote_shards": len(remote_headers),
        "eviction": eviction_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Launch oMLX 0.8.5 with non-destructive in-memory TB4 hooks for DeepSeek-V4.1",
        add_help=True,
    )
    ap.add_argument("--tb4-addr", default=os.environ.get("OMLX_TB4_ADDR", "[fe80::1%bridge0]:9555"))
    ap.add_argument("--tb4-model-dir", default=os.environ.get("OMLX_TB4_MODEL_DIR", ""))
    ap.add_argument("--mlx-tb-moe-python", default=os.environ.get("MLX_TB_MOE_PYTHON", ""))
    ap.add_argument("--check-only", action="store_true", help="Verify oMLX 0.8.5 hook points without starting server")
    args, remainder = ap.parse_known_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    if args.check_only:
        import omlx
        import omlx.cli
        import omlx.model_discovery
        import omlx.patches.deepseek_v41.loading
        import omlx.patches.deepseek_v41.moe_offload
        import omlx.patches.deepseek_v41.residency
        import omlx.patches.deepseek_v41.storage

        print(
            json.dumps(
                {
                    "omlx_version": getattr(omlx, "__version__", "unknown"),
                    "hooks_present": {
                        "residency.header_with_offset": hasattr(omlx.patches.deepseek_v41.residency, "header_with_offset"),
                        "residency.checkpoint_signature": hasattr(omlx.patches.deepseek_v41.residency, "checkpoint_signature"),
                        "storage.TensorFile": hasattr(omlx.patches.deepseek_v41.storage, "TensorFile"),
                        "moe_offload.ExpertOffloadPlan": hasattr(omlx.patches.deepseek_v41.moe_offload, "ExpertOffloadPlan"),
                        "model_discovery._missing_weight_shards": hasattr(omlx.model_discovery, "_missing_weight_shards"),
                        "model_discovery.estimate_model_size": hasattr(omlx.model_discovery, "estimate_model_size"),
                        "cli.main": hasattr(omlx.cli, "main"),
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.tb4_model_dir:
        install_tb4_hooks(
            Path(args.tb4_model_dir),
            args.tb4_addr,
            Path(args.mlx_tb_moe_python) if args.mlx_tb_moe_python else None,
        )

    from omlx.cli import main as omlx_main

    sys.argv = ["omlx", *remainder]
    return int(omlx_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
