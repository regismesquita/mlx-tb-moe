#!/usr/bin/env python3
"""Measure Qwen4 expert paging and require exact output parity."""

import argparse
from contextlib import ExitStack, contextmanager
import gc
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "python"))

import numpy as np

from mlx_tb_moe import (PagedExpertBank, PagedSwitchGLU, RustPagedExpertBank,
                        RustTbWeightClient, TbWeightClient)
from mlx_tb_moe._arrays import mx
from mlx_tb_moe.cache import _slot_storage

_VERIFY_ARMS = ("naive", "py-lru", "rs-lru", "rs-lfu", "rs-slru", "rs-3tier")
_FULL_ARMS = ("baseline", "naive", "py-lru", "rs-paged", "rs-3tier")
_QWEN_LAYERS = tuple(range(40))
_EXPERTS, _TOP_K, _HIDDEN = 256, 8, 2048


class NaiveExpertBank(PagedExpertBank):
    @contextmanager
    def pinned(self, layer, expert_ids, *, before_overwrite=None):
        state = self.layers[layer]
        with state.lock:
            state.expert_to_slot[:] = [-1] * len(state.expert_to_slot)
            state.slot_to_expert[:] = [-1] * len(state.slot_to_expert)
            yield self.ensure_and_remap(layer, expert_ids, before_overwrite=before_overwrite)


def _tokenwise(switch, x, ids):
    flat_x = x.reshape(-1, x.shape[-1])
    flat_ids = ids.reshape(-1, ids.shape[-1])
    values = [switch(flat_x[i:i + 1], flat_ids[i:i + 1]) for i in range(len(flat_x))]
    return mx.concatenate(values).reshape(*ids.shape, x.shape[-1])


def _new_bank(stack, args, arm, slots, layers, nvme):
    native = arm.startswith("rs-")
    client_type = RustTbWeightClient if native else TbWeightClient
    client = stack.enter_context(client_type(args.tb4_addr, streams=args.streams,
                                             timeout=args.timeout, verify=args.verify_blake3))
    options = dict(k_slots=slots, layer_ids=layers, use_mlx=True)
    if native:
        policy = arm.removeprefix("rs-") if arm in ("rs-lru", "rs-lfu", "rs-slru") else args.policy
        bank = stack.enter_context(RustPagedExpertBank(
            client, policy=policy, nvme_cache_dir=nvme if arm == "rs-3tier" else None, **options))
    else:
        bank = (NaiveExpertBank if arm == "naive" else PagedExpertBank)(client, **options)
    return client, bank


class NextLayerRoutes:
    """Predict the next layer from its last observed route."""

    def __init__(self):
        self.previous = {}

    def callback(self, layer):
        def predict(next_layer, ids):
            self.previous[layer] = tuple(dict.fromkeys(ids.reshape(-1).tolist()))
            return self.previous.get(next_layer)

        return predict


def _check_manifest(manifest, layers, config):
    text = config["text_config"]
    if (text["num_hidden_layers"], text["num_experts"], text["num_experts_per_tok"],
            text["hidden_size"], text["moe_intermediate_size"]) != (40, 256, 8, 2048, 512):
        raise ValueError("expected a Qwen4-35B-A3B checkpoint")
    remote = {layer["layer_id"]: layer for layer in manifest["layers"]}
    for index in layers:
        layer = remote.get(index)
        if layer is None or layer["num_experts"] != _EXPERTS or len(layer["tensors"]) != 9:
            raise ValueError(f"server lacks the nine Qwen4 expert fields for layer {index}")
        for field in layer["tensors"]:
            projection = ("gate_proj", "up_proj", "down_proj")[field["proj_id"]]
            kind = ("weight", "scales", "biases")[field["field_kind"]]
            key = f"language_model.model.layers.{index}.mlp.switch_mlp.{projection}.{kind}"
            outer, inner = (2048, 512) if projection == "down_proj" else (512, 2048)
            dims = [outer, inner // (8 if kind == "weight" else 64)]
            tensor = manifest["tensors"][field["key_id"]]
            if (tensor["key"] != key or field["shape"] != dims
                    or field["dtype"] != ("U32" if kind == "weight" else "BF16")):
                raise ValueError(f"unexpected expert layout for {key}")
    return remote


def _read_resident(model, manifest, descriptors):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    headers, weights = {}, {}
    with ExitStack() as stack:
        for desc in descriptors:
            host, compute, fields = _slot_storage(desc, _EXPERTS, True)
            for key, field in fields.items():
                name = manifest["tensors"][field["key_id"]]["key"]
                file = index[name]
                if file not in headers:
                    source = stack.enter_context((model / file).open("rb"))
                    size = int.from_bytes(source.read(8), "little")
                    headers[file] = source, 8 + size, json.loads(source.read(size))
                source, start, header = headers[file]
                item = header[name]
                begin, end = item["data_offsets"]
                view = memoryview(host[key]).cast("B")
                if (item["shape"] != [_EXPERTS, *field["shape"]]
                        or item["dtype"] != field["dtype"] or end - begin != view.nbytes):
                    raise ValueError(f"checkpoint expert tensor disagrees with HELLO for {name}")
                source.seek(start + begin)
                if source.readinto(view) != view.nbytes:
                    raise EOFError(f"incomplete tensor {name}")
            weights[desc["layer_id"]] = compute
    return weights


def _reference(fields, x, ids):
    ids = mx.array(ids)

    def project(values, proj):
        return mx.gather_qmm(values, fields[proj, 0], fields[proj, 1], fields[proj, 2],
                             rhs_indices=ids, transpose=True, group_size=64, bits=4, mode="affine")

    expanded = mx.expand_dims(x, (-2, -3))
    gate = project(expanded, 0)
    up = project(expanded, 1)
    output = project((gate * mx.sigmoid(gate)) * up, 2).squeeze(-2)
    mx.eval(output)
    return output


def _workload(layers, steps, seed):
    rng = np.random.default_rng(seed)
    n_hot = 24
    probabilities = np.arange(1, n_hot + 1, dtype=np.float64) ** -1.26
    probabilities /= probabilities.sum()
    permutations = {layer: rng.permutation(_EXPERTS) for layer in layers}
    outlier_cursor = n_hot
    for step in range(steps):
        burst = 11 <= step % 16 < 15
        batch = {}
        for layer in layers:
            order = permutations[layer]
            if burst:
                ranks = n_hot + (np.arange(_TOP_K) + outlier_cursor - n_hot) % (_EXPERTS - n_hot)
                ids = np.stack((order[ranks], order[ranks[::-1]]))
            else:
                ids = np.stack([order[rng.choice(n_hot, _TOP_K, replace=False, p=probabilities)]
                                for _ in range(2)])
                if step % 5 == 0:
                    ids[1, -1] = order[rng.integers(n_hot, _EXPERTS)]
            x = mx.array(rng.standard_normal((len(ids), _HIDDEN), dtype=np.float32)).astype(mx.bfloat16)
            batch[layer] = x, ids.astype(np.uint32)
        if burst:
            outlier_cursor += _TOP_K
        yield batch


def _server_delta(before, after):
    return {name: after[name] - before[name] for name in before}


def _verify(args, disk):
    layers = tuple(range(args.layers))
    slots = int(_EXPERTS * args.fraction)
    if slots < 2 * _TOP_K:
        raise ValueError("the two-token verification workload requires at least 16 slots")
    config = json.loads((args.model / "config.json").read_text())
    with RustTbWeightClient(args.tb4_addr, streams=args.streams, timeout=args.timeout,
                            verify=args.verify_blake3) as client:
        manifest = client.hello()
    descriptors = _check_manifest(manifest, layers, config)
    resident = _read_resident(args.model, manifest, (descriptors[i] for i in layers))
    trace = list(_workload(layers, args.steps, args.seed))
    reference = [{layer: _reference(resident[layer], *batch[layer]) for layer in layers}
                 for batch in trace]
    del resident
    mx.clear_cache()
    rows = []
    for arm in args.arms:
        print(f"Verifying {arm} on {len(layers)} layers", file=sys.stderr, flush=True)
        capacity = _TOP_K if arm == "naive" else slots
        with ExitStack() as stack:
            client, bank = _new_bank(stack, args, arm, capacity, layers, disk)
            routes = NextLayerRoutes()
            switches = {
                layer: PagedSwitchGLU(bank, layer, predict_next=routes.callback(layer)
                                     if arm.startswith("rs-") and layer + 1 in layers else None)
                for layer in layers
            }
            before = client.ping_stats()
            max_error = 0.0
            elapsed = 0.0
            for batch, expected in zip(trace, reference):
                for layer, switch in switches.items():
                    x, ids = batch[layer]
                    start = time.perf_counter()
                    output = _tokenwise(switch, x, ids) if arm == "naive" else switch(x, ids)
                    mx.eval(output)
                    elapsed += time.perf_counter() - start
                    diff = mx.abs(output.astype(mx.float32) - expected[layer].astype(mx.float32))
                    error = mx.max(diff).item()
                    if not np.isfinite(error) or error != 0.0:
                        raise AssertionError(f"{arm} layer {layer} has max abs diff {error}")
                    max_error = max(max_error, error)
            stats = bank.stats()
            tokens = args.steps * 2
            rows.append(dict(arm=arm, slots=capacity, tok_s=tokens / elapsed,
                             max_abs_diff=max_error, misses_per_token=stats["misses"] / tokens,
                             wire_gb_s=stats["wire_gbps"] / 8, **stats,
                             server_stats_delta=_server_delta(before, client.ping_stats())))
        del bank, switches
        mx.clear_cache()
    return dict(mode="verify-layers", checkpoint=str(args.model), layers=args.layers,
                steps=args.steps, tokens_per_step=2, seed=args.seed, rows=rows)


def _load_model(args, config, *, lazy):
    tokenizer_config = json.loads((args.model / "tokenizer_config.json").read_text())
    if tokenizer_config.get("auto_map") and not args.trust_remote_code:
        raise ValueError("this checkpoint requires --trust-remote-code for its custom tokenizer")
    path = str(args.model)
    if (config["model_type"] in ("qwen4_moe", "qwen4_exp")
            and importlib.util.find_spec("omlx") is not None):
        from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
        from mlx_vlm import load, utils

        configure_qwen4_exp_runtime(path, mode="resident", mtp_enabled=False)
        utils.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
        # Some mlx-vlm versions rewrite safetensors headers after a dtype
        # error. The benchmark always loads checkpoint shards read-only.
        original_loader = getattr(utils, "_load_safetensors", None)
        if original_loader is not None:
            utils._load_safetensors = mx.load
        try:
            model, processor = load(path, lazy=lazy, trust_remote_code=args.trust_remote_code)
        finally:
            if original_loader is not None:
                utils._load_safetensors = original_loader
        return model, getattr(processor, "tokenizer", processor)
    try:
        from mlx_lm import load
    except ImportError as error:
        raise RuntimeError("full mode requires a Qwen4-capable oMLX or mlx_lm runtime") from error
    model, tokenizer = load(
        path, lazy=lazy, tokenizer_config={"trust_remote_code": args.trust_remote_code})
    return model, tokenizer


class _PerTokenSwitch(PagedSwitchGLU):
    def __call__(self, x, ids):
        return _tokenwise(super().__call__, x, ids)


def _language(model):
    return getattr(model, "language_model", model)


def _get_layers(model):
    language = _language(model)
    layers = getattr(getattr(language, "model", None), "layers", None)
    if layers is None:
        layers = language.layers
    if len(layers) != len(_QWEN_LAYERS):
        raise ValueError(f"expected {len(_QWEN_LAYERS)} decoder layers, got {len(layers)}")
    for layer in layers:
        switch = getattr(layer.mlp, "switch_mlp", None)
        if switch is None or not any(cls.__name__ in ("SwitchGLU", "QuantizedSwitchGLU")
                                     for cls in type(switch).__mro__):
            raise ValueError("Qwen4 runtime must expose each MLP as a SwitchGLU")
    return layers


def _patch_model(layers, bank, arm):
    routes = NextLayerRoutes()
    kind = _PerTokenSwitch if arm == "naive" else PagedSwitchGLU
    for layer, block in enumerate(layers):
        original = block.mlp.switch_mlp
        switch = kind(bank, layer, activation=original.activation,
                      predict_next=routes.callback(layer)
                      if arm.startswith("rs-") and layer + 1 in bank.layers else None)
        block.mlp.switch_mlp = switch


def _prompt(tokenizer, count):
    text = (
        "Explain how caching changes the time and memory requirements of a language model. "
        "Give a concrete example and compare the tradeoffs for short and long inputs. "
    )
    seed = tokenizer.encode(text, add_special_tokens=False)
    if not seed:
        raise RuntimeError("tokenizer produced an empty benchmark prompt")
    return (seed * ((count + len(seed) - 1) // len(seed)))[:count]


def _eos_ids(tokenizer):
    values = getattr(tokenizer, "eos_token_ids", None)
    if values is None:
        values = getattr(getattr(tokenizer, "stopping_criteria", None), "eos_token_ids", None)
    if values is None:
        values = getattr(tokenizer, "eos_token_id", None)
    if isinstance(values, (int, np.integer)):
        return {int(values)}
    return set() if values is None else set(values)


def _host():
    rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    swap = None
    if sys.platform == "darwin":
        raw = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        match = re.search(r"used\s*=\s*([\d.]+)([KMGTP])", raw)
        if match:
            swap = int(float(match[1]) * 1024 ** ("KMGTP".index(match[2]) + 1))
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(rss_bytes=int(rss.strip()) * 1024, swap_bytes=swap,
                process_peak_rss_bytes=peak_rss if sys.platform == "darwin" else peak_rss * 1024,
                mlx_peak_bytes=mx.get_peak_memory())


_PAGE_COUNTERS = ("hits", "misses", "nvme_hits", "evictions", "bytes_fetched",
                  "fetch_ns_total", "fetch_calls", "prefetch_enqueued")


def _phase_stats(before, after, tokens):
    if before is None:
        return dict(hit_rate=None, misses_per_token=None, wire_gb_s=None)
    delta = {name: after.get(name, 0) - before.get(name, 0) for name in _PAGE_COUNTERS}
    lookups = delta["hits"] + delta["misses"]
    return dict(hit_rate=delta["hits"] / lookups if lookups else 0.0,
                misses_per_token=delta["misses"] / tokens if tokens else 0.0,
                wire_gb_s=delta["bytes_fetched"] / delta["fetch_ns_total"]
                if delta["fetch_ns_total"] else 0.0, **delta)


def _run_generation(language, tokenizer, prompt, max_tokens, prefill_chunk, client, bank):
    make_cache = getattr(language, "make_cache", None)
    if make_cache is None:
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(language)
    else:
        cache = make_cache()

    def forward(tokens):
        output = language(tokens, cache=cache)
        return output.logits if hasattr(output, "logits") else output

    def snapshot():
        return (client.ping_stats() if client is not None else None,
                bank.stats() if bank is not None else None)

    tokens = mx.array(prompt, dtype=mx.uint32)[None, :]
    eos = _eos_ids(tokenizer)
    server_before, bank_before = snapshot()
    start = time.perf_counter()
    # All arms use the same chunk size and a fresh KV cache on each pass.
    for begin in range(0, len(prompt), prefill_chunk):
        logits = forward(tokens[:, begin:begin + prefill_chunk])
        mx.eval(logits, [entry.state for entry in cache])
    next_token = mx.argmax(logits[:, -1, :], axis=-1).item()
    prefill_elapsed = time.perf_counter() - start
    server_prefill, bank_prefill = snapshot()

    generated = [next_token]
    start = time.perf_counter()
    while len(generated) < max_tokens and generated[-1] not in eos:
        logits = forward(mx.array([[generated[-1]]], dtype=mx.uint32))
        generated.append(mx.argmax(logits[:, -1, :], axis=-1).item())
    decode_elapsed = time.perf_counter() - start
    server_after, bank_after = snapshot()
    decode_steps = len(generated) - 1
    return dict(
        token_ids=generated, decode_steps=decode_steps, prefill_seconds=prefill_elapsed,
        decode_seconds=decode_elapsed, prefill_tok_s=len(prompt) / prefill_elapsed,
        decode_tok_s=decode_steps / decode_elapsed if decode_steps else 0.0,
        prefill=_phase_stats(bank_before, bank_prefill, len(prompt)),
        **_phase_stats(bank_prefill, bank_after, decode_steps),
        server_stats_delta=_server_delta(server_before, server_after) if client is not None else None,
        server_prefill_delta=_server_delta(server_before, server_prefill) if client is not None else None,
        server_decode_delta=_server_delta(server_prefill, server_after) if client is not None else None,
    )


def _full_case(args, config, arm, slots, nvme, monitor_baseline, prefill_chunk):
    client = bank = None
    with ExitStack() as stack:
        model, tokenizer = _load_model(args, config, lazy=arm != "baseline")
        layers = _get_layers(model)
        if arm != "baseline":
            client, bank = _new_bank(stack, args, arm, slots, _QWEN_LAYERS, nvme)
            _check_manifest(bank.manifest, _QWEN_LAYERS, config)
            _patch_model(layers, bank, arm)
        elif monitor_baseline:
            client = stack.enter_context(TbWeightClient(args.tb4_addr, timeout=args.timeout))
        language = _language(model)
        # Keep oMLX on the ordinary routed forward for every arm.
        if hasattr(language, "_supports_batch_invariant_decode"):
            language._supports_batch_invariant_decode = lambda: False
        mx.eval(model.parameters())
        mx.reset_peak_memory()
        host_before = _host()
        prompt = _prompt(tokenizer, args.prompt_tokens)
        cold = _run_generation(language, tokenizer, prompt, args.max_tokens, prefill_chunk, client, bank)
        warm = _run_generation(language, tokenizer, prompt, args.max_tokens, prefill_chunk, client, bank)
        host_after = _host()
        if bank is not None:
            stats = bank.stats()
            expected = sum(args.prompt_tokens + phase["decode_steps"] for phase in (cold, warm))
            expected *= len(_QWEN_LAYERS) * _TOP_K
            if stats["hits"] + stats["misses"] != expected:
                raise RuntimeError("the loaded Qwen4 runtime bypassed one or more paged switches")
        return dict(arm=arm, slots=slots, fraction=slots / _EXPERTS,
                    policy=args.policy if arm.startswith("rs-") else "lru" if bank else None,
                    slot_bytes=bank.allocated_bytes if bank else None,
                    prompt_ids=prompt, cold=cold, warm=warm,
                    host_before=host_before, host_after=host_after)


def _mismatches(actual, expected):
    return sum(a != b for a, b in zip(actual, expected)) + abs(len(actual) - len(expected))


def _full(args, disk):
    config = json.loads((args.model / "config.json").read_text())
    fractions = sorted({int(_EXPERTS * value) for value in args.fractions})
    prefill_chunk = 4
    if "py-lru" in args.arms or "rs-paged" in args.arms:
        prefill_chunk = min(prefill_chunk, min(fractions) // _TOP_K)
        if not prefill_chunk:
            raise ValueError("a paged arm requires at least eight slots")
    cases = {"baseline": [_EXPERTS], "naive": [_TOP_K], "py-lru": fractions,
             "rs-paged": fractions, "rs-3tier": [_EXPERTS // 8]}
    rows = []
    baseline = None
    for arm in ("baseline", *(arm for arm in args.arms if arm != "baseline")):
        for slots in cases[arm]:
            print(f"Running {arm} with {slots} slots per layer", file=sys.stderr, flush=True)
            row = _full_case(args, config, arm, slots, disk, len(args.arms) > 1, prefill_chunk)
            if baseline is None:
                baseline = row
            for phase in ("cold", "warm"):
                expected = baseline["cold"]["token_ids"]
                row[phase]["token_mismatches"] = _mismatches(row[phase]["token_ids"], expected)
            row["token_mismatches"] = sum(row[phase]["token_mismatches"] for phase in ("cold", "warm"))
            if row["prompt_ids"] != baseline["prompt_ids"]:
                raise AssertionError(f"prompt token IDs changed for {arm} with {slots} slots")
            rows.append(row)
            gc.collect()
            mx.clear_cache()
    return dict(mode="full", checkpoint=str(args.model), temperature=0.0, prefill_chunk=prefill_chunk,
                prompt_tokens=args.prompt_tokens, max_tokens=args.max_tokens, rows=rows)


def _markdown(report):
    if report["mode"] == "verify-layers":
        header = ("Arm", "Slots/layer", "Tok/s", "RAM hit %", "Misses/tok",
                  "Wire GB/s", "NVMe hits", "Max abs diff")
        lines = [(r["arm"], str(r["slots"]), f'{r["tok_s"]:.2f}', f'{r["hit_rate"]:.2%}'.rstrip("%"),
                  f'{r["misses_per_token"]:.2f}', f'{r["wire_gb_s"]:.3f}', str(r["nvme_hits"]),
                  f'{r["max_abs_diff"]:.1f}') for r in report["rows"]]
    else:
        header = ("Arm", "Slots/layer", "Prefill tok/s", "Cold decode tok/s", "Warm decode tok/s",
                  "Cold hit %", "Warm hit %", "Cold misses/tok", "Warm misses/tok",
                  "Cold wire GB/s", "Warm wire GB/s", "RSS GiB", "Swap GiB", "Token mismatches")

        def fmt(value, percent=False, digits=2):
            return "—" if value is None else f"{value * (100 if percent else 1):.{digits}f}"

        lines = [(r["arm"], str(r["slots"]), fmt(r["cold"]["prefill_tok_s"]),
                  fmt(r["cold"]["decode_tok_s"]), fmt(r["warm"]["decode_tok_s"]),
                  fmt(r["cold"]["hit_rate"], True), fmt(r["warm"]["hit_rate"], True),
                  fmt(r["cold"]["misses_per_token"]), fmt(r["warm"]["misses_per_token"]),
                  fmt(r["cold"]["wire_gb_s"], digits=3), fmt(r["warm"]["wire_gb_s"], digits=3),
                  fmt(r["host_after"]["rss_bytes"] / 1024**3),
                  fmt(None if r["host_after"]["swap_bytes"] is None
                      else r["host_after"]["swap_bytes"] / 1024**3),
                  str(r["token_mismatches"])) for r in report["rows"]]
    return "\n".join("| " + " | ".join(row) + " |"
                     for row in (header, ("---",) * len(header), *lines)) + "\n"


def _fraction(value):
    fraction = float(value)
    if not 0 < fraction <= 1:
        raise argparse.ArgumentTypeError("fraction must be in (0, 1]")
    return fraction


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "verify-layers"), required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local checkpoint directory")
    parser.add_argument("--tb4-addr", default="127.0.0.1:9555")
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--verify-blake3", action="store_true")
    parser.add_argument("--arms", help="Comma-separated ablation arms")
    parser.add_argument("--policy", choices=("lru", "lfu", "slru"), default="slru")
    parser.add_argument("--nvme-cache", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--fraction", type=_fraction, default=0.125)
    parser.add_argument("--seed", type=int, default=638)
    parser.add_argument("--fractions", default="0.125,0.25,0.5")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow the local checkpoint's custom tokenizer code")
    args = parser.parse_args(argv)
    options = _VERIFY_ARMS if args.mode == "verify-layers" else _FULL_ARMS
    args.arms = tuple(dict.fromkeys(args.arms.split(","))) if args.arms else options
    if not args.arms or set(args.arms) - set(options):
        parser.error(f"--arms must be selected from {', '.join(options)}")
    if args.mode == "full" and "baseline" not in args.arms:
        args.arms = ("baseline", *args.arms)
    try:
        args.fractions = tuple(dict.fromkeys(map(_fraction, args.fractions.split(","))))
    except (ValueError, argparse.ArgumentTypeError) as error:
        parser.error(f"--fractions: {error}")
    if not 1 <= args.layers <= 40 or min(args.steps, args.prompt_tokens, args.max_tokens) < 1:
        parser.error("require 1–40 layers and positive step and token counts")
    if not 1 <= args.streams <= 64 or args.timeout <= 0:
        parser.error("require 1–64 streams and a positive timeout")
    args.model = args.model.resolve()
    return args


def main(argv=None):
    args = _parse_args(argv)
    if mx is None or not mx.metal.is_available():
        raise RuntimeError("the Qwen4 benchmark requires MLX Metal")
    with ExitStack() as stack:
        disk = args.nvme_cache
        if "rs-3tier" in args.arms and disk is None:
            disk = Path(stack.enter_context(tempfile.TemporaryDirectory(
                prefix=".qwen4-nvme-", dir=_ROOT)))
        report = _verify(args, disk) if args.mode == "verify-layers" else _full(args, disk)
    table = _markdown(report)
    print(table, end="")
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.out_md:
        args.out_md.write_text(table)
    if report["mode"] == "full" and any(row["token_mismatches"] for row in report["rows"]):
        raise AssertionError("an ablation arm diverged from the full-resident greedy token IDs")


if __name__ == "__main__":
    main()
