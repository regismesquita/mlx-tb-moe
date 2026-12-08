#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure standalone DeepSeek-V4.1-Flash performance and parity.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from mlx_tb_moe.models.deepseek_v41.engram import _BYTE_TO_CHAR
from mlx_tb_moe.models.deepseek_v41.generate import (
    GenerationStats, _add_model_arguments, _model_options, _prefill, _prompt_ids, generate_tokens,
)
from mlx_tb_moe.models.deepseek_v41.loader import load_deepseek_v41


@dataclass
class Trace:
    tokens: list[int]
    logprobs: list[float | None] | None = None
    logits: np.ndarray | None = None


def _trace(model, prompt, steps, full_logits=False):
    if model.dspark is not None and not full_logits:
        tokens = list(generate_tokens(model, prompt, max_tokens=steps, temperature=0.0, stop_at_eos=False))
        return Trace(tokens, None, None)
    cache = model.make_cache()
    logits = _prefill(model, prompt, cache)
    tokens, logprobs, arrays = [], [], []
    for step in range(steps):
        row = logits[0]
        token = int(mx.argmax(row).item())
        tokens.append(token)
        logprobs.append(float((row[token] - mx.logsumexp(row)).item()))
        if full_logits:
            arrays.append(np.array(row))
        if step + 1 < steps:
            logits = model([[token]], cache)[:, -1]
    return Trace(tokens, logprobs, np.stack(arrays) if full_logits else None)


def _file_reference(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            raw = {key: data[key].tolist() if key != "logits" else data[key] for key in data.files}
    else:
        raw = json.loads(path.read_text())
    values = raw.get("logits")
    logits = None if values is None else np.asarray(values, dtype=np.float32)
    if logits is not None and (logits.ndim != 2 or not logits.size):
        raise ValueError("reference logits must have shape [steps,vocabulary]")
    tokens = raw.get("tokens", raw.get("token_ids"))
    if tokens is None:
        if logits is None:
            raise ValueError("reference file requires token IDs or logits")
        tokens = np.argmax(logits, axis=-1).tolist()
    logprobs = raw.get("logprobs")
    if logits is not None and len(logits) != len(tokens):
        raise ValueError("reference logits and tokens have different step counts")
    if logprobs is None and logits is not None:
        rows = mx.array(logits)
        logprobs = (rows[mx.arange(len(tokens)), mx.array(tokens)] - mx.logsumexp(rows, axis=-1)).tolist()
    if logprobs is not None and len(logprobs) != len(tokens):
        raise ValueError("reference logprobs and tokens have different step counts")
    return Trace([int(token) for token in tokens], logprobs, logits)


def _http_json(url, *, payload=None, key=None, timeout):
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    with urlopen(Request(url, data=data, headers=headers), timeout=timeout) as response:
        result = json.load(response)
    if "error" in result:
        detail = result["error"]
        raise ValueError(f"{url} returned an error: {detail}")
    return result


def _completion_token(tokenizer, literal, raw_bytes=None):
    if isinstance(literal, int):
        return literal
    if tokenizer is None:
        raise ValueError("a local tokenizer is required to resolve the reference's token strings")
    backend = tokenizer.backend_tokenizer
    if hasattr(backend, "token_to_id"):
        lookup = backend.token_to_id
    else:
        def lookup(piece):
            added = backend.added.get(piece)
            return added["id"] if added is not None else backend.vocab.get(piece)
    if literal.startswith("<") and (idx := lookup(literal)) is not None:
        return idx
    if raw_bytes is None:
        raw_bytes = literal.encode()
    symbol = "".join(_BYTE_TO_CHAR[byte] for byte in raw_bytes)
    i = lookup(symbol)
    if i is None:
        i = lookup(literal)
    if i is None:
        raise ValueError(f"reference token {literal!r} has no unambiguous checkpoint ID")
    return i


def _openai_reference(args, tokenizer, prompt):
    url = args.ref_url.rstrip("/")
    chat = args.ref_chat or url.endswith("/chat/completions")
    if url.endswith("/completions"):
        base = url.removesuffix("/chat/completions").removesuffix("/completions")
    else:
        base = url if url.endswith("/v1") else url + "/v1"
    url = base + ("/chat/completions" if chat else "/completions")
    options = dict(key=args.ref_api_key, timeout=args.timeout)
    model = args.ref_model or _http_json(base + "/models", **options)["data"][0]["id"]
    payload = dict(model=model, temperature=0, max_tokens=args.max_tokens, logprobs=True, top_logprobs=5)
    if chat:
        if args.prompt is None:
            raise ValueError("chat parity requires a text prompt")
        payload["messages"] = [{"role": "user", "content": args.prompt}]
        # The chat service applies its own template. Use its rendered IDs for the
        # standalone trace so both runs see the same BOS and chat control tokens.
        if args.ref_chat_token_ids:
            prompt = _parse_token_ids(args.ref_chat_token_ids)
        else:
            try:
                rendered = _http_json(base + "/tokenize", payload=dict(
                    model=model, messages=payload["messages"], add_generation_prompt=True), **options)
            except HTTPError as error:
                if error.code not in (400, 404, 405, 422, 501):
                    raise
                error.close()
                raise ValueError("the reference has no chat tokenizer endpoint; supply --ref-chat-token-ids") from error
            prompt = rendered["tokens"]
    else:
        payload["prompt"] = args.prompt if args.prompt is not None else prompt
    try:
        response = _http_json(url, payload=payload, **options)
    except HTTPError as error:
        if chat or error.code not in (400, 422):
            raise
        # The legacy completions schema uses an integer logprobs field.
        error.close()
        payload.pop("top_logprobs")
        payload["logprobs"] = 5
        try:
            response = _http_json(url, payload=payload, **options)
        except HTTPError as legacy_error:
            if legacy_error.code not in (400, 422) or isinstance(payload["prompt"], str) or tokenizer is None:
                raise
            legacy_error.close()
            text = tokenizer.decode(prompt, skip_special_tokens=False)
            if tokenizer.encode(text) != prompt:
                raise ValueError("reference rejects token IDs and prompt cannot round-trip as text") from legacy_error
            payload["prompt"] = text
            response = _http_json(url, payload=payload, **options)
    choice = response["choices"][0]
    probabilities = choice.get("logprobs") or {}
    ids = choice.get("token_ids")
    logprobs = None
    if chat and probabilities.get("content") is not None:
        content = probabilities["content"]
        if ids is None:
            ids = [_completion_token(tokenizer, t["token"], t.get("bytes")) for t in content]
        logprobs = [t.get("logprob") for t in content]
    elif not chat:
        if ids is None:
            ids = probabilities.get("token_ids")
        if ids is None and probabilities.get("tokens") is not None:
            ids = [_completion_token(tokenizer, token) for token in probabilities["tokens"]]
        logprobs = probabilities.get("token_logprobs")
    if ids is None:
        raise ValueError("reference response did not return token IDs or per-token logprobs")
    return Trace([int(i) for i in ids], logprobs), prompt


def _parity(actual, ref):
    pairs = list(zip(actual.tokens, ref.tokens))
    matched = sum(a == b for a, b in pairs)
    total = max(len(actual.tokens), len(ref.tokens))
    first = next((i + 1 for i, (a, b) in enumerate(pairs) if a != b), None)
    if first is None and len(pairs) != total:
        first = len(pairs) + 1
    result = dict(matched=matched, total=total, token_match_rate=matched / total if total else None,
                  first_divergence_step=first, max_abs_logprob_diff=None, max_abs_logit_diff=None,
                  logit_cosine_similarity=None)
    if actual.logprobs is not None and ref.logprobs is not None:
        comparable = [abs(a - b) for i, (a, b) in enumerate(zip(actual.logprobs, ref.logprobs))
                      if i < len(pairs) and pairs[i][0] == pairs[i][1] and a is not None and b is not None]
        if comparable:
            result["max_abs_logprob_diff"] = max(comparable)
            result["logprob_steps_compared"] = len(comparable)
    if actual.logits is not None and ref.logits is not None and pairs:
        left, right = actual.logits[:len(pairs)].astype(np.float64), ref.logits[:len(pairs)].astype(np.float64)
        if left.shape != right.shape:
            raise ValueError("reference and standalone vocabularies differ")
        result["max_abs_logit_diff"] = float(np.max(np.abs(left - right)))
        norm = np.linalg.norm(left) * np.linalg.norm(right)
        result["logit_cosine_similarity"] = float(np.clip(np.sum(left * right) / norm, -1, 1)) if norm else None
    return result


def _swap_used():
    if sys.platform != "darwin":
        return None
    result = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True)
    match = re.search(r"used\s*=\s*([\d.]+)([KMG])", result.stdout)
    return float(match[1]) * {"K": 1 / 1024, "M": 1, "G": 1024}[match[2]] if match else None


def _rate(count, seconds):
    return count / seconds if seconds else None


def _run_generation(model, args, prompt):
    stats = GenerationStats()
    tokens = list(generate_tokens(model, prompt, max_tokens=args.max_tokens,
                                  temperature=args.temperature, stats=stats))
    return dict(tokens_generated=len(tokens), ttft_seconds=stats.ttft_seconds,
                prefill_tok_per_s=_rate(stats.prefill_tokens, stats.prefill_seconds),
                decode_tok_per_s=_rate(stats.decode_tokens, stats.decode_seconds),
                tpot_ms=_rate(stats.decode_seconds * 1000, stats.decode_tokens),
                mtp_acceptance_percent=_rate(100 * stats.drafts_accepted, stats.drafts_proposed),
                mtp_tokens_per_step=_rate(stats.decode_tokens, stats.decode_steps)
                if model.dspark is not None else None,
                draft_tokens_accepted=stats.drafts_accepted, draft_tokens_proposed=stats.drafts_proposed)


def _bench(model, args, prompt, load_seconds, initial_swap):
    cold = _run_generation(model, args, prompt)
    warm = _run_generation(model, args, prompt)
    expert = model.expert_bank.stats() if model.expert_bank is not None else {}
    remote = model.client.stats() if model.client is not None else {}
    rss = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                         check=True, capture_output=True, text=True)
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(mode="bench", load_seconds=load_seconds, prompt_tokens=len(prompt), cold=cold, warm=warm,
                expert_policy=model.expert_bank.policy if model.expert_bank is not None else None,
                expert_hit_rate_percent=100 * expert["hit_rate"] if expert else None,
                remote_engram_p50_ms=remote.get("engram_rtt_ms") if remote.get("engram_bytes_fetched") else None,
                remote_engram_p99_ms=remote.get("p99_engram_rtt_ms") if remote.get("engram_bytes_fetched") else None,
                remote_bytes_fetched=remote.get("bytes_fetched"), expert_stats=expert,
                mlx_active_mib=mx.get_active_memory() / 1024**2, rss_mib=float(rss.stdout) / 1024,
                peak_rss_mib=peak_rss / (1024**2 if sys.platform == "darwin" else 1024),
                swap_mib_before=initial_swap, swap_mib_after=_swap_used())


def _markdown(result):
    def cell(value):
        if value is None:
            return "—"
        return f"{value:.8g}" if isinstance(value, float) else str(value)
    mode = result["mode"]
    lines = [f"# DeepSeek-V4.1-Flash standalone {mode}", "", "| Metric | Value |", "| --- | ---: |"]
    for key, value in result.items():
        if isinstance(value, (list, dict)) or key == "mode":
            continue
        lines.append(f"| {key.replace('_', ' ')} | {cell(value)} |")
    if mode == "parity":
        lines.append(f"| top-1 token match | {result['matched']}/{result['total']} |")
    else:
        lines.extend(("", "| Metric | Cold | Warm |", "| --- | ---: | ---: |"))
        for key in result["cold"]:
            lines.append(f"| {key.replace('_', ' ')} | {cell(result['cold'][key])} | {cell(result['warm'][key])} |")
    return "\n".join(lines) + "\n"


def _parse_token_ids(raw):
    raw = raw.strip()
    values = json.loads(raw) if raw.startswith("[") else [int(i) for i in raw.split(",")]
    if not isinstance(values, list) or not values or any(type(i) is not int or i < 0 for i in values):
        raise ValueError("expected a nonempty list of nonnegative token IDs")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    _add_model_arguments(parser)
    parser.add_argument("--mode", choices=("parity", "bench"), required=True)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--token-ids", help="JSON array or comma-separated checkpoint token IDs")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--ref-url")
    refs.add_argument("--ref-file", type=Path)
    refs.add_argument("--ref-resident", action="store_true")
    parser.add_argument("--ref-model")
    parser.add_argument("--ref-chat", action="store_true")
    parser.add_argument("--ref-chat-token-ids", help="rendered IDs when the chat API lacks /tokenize")
    parser.add_argument("--ref-api-key")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.mode == "parity" and not (args.ref_url or args.ref_file or args.ref_resident):
        parser.error("parity requires --ref-url, --ref-file, or --ref-resident")
    if args.mode == "parity" and args.temperature != 0:
        parser.error("parity uses greedy decoding")
    if args.token_ids is not None:
        try:
            prompt = _parse_token_ids(args.token_ids)
        except (ValueError, TypeError):
            parser.error("--token-ids must contain a list of integers")
    else:
        prompt = args.prompt
    options = _model_options(args)
    initial_swap = _swap_used() if args.mode == "bench" else None
    start = time.perf_counter()
    with load_deepseek_v41(**options) as model:
        load_seconds = time.perf_counter() - start
        prompt = _prompt_ids(model, prompt)
        if args.mode == "bench":
            result = _bench(model, args, prompt, load_seconds, initial_swap)
        else:
            if args.ref_file:
                ref = _file_reference(args.ref_file)
            elif args.ref_url:
                try:
                    ref, prompt = _openai_reference(args, model.tokenizer, prompt)
                except HTTPError as error:
                    with error:
                        parser.error(f"reference HTTP {error.code}: {error.read().decode(errors='replace')}")
                except (OSError, ValueError) as error:
                    parser.error(str(error))
            else:
                ref = None
            actual = _trace(model, prompt, args.max_tokens, full_logits=ref is None or ref.logits is not None)
    if args.mode == "parity":
        if ref is None:
            options.update(expert_source="resident", enable_mtp=False)
            del model
            with load_deepseek_v41(**options) as model:
                ref = _trace(model, prompt, args.max_tokens, full_logits=True)
        result = dict(mode="parity", tokens=actual.tokens, logprobs=actual.logprobs,
                      prompt_token_ids=prompt, reference_tokens=ref.tokens, **_parity(actual, ref))

    summary = json.dumps(result, indent=2, allow_nan=False)
    markdown = _markdown(result)
    if args.json_out:
        args.json_out.write_text(summary + "\n")
    if args.md_out:
        args.md_out.write_text(markdown)
    print(markdown, end="")
    print(summary)
    return result


if __name__ == "__main__":
    main()
