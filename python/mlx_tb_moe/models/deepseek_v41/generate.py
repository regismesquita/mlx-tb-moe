# SPDX-License-Identifier: Apache-2.0
"""Generate text with the standalone DeepSeek-V4.1-Flash model.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import argparse
from dataclasses import dataclass
import time

import mlx.core as mx

from .dspark import sample
from .loader import load_deepseek_v41


@dataclass
class GenerationStats:
    prefill_seconds: float = 0.0
    prefill_tokens: int = 0
    ttft_seconds: float = 0.0
    decode_seconds: float = 0.0
    decode_tokens: int = 0
    decode_steps: int = 0
    drafts_accepted: int = 0
    drafts_proposed: int = 0


def _prompt_ids(model, prompt):
    if isinstance(prompt, str):
        if model.tokenizer is None:
            raise ValueError("text prompts require a tokenizer.json")
        prompt = model.tokenizer.encode(prompt)
    ids = list(prompt)
    return ids or [model.config.bos_token_id]


def _prefill(model, ids, cache, rings=None, chunk_size=32):
    for start in range(0, len(ids), chunk_size):
        batch = mx.array([ids[start:start + chunk_size]], dtype=mx.int32)
        if rings is None:
            logits = model(batch, cache, last_logits_only=True)
        else:
            logits, hidden = model(batch, cache, return_dspark_hidden=True, last_logits_only=True)
            model.dspark.append_context(hidden, start, rings)
        mx.eval(logits)
    return logits[:, -1]


def generate_tokens(model, prompt, *, max_tokens=128, temperature=0.0, prefill_chunk_size=32,
                    stats=None, stop_at_eos=True):
    """Yield token IDs from greedy or temperature-based sampling."""
    if not 0 <= temperature < float("inf") or max_tokens < 0 or prefill_chunk_size < 1:
        raise ValueError("invalid generation length, temperature or prefill chunk size")
    if max_tokens == 0:
        return
    ids = _prompt_ids(model, prompt)
    c = model.config
    capacity = c.max_position_embeddings - len(ids) + 1
    max_tokens = min(max_tokens, capacity)
    if max_tokens <= 0:
        raise ValueError("prompt exceeds the model context")
    eos = c.eos_token_id if isinstance(c.eos_token_id, list) else [c.eos_token_id]
    stats = stats if stats is not None else GenerationStats()
    cache = model.make_cache()
    rings = model.dspark.make_caches() if model.dspark is not None else None
    start = time.perf_counter()
    logits = _prefill(model, ids, cache, rings, prefill_chunk_size)
    stats.prefill_seconds = time.perf_counter() - start
    stats.prefill_tokens = len(ids)
    last = int(sample(logits, temperature).item())
    stats.ttft_seconds = time.perf_counter() - start
    yield last
    count = 1
    while count < max_tokens and (last not in eos or not stop_at_eos):
        tick = time.perf_counter()
        seed = mx.array([[last]], dtype=mx.int32)
        if rings is None:
            block = [int(sample(model(seed, cache)[:, -1], temperature).item())]
        else:
            step = model.dspark.speculative_verify_step(model, seed, cache, rings, temperature,
                                                        max_draft=max_tokens - count - 1)
            block = step.tokens
            stats.drafts_accepted += step.accepted
            stats.drafts_proposed += step.proposed
        stats.decode_seconds += time.perf_counter() - tick
        stats.decode_steps += 1
        for last in block:
            count += 1
            stats.decode_tokens += 1
            yield last
            if last in eos and stop_at_eos:
                return


def generate_stream(model, prompt, **kwargs):
    if model.tokenizer is None:
        raise ValueError("text generation requires a tokenizer.json")
    yield from model.tokenizer.decode_stream(generate_tokens(model, prompt, **kwargs))


def generate_text(model, prompt, **kwargs):
    return "".join(generate_stream(model, prompt, **kwargs))


def _add_model_arguments(parser):
    parser.add_argument("--model-path")
    parser.add_argument("--tb4-endpoint", "--tb4-addr", dest="tb4_endpoint")
    parser.add_argument("--expert-source", choices=("tb4", "local", "resident"), default="tb4")
    parser.add_argument("--engram-source", choices=("tb4", "local", "resident"), default="tb4")
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--cache-gb", type=float)
    parser.add_argument("--eviction", "--policy", dest="eviction", choices=("slru", "lru", "lfu"), default="slru")
    parser.add_argument("--nvme-cache", dest="nvme_cache_dir")
    parser.add_argument("--enable-mtp", action="store_true")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--verify-blake3", action="store_true")


def _model_options(args):
    return {key: getattr(args, key) for key in
            ("model_path", "tb4_endpoint", "expert_source", "engram_source", "slots", "cache_gb",
             "eviction", "nvme_cache_dir", "enable_mtp", "tokenizer_path", "streams", "verify_blake3")}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone DeepSeek-V4.1-Flash text generation")
    _add_model_arguments(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args(argv)
    with load_deepseek_v41(**_model_options(args)) as model:
        for text in generate_stream(model, args.prompt, max_tokens=args.max_tokens,
                                    temperature=args.temperature):
            print(text, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
