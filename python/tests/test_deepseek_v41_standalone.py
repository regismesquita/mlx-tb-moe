# SPDX-License-Identifier: Apache-2.0
"""Test standalone DeepSeek-V4.1-Flash primitives and integrations.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "python"))
try:
    from test_protocol_roundtrip import live_server, safe_shards, workspace_tmp
except ModuleNotFoundError:
    from python.tests.test_protocol_roundtrip import live_server, safe_shards, workspace_tmp

from mlx_tb_moe import NgramHash
from mlx_tb_moe.models.deepseek_v41 import (
    DSparkContextCache, DeepSeekV41Config, build_compressed_token_map, generate_text, load_deepseek_v41,
)
from mlx_tb_moe.models.deepseek_v41.attention import Indexer
from mlx_tb_moe.models.deepseek_v41.engram import _BYTE_TO_CHAR, _normalize
from mlx_tb_moe.models.deepseek_v41.generate import generate_tokens, main
from mlx_tb_moe.models.deepseek_v41.hyper_connection import sinkhorn
from mlx_tb_moe.models.deepseek_v41.loader import StandaloneTokenizer, _LocalCheckpoint, _Weights
from mlx_tb_moe.models.deepseek_v41.quant import (
    RMSNorm, pack_activation, quantize_activation, round_fp8, unpack_activation,
)
from mlx_tb_moe.models.deepseek_v41.rope import rope


_REAL = Path(os.environ["DSV41_MODEL_DIR"]) if os.environ.get("DSV41_MODEL_DIR") else Path("/nonexistent-dsv41-model")


def _same(test, a, b):
    test.assertEqual(a.shape, b.shape)
    test.assertEqual(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item(), 0.0)


class PrimitiveTests(unittest.TestCase):
    def test_rmsnorm(self):
        x = mx.array([[1e-10, 2e-10, -3e-10], [0, 0, 0]], dtype=mx.bfloat16)
        w = mx.array([.5, 2, 1.5], dtype=mx.bfloat16)
        xf = np.asarray(x.astype(mx.float32))
        expected = xf / np.sqrt(np.mean(xf**2, axis=-1, keepdims=True) + 1e-20) * np.asarray(w.astype(mx.float32))
        _same(self, RMSNorm(weight=w)(x), mx.array(expected).astype(mx.bfloat16))

    def test_fp8_round_and_activation_modes(self):
        ties = mx.array([0, 2**-10, 3*2**-10, -1.0625, 1.1875, 448, 480])
        codes = mx.array([0, 0, 2, 184, 58, 126, 126], dtype=mx.uint8)
        np.testing.assert_array_equal(np.asarray(mx.to_fp8(ties)), np.asarray(codes))
        _same(self, round_fp8(ties), mx.from_fp8(codes, mx.float32))
        valid = mx.array([i for i in range(256) if i not in (127, 255)], dtype=mx.uint8)
        np.testing.assert_array_equal(np.asarray(mx.to_fp8(mx.from_fp8(valid, mx.float32))), np.asarray(valid))

        rng = np.random.default_rng(42)
        for bits, group, fp8_scale, width, row_bytes, zero_scale in (
                (8, 32, False, 512, 528, 105),
                (4, 16, True, 512, 288, 1),
                (4, 32, False, 128, 68, 1)):
            with self.subTest(bits=bits, group=group):
                x = mx.array(np.stack([rng.standard_normal(width), np.zeros(width)])).astype(mx.bfloat16)
                options = (bits, group, fp8_scale)
                packed = pack_activation(x, *options)
                self.assertEqual(packed.shape, (2, row_bytes))
                self.assertEqual(packed.dtype, mx.uint8)
                np.testing.assert_array_equal(np.asarray(packed[1, width * bits // 8:]), zero_scale)
                _same(self, quantize_activation(x, *options), unpack_activation(packed, *options))

    def test_e2m1_exact_nibble_thresholds(self):
        ties = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6], np.float32)
        values = np.concatenate((ties, -ties))
        expected = np.array([0, 2, 2, 4, 4, 6, 6, 7], np.uint8)
        expected = np.concatenate((expected, expected | 8))
        for group, e4m3 in ((16, True), (32, False)):
            # An amax of 6 makes each group scale precisely 1.
            x = mx.array(np.tile(values, group // 16))
            packed = pack_activation(x, 4, group, e4m3)
            want = np.tile(expected[::2] | (expected[1::2] << 4), group // 16)
            np.testing.assert_array_equal(np.asarray(packed[:-1]), want)
            self.assertEqual(packed[-1].item(), 56 if e4m3 else 127)

        around = np.stack((np.nextafter(ties, np.float32(0)),
                           np.nextafter(ties, np.float32(np.inf))), axis=-1).flatten()
        around[-2:] = 6
        want = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7])
        packed = pack_activation(mx.array(around), 4, 16, True)
        np.testing.assert_array_equal(np.asarray(packed[:-1]), want[::2] | (want[1::2] << 4))

    def test_e4m3_scale_division_at_every_midpoint(self):
        codes = mx.arange(127).astype(mx.uint8)
        grid = np.asarray(mx.from_fp8(codes, mx.float32))
        midpoints = (grid[1:] + grid[:-1]) * np.float32(.5)
        values = midpoints * np.float32(6)
        probes = np.stack((np.nextafter(values, np.float32(0)),
                           values, np.nextafter(values, np.float32(np.inf))), axis=-1).flatten()
        scale = np.maximum(probes, np.float32(6 * 2**-9)) / np.float32(6)
        expected = np.searchsorted(midpoints, scale)
        ties = scale == midpoints[np.minimum(expected, len(midpoints) - 1)]
        expected += ties & (expected % 2 == 1)
        groups = np.zeros((len(probes), 16), dtype=np.float32)
        groups[:, 0] = probes
        actual = pack_activation(mx.array(groups), 4, 16, True)
        np.testing.assert_array_equal(np.asarray(actual[:, -1]), expected)

    def test_rope_last_interleaved_channels(self):
        c = DeepSeekV41Config()
        x = mx.array(np.random.default_rng(44).standard_normal((2, 3, 4, 90), dtype=np.float32))
        positions = [0, 17054, 1000001]
        local, compressed = (rope(x, positions, c, compressed=flag) for flag in (False, True))
        self.assertGreater(mx.max(mx.abs(local - compressed)).item(), .1)
        for flag, rotated in ((False, local), (True, compressed)):
            _same(self, rotated[..., :-64], x[..., :-64])
            back = rope(rotated, positions, c, compressed=flag, inverse=True)
            self.assertLess(mx.max(mx.abs(back - x)).item(), 1e-4)
        one = mx.zeros((1, 1, 90))
        one[..., -64] = 1
        np.testing.assert_allclose(np.asarray(rope(one, [1], c))[0, 0, -64:-62],
                                   [np.cos(1), np.sin(1)], atol=1e-7)

    def test_sinkhorn_order(self):
        comb = mx.softmax(mx.array(np.random.default_rng(5).normal(size=(2, 3, 4, 4))
                                   .astype(np.float32)), axis=-1) + 1e-6
        expected = comb
        for axis in [-2] + [-1, -2] * 19:
            expected = expected / (mx.sum(expected, axis=axis, keepdims=True) + 1e-6)
        actual = sinkhorn(comb)
        _same(self, actual, expected)
        for axis in (-1, -2):
            np.testing.assert_allclose(np.asarray(actual.sum(axis)), 1.0, atol=1e-5, rtol=0)

    def test_indexer_last_visible_candidate_and_pair_causality(self):
        cfg = DeepSeekV41Config(candidate_source_layer_id=4, candidate_block_size=2,
                                candidate_topk_blocks=1, index_topk=4, index_n_heads=1,
                                index_head_dim=32, qk_rope_head_dim=0)
        x = mx.ones((1, 5, 32), dtype=mx.bfloat16)
        keys = pack_activation(mx.array([[[5.0]*32, [4.0]*32, [3.0]*32, [2.0]*32, [1.0]*32]],
                                        dtype=mx.bfloat16), 4, 32)
        layer = Indexer(cfg, 4, lambda q: q, lambda x: x[..., :1])
        ids, blocks = layer(x, x, np.arange(5), keys, 1)
        np.testing.assert_array_equal(np.asarray(blocks).ravel(), [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(np.asarray(ids[0, 0]), [0, -1, -1, -1])
        layer = Indexer(cfg, 5, lambda q: q, lambda x: x[..., :1])
        candidate_ids, _ = layer(x, x, np.arange(5), keys, 1, blocks)
        np.testing.assert_array_equal(np.asarray(candidate_ids[0]), [[0, -1], [0, 1], [2, -1], [2, 3], [4, -1]])
        layer = Indexer(cfg, 2, lambda q: q, lambda x: x[..., :1])
        pair_ids, _ = layer(x, x, np.arange(5), keys[:, :2], 2)
        np.testing.assert_array_equal(np.asarray(pair_ids[0]), [[-1, -1], [0, -1], [0, -1], [0, 1], [0, 1]])

    def test_dspark_physical_ring_wrap(self):
        ring = DSparkContextCache(4)
        ring.append(mx.arange(3)[None, :, None])
        ring.append(mx.arange(3, 6)[None, :, None], 3)
        self.assertEqual(ring.offset, 6)
        self.assertEqual(ring.keys.flatten().tolist(), [4, 5, 2, 3])
        ring.append(mx.arange(6, 13)[None, :, None])
        self.assertEqual(ring.keys.flatten().tolist(), [12, 9, 10, 11])

    @unittest.skipUnless(_REAL.exists(), "real checkpoint is unavailable")
    def test_real_checkpoint_config_and_fallback_map(self):
        cfg = DeepSeekV41Config.from_file(_REAL)
        self.assertEqual((cfg.n_layers, cfg.dim, cfg.norm_eps), (40, 5120, 1e-20))
        self.assertEqual(cfg.engram_num_embeddings, [384006168, 384016682])
        self.assertEqual(len(cfg.quantized_modules), 441)
        token_map = build_compressed_token_map(_REAL / "tokenizer.json", 99092)
        tokenizer = StandaloneTokenizer(_REAL, use_tokenizers=False)
        self.assertEqual(token_map, build_compressed_token_map(tokenizer, 99092))
        self.assertEqual(len(token_map), 129280)
        self.assertEqual(max(token_map) + 1, 99092)
        NgramHash(cfg, token_map)
        backend = tokenizer.backend_tokenizer
        for token_id in (0, 1, 2, 128799, 129264):
            literal = backend.id_to_token(token_id)
            self.assertEqual(tokenizer.encode(literal), [token_id])
            self.assertEqual(backend.decode([token_id]), literal)
            self.assertEqual(tokenizer.decode([token_id]), "" if token_id in (0, 1, 2) else literal)
        self.assertEqual(_normalize(" \r\n\t "), " ")
        self.assertEqual(_normalize("ＡçŚ"), "acs")
        bad = [i for i in range(cfg.vocab_size) if "\ufffd" in backend.decode([i])]
        self.assertGreater(len(bad), 20)
        self.assertEqual(len({token_map[i] for i in bad}), len({backend.id_to_token(i) for i in bad}))
        for raw in ("Hello, world! 12345", "你好，world! Açúcar😄", " x\n \n最後"):
            self.assertEqual(tokenizer.decode(tokenizer.encode(raw)), raw)

    @unittest.skipUnless(_REAL.exists(), "real checkpoint is unavailable")
    def test_real_mxfp8_projection_uses_decode_rounding_in_prefill(self):
        cfg = DeepSeekV41Config.from_file(_REAL)
        source = _LocalCheckpoint(_REAL)
        try:
            linear = _Weights(cfg, source, None, {}).linear("layers.0.attn.wq_a")
        finally:
            source.close()
        inputs = np.random.default_rng(42).standard_normal((1, 23, cfg.dim), dtype=np.float32)
        x = quantize_activation(mx.array(inputs).astype(mx.bfloat16))
        streamed = mx.concatenate([linear(x[:, i:i+1]) for i in range(x.shape[1])], axis=1)
        _same(self, linear(x), streamed)


def write_mini_checkpoint(root):
    rng = np.random.default_rng(1024)
    byte_vocab = {symbol: i + 3 for i, symbol in enumerate(_BYTE_TO_CHAR.values())}
    special = [dict(id=i, content=token, special=True, normalized=False, single_word=False,
                    lstrip=False, rstrip=False) for i, token in enumerate(("<BOS>", "<EOS>", "<PAD>"))]
    tokenizer = dict(version="1.0", model=dict(type="BPE", vocab=byte_vocab, merges=[], unk_token=None),
                     pre_tokenizer=dict(type="ByteLevel", add_prefix_space=False, use_regex=False, trim_offsets=True),
                     decoder=dict(type="ByteLevel", add_prefix_space=False, use_regex=False, trim_offsets=True),
                     added_tokens=special)
    (root / "tokenizer.json").write_text(json.dumps(tokenizer))
    config = dict(n_layers=6, dim=128, moe_inter_dim=64, vocab_size=259, n_heads=4, head_dim=64,
                  qk_rope_head_dim=32, q_lora_rank=64, o_lora_rank=32, o_groups=2, index_n_heads=2,
                  index_head_dim=64, index_topk=4, candidate_source_layer_id=4, candidate_block_size=2,
                  candidate_topk_blocks=4, compress_ratios=[0, 0, 2, 2, 1, 1, 0, 0, 0],
                  kv_source_layer_ids=[2, 4], index_source_layer_ids=[2, 4, 5], engram_layer_ids=[1, 4],
                  engram_head_dim=32, engram_n_heads=2, engram_vocab_size=29,
                  engram_num_embeddings=[sum([29, 31, 37, 41, 43, 47]), sum([53, 59, 61, 67, 71, 73])],
                  n_routed_experts=8, top_k=2, dspark_n_routed_experts=6, dspark_num_experts_per_tok=2,
                  dspark_target_layer_ids=[3, 4, 5], dspark_block_size=5, dspark_noise_token_id=2,
                  dspark_markov_rank=32, window_size=4, image_token_id=258,
                  engram_compressed_vocab_size=max(build_compressed_token_map(root))+1)
    c = DeepSeekV41Config.from_dict(config)
    dense, experts, tables, quant = {}, {}, [{}, {}], {}

    def add(name, value, target=dense):
        dtype = {mx.float32: "F32", mx.bfloat16: "BF16", mx.uint32: "U32", mx.uint8: "U8"}[value.dtype]
        raw = value.view(mx.uint16) if dtype == "BF16" else value
        target["language_model." + name] = (dtype, np.asarray(raw))

    def mat(name, dims, mode=None, *, target=dense, scale=.05):
        weight = mx.array(rng.standard_normal(dims, dtype=np.float32) * scale).astype(mx.bfloat16)
        if mode:
            bits = 8 if mode == "mxfp8" else 4
            quant["language_model." + name] = dict(mode=mode, bits=bits)
            for part, value in zip(("weight", "scales", "biases"),
                                   mx.quantize(weight, group_size=32, bits=bits, mode=mode)):
                add(f"{name}.{part}", value, target)
        else:
            add(name + ".weight", weight, target)

    def norm(name, dim):
        add(name + ".weight", mx.ones((dim,), dtype=mx.bfloat16))

    def block(prefix, count, routed_target, layer=None):
        for kind in ("attn", "ffn"):
            norm(f"{prefix}.{kind}_norm", c.dim)
            add(f"{prefix}.hc_{kind}_fn", mx.array(rng.normal(0, .001, (24, 4*c.dim)).astype(np.float32)))
            add(f"{prefix}.hc_{kind}_scale", mx.array([.5, .5, .5]))
            add(f"{prefix}.hc_{kind}_base", mx.array(rng.normal(0, .09, 24).astype(np.float32)))
        a, f = prefix + ".attn", prefix + ".ffn"
        for name, dims in [("wq_a", (64, 128)), ("wq_b", (256, 64)),
                           ("wkv", (64, 128)), ("wo_b", (128, 64))]:
            mat(a + "." + name, dims, "mxfp8")
        norm(a + ".q_norm", 64)
        norm(a + ".kv_norm", 64)
        mat(a + ".wo_a", (64, 128))
        add(a + ".attn_sink", mx.array([0.3, -0.5, .2, 0.1]))
        mat(f + ".gate", (count, c.dim), scale=.21)
        add(f + ".gate.bias", mx.zeros((count,)))
        add(f + ".gate.bias_vl", mx.arange(count, dtype=mx.float32) * .01)
        for p, shape in (("w1", (64, 128)), ("w3", (64, 128)), ("w2", (128, 64))):
            mat(f + ".shared_experts." + p, shape, "mxfp8")
            mat(f + ".experts." + p, (count, *shape), "mxfp4", target=routed_target)
        if c.is_kv_source(layer):
            mat(a + ".compressor.wkv", (64, 128))
            norm(a + ".compressor.norm", 64)
            if c.compress_ratio(layer) == 2:
                mat(a + ".compressor.wgate", (64, 128))
            mat(a + ".indexer.wk", (64, 64))
            norm(a + ".indexer.k_norm", 64)
        if c.is_index_source(layer):
            mat(a + ".indexer.wq_b", (128, 64), "mxfp8")
            mat(a + ".indexer.weights_proj", (2, 128))
        if c.is_engram_layer(layer):
            idx = c.engram_layer_ids.index(layer)
            e = prefix + ".engram"
            mat(e + ".embed", (c.engram_num_embeddings[idx], 32), "affine", target=tables[idx])
            mat(e + ".wkv", (128*5, 3*2*32), "mxfp8")
            for part in ("q_weight", "k_weight"):
                add(f"{e}.{part}", mx.ones((4, 128), dtype=mx.bfloat16))

    mat("embed", (c.vocab_size, c.dim), scale=.3)
    mat("head", (c.vocab_size, c.dim))
    norm("norm", c.dim)
    for i in range(c.n_layers):
        block(f"layers.{i}", c.n_routed_experts, experts, i)
    for i in range(c.num_nextn_predict_layers):
        block(f"mtp.{i}", c.dspark_n_routed_experts, dense)
    mat("mtp.0.main_proj", (128, 128*3), "mxfp8")
    norm("mtp.0.main_norm", 128)
    norm("mtp.2.norm", 128)
    mat("mtp.2.markov_head.embed", (c.vocab_size, 32))
    mat("mtp.2.markov_head.head", (c.vocab_size, 32))
    mat("mtp.2.confidence_head.proj", (1, 160))
    # These payloads must be ignored.
    add("vision.unexpected", mx.ones((1,)))
    add("aligner.unexpected", mx.ones((1,)))
    safe_shards(root, [*tables, dense, experts])
    raw = {"text_config": config, "omlx_deepseek_v41": {"version": 1, "quantized_modules": quant},
           "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": 258}
    (root / "config.json").write_text(json.dumps(raw))
    return raw


class StandaloneIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = contextlib.ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = stack.enter_context(workspace_tmp())
        write_mini_checkpoint(cls.root)
        cls.endpoint = stack.enter_context(live_server(cls.root, pread=True))
        cls.resident = stack.enter_context(load_deepseek_v41(
            cls.root, expert_source="resident", engram_source="local"))
        cls.prompt = [58, 21, 92, 161, 197, 15, 258, 37, 201, 49, 94, 210]

    def _trace(self, model):
        cache = model.make_cache()
        logits = model(self.prompt, cache)
        results = [logits]
        for _ in range(3):
            logits = model(mx.argmax(logits[:, -1:], axis=-1), cache)
            results.append(logits)
        return mx.concatenate(results, axis=1)

    def test_paged_local_remote_and_remote_only_exact_parity(self):
        expected = self._trace(self.resident)
        for experts, slots, remote_only in (("tb4", 4, True), ("local", 4, False),
                                             ("local", 3, False), ("tb4", 3, False)):
            with self.subTest(experts=experts, slots=slots):
                with load_deepseek_v41(None if remote_only else self.root, tb4_endpoint=self.endpoint,
                                       tokenizer_path=self.root, expert_source=experts, engram_source="tb4",
                                       slots=slots, verify_blake3=True) as model:
                    _same(self, self._trace(model), expected)
                    stats = model.expert_bank.stats()
                    self.assertGreater(stats["evictions"], 0)
                    self.assertGreater(stats["fetch_calls"], 0)
                    self.assertGreater(model.client.stats()["engram_bytes_fetched"], 0)
                    self.assertEqual(model.expert_bank.policy, "slru")
                    if experts == "local":
                        self.assertEqual(model.client.ping_stats()["expert_reqs"], baseline)
                    if remote_only:
                        self.assertGreater(model.client.stats()["bytes_fetched"], stats["bytes_fetched"])
                    baseline = model.client.ping_stats()["expert_reqs"]

    def test_streaming_and_batched_prefill_exact(self):
        model = self.resident
        batch_cache, stream_cache = model.make_cache(), model.make_cache()
        expected = model(self.prompt, batch_cache)
        actual = mx.concatenate([model([tok], stream_cache) for tok in self.prompt], axis=1)
        _same(self, actual, expected)
        for layer in range(model.config.n_layers):
            for slot in (1, 2, 3, 4, 5, 6):
                a, b = batch_cache[layer][slot], stream_cache[layer][slot]
                if a is not None:
                    np.testing.assert_array_equal(np.array(a), np.array(b))
                else:
                    self.assertIsNone(b)

    def test_long_prefill_sorted_resident_and_chunked_local_experts(self):
        rng = np.random.default_rng(59)
        prompt = rng.integers(3, 258, 37).tolist()
        batch, stream = self.resident.make_cache(), self.resident.make_cache()
        expected = self.resident(prompt, batch)
        actual = mx.concatenate([self.resident([tok], stream) for tok in prompt], axis=1)
        _same(self, actual, expected)
        for slot in (4, 5):
            _same(self, batch[2][slot], stream[2][slot])
        for slots in (3, 8):
            with self.subTest(slots=slots), load_deepseek_v41(
                    self.root, expert_source="local", engram_source="local", slots=slots) as model:
                _same(self, model(prompt), expected)

    def test_failed_local_reads_release_native_reservations(self):
        with load_deepseek_v41(self.root, expert_source="local", engram_source="local", slots=3) as model:
            bank = model.expert_bank
            with bank.pinned(0, [0, 1, 2]):
                pass
            with patch.object(bank._source, "read_into", side_effect=OSError("interrupted positional read")):
                with self.assertRaisesRegex(OSError, "interrupted positional read"):
                    with bank.pinned(0, [0, 3, 4]):
                        self.fail("failed read yielded slots")
            with bank.pinned(0, [3, 4, 5]) as slots:
                self.assertEqual(len(set(slots.tolist())), 3)
            _same(self, model(self.prompt), self.resident(self.prompt))

    def test_routed_swiglu_matches_dense_reference_with_pre_down_weights(self):
        expert = self.resident.layers[0].ffn.routed
        inputs = np.random.default_rng(38).standard_normal((1, 4, 128), dtype=np.float32)
        x = quantize_activation(mx.array(inputs).astype(mx.bfloat16))
        ids = mx.array([[[0, 7], [5, 2], [1, 4], [3, 6]]])
        weights = mx.array([[[.1875, 1.3125], [.375, 1.125], [1.25, .25], [.625, .875]]])

        def decode(projection):
            return mx.dequantize(projection.weight, projection.scales, group_size=32,
                                 bits=4, mode="mxfp4", dtype=mx.float32)[ids]

        w1, w3, w2 = [decode(p) for p in expert.projections]
        inp = x.astype(mx.float32)[..., None, None, :]
        gate = (inp @ w1.swapaxes(-1, -2)).astype(x.dtype).astype(mx.float32).squeeze(-2)
        up = (inp @ w3.swapaxes(-1, -2)).astype(x.dtype).astype(mx.float32).squeeze(-2)
        gate = mx.minimum(gate, 10.0)
        up = mx.clip(up, -10.0, 10.0)
        weighted = ((gate / (1 + mx.exp(-gate))) * up * weights[..., None]).astype(x.dtype)
        hidden = quantize_activation(weighted).astype(mx.float32)[..., None, :]
        expected = (hidden @ w2.swapaxes(-1, -2)).astype(x.dtype).squeeze(-2)
        actual = expert(x, ids, weights)
        self.assertLess(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item(), 1e-2)

    def test_snapshot_rollback_all_slots(self):
        model = self.resident
        for start, kept in ((3, 0), (3, 1), (4, 3), (3, 2)):
            with self.subTest(start=start, kept=kept):
                reference, verify = model.make_cache(), model.make_cache()
                model(self.prompt[:start + kept], reference)
                model(self.prompt[:start], verify)
                self.assertEqual(verify.snapshot(), start)
                model(self.prompt[start:start + 7], verify)
                verify.rollback(start + kept)
                self.assertEqual(verify.offset, reference.offset)
                _same(self, model([93], verify), model([93], reference))

    def test_natural_and_forced_rejection_speculation(self):
        model = self.resident
        expected = list(generate_tokens(model, self.prompt, max_tokens=8, stop_at_eos=False))
        with load_deepseek_v41(self.root, expert_source="local", engram_source="local",
                               slots=3, enable_mtp=True) as draft:
            actual = list(generate_tokens(draft, self.prompt, max_tokens=8, stop_at_eos=False))
            self.assertEqual(actual, expected)
            target, rings = draft.make_cache(), draft.dspark.make_caches()
            logits, hidden = draft(self.prompt, target, return_dspark_hidden=True)
            draft.dspark.append_context(hidden, 0, rings)
            seed = mx.argmax(logits[:, -1:], axis=-1)
            tokens, scores, confidence = draft.dspark.draft_block(seed, draft.embed, draft.head.weight, rings)
            self.assertEqual(len(rings), 3)
            self.assertEqual(tokens.shape, (1, 6))
            self.assertEqual(scores.shape, (1, 5, draft.config.vocab_size))
            self.assertEqual(confidence.shape, (1, 5))
            self.assertTrue(mx.all(mx.isfinite(confidence)).item())
            bad = (expected[1] + 1) % model.config.vocab_size
            proposals = mx.array([[expected[0], bad, 5, 6, 7, 8]])
            with patch.object(draft.dspark, "draft_block", return_value=(proposals, None, None)):
                step = draft.dspark.speculative_verify_step(draft, seed, target, rings)
            self.assertEqual((step.tokens, step.accepted, step.proposed), (expected[1:2], 0, 5))
            self.assertEqual(target.offset, len(self.prompt) + 1)
            self.assertTrue(all(r.offset == target.offset for r in rings))
            next_logits = draft([[expected[1]]], target)
            self.assertEqual(mx.argmax(next_logits[:, -1:], axis=-1).item(), expected[2])

            target, rings = draft.make_cache(), draft.dspark.make_caches()
            _, hidden = draft(self.prompt, target, return_dspark_hidden=True)
            draft.dspark.append_context(hidden, 0, rings)
            proposals = mx.array([expected[:6]])
            with patch.object(draft.dspark, "draft_block", return_value=(proposals, None, None)):
                step = draft.dspark.speculative_verify_step(draft, seed, target, rings)
            self.assertEqual((step.tokens, step.accepted, step.proposed), (expected[1:7], 5, 5))
            self.assertTrue(all(r.offset == len(self.prompt) + 6 for r in rings))

    def test_benchmark_cli_json_markdown_and_resident_reference(self):
        paths = {ext: self.root / f"summary.{ext}" for ext in ("json", "md")}
        script = _ROOT / "bench/bench_dsv41_standalone.py"
        base = [sys.executable, "-Werror", str(script), "--model-path", str(self.root),
                "--tb4-endpoint", self.endpoint, "--expert-source", "local", "--engram-source", "tb4",
                "--slots", "3", "--token-ids", json.dumps(self.prompt), "--max-tokens", "3",
                "--json-out", str(paths["json"]), "--md-out", str(paths["md"])]

        def run(*options):
            result = subprocess.run([*base, *options], cwd=_ROOT, check=True, capture_output=True, text=True)
            self.assertEqual(result.stderr, "")
            return json.loads(paths["json"].read_text())

        parity = run("--mode", "parity", "--ref-resident")
        self.assertEqual(parity["matched"], 3)
        self.assertEqual(parity["max_abs_logit_diff"], 0)
        self.assertIn("3/3", paths["md"].read_text())
        npz = self.root / "reference.npz"
        np.savez(npz, tokens=parity["tokens"], logprobs=parity["logprobs"])
        self.assertEqual(run("--mode", "parity", "--ref-file", str(npz))["max_abs_logprob_diff"], 0)
        bench = run("--mode", "bench", "--enable-mtp")
        self.assertGreater(bench["cold"]["prefill_tok_per_s"], 0)
        self.assertGreater(bench["warm"]["mtp_tokens_per_step"], 0)
        self.assertGreater(bench["remote_engram_p99_ms"], 0)
        self.assertEqual(bench["expert_policy"], "slru")

        calls = []

        class ReferenceHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, data))
                answer = {"choices": [{"token_ids": parity["tokens"],
                                       "logprobs": {"token_logprobs": parity["logprobs"]}}]}
                body = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), ReferenceHandler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1"
                api = run("--mode", "parity", "--ref-url", url, "--ref-model", "mini")
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(api["matched"], 3)
        path, data = calls[0]
        self.assertEqual(path, "/v1/completions")
        self.assertEqual((data["temperature"], data["logprobs"], data["top_logprobs"]), (0, True, 5))

    def test_zero_omlx_and_generation_cli(self):
        options = ["--model-path", str(self.root), "--expert-source", "resident",
                   "--engram-source", "local", "--prompt", "test", "--max-tokens", "2"]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(options)
        self.assertEqual(output.getvalue(), generate_text(self.resident, "test", max_tokens=2) + "\n")
        result = subprocess.run(
            [sys.executable, "-Werror", "-m", "mlx_tb_moe.models.deepseek_v41.generate", "--help"],
            cwd=_ROOT, check=True, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(_ROOT / "python")})
        self.assertIn("--enable-mtp", result.stdout)
        self.assertFalse(any(name == "omlx" or name.startswith("omlx.") for name in sys.modules))


if __name__ == "__main__":
    unittest.main()
