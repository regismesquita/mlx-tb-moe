from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mlx_tb_moe import NgramHash, RemoteEngramTable, RemoteExpertOffloadPlan, RemoteTensorFile, TbWeightClient
from mlx_tb_moe._arrays import mx
from test_protocol_roundtrip import live_server, safe_shards, workspace_tmp

_KEY = "language_model.layers.1.engram.embed"
_EXPERT_KEY = "language_model.layers.0.ffn.experts.w1.weight"


def config(**overrides):
    args = {
        "engram_layer_ids": [1, 14],
        "engram_compressed_vocab_size": 5,
        "engram_pad_token_id": 2,
        "engram_max_ngram_size": 3,
        "engram_n_heads": 2,
        "engram_vocab_size": 11,
        "engram_num_embeddings": [60, 120],
    }
    args.update(overrides)
    return args


def table_fixture(root):
    codes = (np.arange(60 * 32).reshape(60, 32) + np.arange(60)[:, None]) % 16
    packed = np.zeros((60, 4), dtype="<u4")
    for nibble in range(8):
        packed |= codes[:, nibble::8].astype(np.uint32) << (nibble * 4)
    scales = np.full((60, 1), 0x3D80, dtype="<u2")  # 0.0625 as BF16
    biases = np.full((60, 1), 0xBE00, dtype="<u2")  # -0.125 as BF16
    expert_weight = np.arange(36, dtype="<f4").reshape((3, 3, 4)) / 3
    safe_shards(root, [
        {_KEY + ".weight": ("U32", packed), _EXPERT_KEY: ("F32", expert_weight)},
        {_KEY + ".scales": ("BF16", scales), _KEY + ".biases": ("BF16", biases)},
    ])
    return packed, scales, biases, codes.astype(np.float32) * np.float32(0.0625) - np.float32(0.125), expert_weight


class EngramAndOmlxTests(unittest.TestCase):
    def test_hash_matches_scalar_reference_and_streaming_history(self):
        token_map = [0, 1, 2, 1, 3, 4]
        hasher = NgramHash(config(), token_map)
        ids = np.array([[0, 3, 1, 5, 4]])
        masked = np.array([[False, False, True, False, False]])
        rows, history = hasher(ids, image_mask=masked)
        reference = np.empty_like(rows)
        tokens = [0, 1, -1, 4, 3]
        for table, (layer, primes) in enumerate(((1, [11, 13, 17, 19]), (14, [23, 29, 31, 37]))):
            rng = np.random.default_rng(10007 * layer)
            multipliers = rng.integers(0, (2**63 - 1) // 5 // 2, 3) * 2 + 1
            for i in range(len(tokens)):
                blocked = False
                combined = offset = col = 0
                for shift in range(3):
                    value = tokens[i - shift] if i >= shift else -1
                    blocked |= value < 0
                    combined ^= (2 if blocked else value) * int(multipliers[shift])
                    if shift:
                        for _ in range(2):
                            reference[0, i, table, col] = offset + combined % primes[col]
                            offset += primes[col]
                            col += 1
        np.testing.assert_array_equal(rows, reference)
        a, history_a = hasher(ids[:, :3], image_mask=masked[:, :3])
        b, history_b = hasher(ids[:, 3:], history_a, masked[:, 3:])
        np.testing.assert_array_equal(np.concatenate([a, b], axis=1), rows)
        np.testing.assert_array_equal(history_b, history)
        np.testing.assert_array_equal(hasher(ids[0], image_mask=masked[0])[0], rows[0])
        self.assertEqual(hasher(ids[:, :0])[0].shape, (1, 0, 2, 4))

    def test_deepseek_prime_layout(self):
        h = NgramHash(config(engram_max_ngram_size=4, engram_n_heads=8,
                             engram_vocab_size=16_000_000,
                             engram_num_embeddings=[384_006_168, 384_016_682]), [0, 1, 2, 1, 3, 4])
        rows, history = h(np.array([[0, 3, 5]]))
        self.assertEqual(rows.shape, (1, 3, 2, 24))
        self.assertTrue(np.all(rows[0, :, 0] < 384_006_168))
        self.assertTrue(np.all(rows[0, :, 1] < 384_016_682))
        self.assertEqual(history.tolist(), [[0, 1, 4]])

    def test_remote_engram_lookup_dequantizes_and_reuses_prefetch(self):
        with workspace_tmp() as root:
            _, _, _, values, _ = table_fixture(root)
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                hasher = NgramHash(config(), [0, 1, 2, 1, 3, 4])
                eng = RemoteEngramTable(client, 0, ngram_hash=hasher, use_mlx=False)
                tokens = np.array([[0, 3, 1, 5, 4]])
                indices, history = hasher(tokens)
                result, actual_history = eng(tokens, return_history=True)
                np.testing.assert_array_equal(result, values[indices[..., 0, :]])
                np.testing.assert_array_equal(history, actual_history)
                self.assertEqual(client.ping_stats()["engram_reqs"], 1)
                future = eng.prefetch(tokens)
                self.assertIsNotNone(future)
                future.result(timeout=3)
                counts = client.ping_stats()
                self.assertEqual((counts["prefetch_reqs"], counts["engram_reqs"]), (1, 2))
                np.testing.assert_array_equal(eng(tokens), result)
                self.assertEqual(client.ping_stats()["engram_reqs"], 2)
                np.testing.assert_array_equal(eng.lookup([[59, 2, 59]]), values[[[59, 2, 59]]])
                self.assertEqual(eng.lookup([]).shape, (0, 32))
                if mx is not None:
                    mlx_eng = RemoteEngramTable(client, 0, ngram_hash=hasher, use_mlx=True)
                    predicted = mlx_eng.prefetch(tokens)
                    predicted.result(timeout=3)
                    np.testing.assert_array_equal(np.asarray(mlx_eng(tokens).astype(mx.float32)), result)
                    self.assertEqual(mlx_eng.lookup([]).shape, (0, 32))

    def test_omlx_plan_positional_reads_and_writable_views(self):
        with workspace_tmp() as root:
            _, _, _, _, original = table_fixture(root)
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                plan = RemoteExpertOffloadPlan(client)
                slab = plan.slab(_EXPERT_KEY, np.int32(2))
                self.assertEqual((slab.expert, slab.shape, slab.dtype, slab.offset, slab.nbytes),
                                 (2, (3, 4), "F32", 96, 48))
                slots = np.full((2, 3, 4), 123, dtype=np.float32)
                self.assertEqual(plan.read_into(slab, slots[1]), slots[1].nbytes)
                np.testing.assert_array_equal(slots[0], 123)
                np.testing.assert_array_equal(slots[1], original[2])
                self.assertEqual(plan.read(plan.slab(_EXPERT_KEY)), original.tobytes())
                with self.assertRaises(IndexError):
                    plan.slab(_EXPERT_KEY, 3)
                with self.assertRaises(ValueError):
                    plan.read_into(slab, slots[..., ::2])
                plan.prefetch_experts(0, [2])
                self.assertEqual(client.ping_stats()["prefetch_reqs"], 1)

    def test_native_omlx_plan_can_validate_remote_headers(self):
        module_name = "omlx.patches.deepseek_v41.moe_offload"
        upstream = ModuleType(module_name)

        class NativePlan:
            def __init__(self, path, raw, mapping, config, fraction, mtp_resident):
                self.entry = self._header(mapping[config.key])[config.key]
                self.capacity = round(self.entry["shape"][0] * fraction)
                self._closed = False

            def _header(self, filename):
                raise AssertionError(f"attempted a local header read for {filename}")

            def fetch(self, key, expert):
                return self.read(self.slab(key, expert))

        upstream.ExpertOffloadPlan = NativePlan
        with workspace_tmp() as root:
            _, _, _, _, weights = table_fixture(root)
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                with patch.dict(sys.modules, {module_name: upstream}):
                    plan = RemoteExpertOffloadPlan.for_omlx(client, SimpleNamespace(key=_EXPERT_KEY), 2 / 3)
                self.assertIsInstance(plan, NativePlan)
                self.assertEqual((plan.capacity, plan.entry["dtype"]), (2, "F32"))
                self.assertEqual(plan.fetch(_EXPERT_KEY, 1), weights[1].tobytes())
                plan.close()
                with self.assertRaises(RuntimeError):
                    plan.fetch(_EXPERT_KEY, 1)

    def test_omlx_tensorfile_storage_contract(self):
        with workspace_tmp() as root:
            packed, scales, biases, _, _ = table_fixture(root)
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                reader = RemoteTensorFile(client)
                rows = np.array([[59, 3], [3, 0]])
                lookahead = reader.advise_rows(_KEY + ".weight", rows)
                self.assertIsNotNone(lookahead)
                lookahead.result(timeout=3)
                for field, raw, expected_dtype in (("weight", packed, "U32"), ("scales", scales, "BF16"),
                                                   ("biases", biases, "BF16")):
                    key = f"{_KEY}.{field}"
                    result, dtype = reader.read(key, rows)
                    self.assertEqual(dtype, expected_dtype)
                    np.testing.assert_array_equal(result, raw[rows])
                    np.testing.assert_array_equal(reader.read(key)[0], raw)
                    self.assertEqual(reader.read(key, [])[0].shape, (0, raw.shape[1]))
                with self.assertRaises(IndexError):
                    reader.read(_KEY + ".weight", [-1])
                reader.close()
                with self.assertRaises(RuntimeError):
                    reader.read(_KEY + ".weight", [0])

    def test_launch_omlx_tb4_call_contract(self):
        module_name = "omlx.patches.deepseek_v41.moe_offload"
        upstream = ModuleType(module_name)

        class NativePlan:
            def __init__(self, path, raw, mapping, config, fraction, mtp_resident=False):
                self.path = path
                self.entry = self._header(mapping[config.key])[config.key]
                self.capacity = round(self.entry["shape"][0] * fraction)
                self.mtp_resident = mtp_resident
                self._closed = False

            def _header(self, filename):
                raise AssertionError(f"attempted a local header read for {filename}")

        upstream.ExpertOffloadPlan = NativePlan
        with workspace_tmp() as root:
            packed, _, _, _, weights = table_fixture(root)
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                shard_headers = client.get_shard_headers()
                self.assertEqual(len(shard_headers), 2)
                shard0 = sorted(shard_headers)[0]
                hdr0, data_start, v_size = shard_headers[shard0]
                self.assertEqual(data_start, 0)
                self.assertIn(_EXPERT_KEY, hdr0)
                self.assertGreater(v_size, 0)
                with RemoteTensorFile(client=client, path=root / shard0, filename=shard0) as tf:
                    self.assertIn(_EXPERT_KEY, tf.header)
                    arr, dtype = tf.read(_EXPERT_KEY, rows=None, metal_backed=False)
                    self.assertEqual(dtype, "F32")
                    np.testing.assert_array_equal(arr, weights)
                    rows_arr, rdtype = tf.read(_KEY + ".weight", rows=np.array([0, 59]))
                    self.assertEqual(rdtype, "U32")
                    np.testing.assert_array_equal(rows_arr, packed[[0, 59]])
                with patch.dict(sys.modules, {module_name: upstream}):
                    plan = RemoteExpertOffloadPlan(
                        client=client,
                        path=root,
                        raw={},
                        mapping={_EXPERT_KEY: shard0},
                        config=SimpleNamespace(key=_EXPERT_KEY),
                        fraction=2 / 3,
                        mtp_resident=True,
                    )
                self.assertIsInstance(plan, NativePlan)
                self.assertTrue(plan.mtp_resident)
                self.assertEqual(plan.read(plan.slab(_EXPERT_KEY, 0)), weights[0].tobytes())
                # P0-1 regression: monkeypatched factory function fails cleanly unless base_cls is passed
                upstream.ExpertOffloadPlan = lambda *a, **kw: None
                with patch.dict(sys.modules, {module_name: upstream}):
                    with self.assertRaises(TypeError):
                        RemoteExpertOffloadPlan(
                            client=client,
                            path=root,
                            raw={},
                            mapping={_EXPERT_KEY: shard0},
                            config=SimpleNamespace(key=_EXPERT_KEY),
                            fraction=2 / 3,
                        )
                    plan2 = RemoteExpertOffloadPlan(
                        client=client,
                        path=root,
                        raw={},
                        mapping={_EXPERT_KEY: shard0},
                        config=SimpleNamespace(key=_EXPERT_KEY),
                        fraction=2 / 3,
                        mtp_resident=True,
                        base_cls=NativePlan,
                    )
                self.assertIsInstance(plan2, NativePlan)
                self.assertEqual(plan2.read(plan2.slab(_EXPERT_KEY, 2)), weights[2].tobytes())

    def test_p0_f8_e8m0fnu_metal_owner_and_mtp_prefix_isolation(self):
        from mlx_tb_moe._arrays import layout

        dt, shape = layout("F8_E8M0FNU", (3, 4, 8), 96)
        self.assertEqual((dt, shape), (np.dtype("u1"), (3, 4, 8)))
        with workspace_tmp() as root:
            main_w = np.arange(24, dtype="<f4").reshape((2, 3, 4))
            mtp_w = np.arange(100, 124, dtype="<f4").reshape((2, 3, 4))
            e8m0 = np.arange(12, dtype=np.uint8).reshape((2, 6))
            safe_shards(root, [{
                "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": ("F32", main_w),
                "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales": ("F8_E8M0FNU", e8m0),
                "mtp.layers.0.mlp.switch_mlp.gate_proj.weight": ("F32", mtp_w),
            }])
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                manifest = client.hello()
                self.assertEqual(len(manifest["layers"]), 1)
                self.assertEqual(manifest["layers"][0]["layer_id"], 0)
                with RemoteTensorFile(client=client) as tf:
                    arr_scales, dt_s = tf.read(
                        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales",
                        rows=None,
                        metal_backed=True,
                    )
                    self.assertEqual((dt_s, arr_scales.shape), ("F8_E8M0FNU", (2, 6)))
                    np.testing.assert_array_equal(arr_scales, e8m0)
                    if mx is not None:
                        self.assertIsNotNone(getattr(arr_scales, "_owner", None))
                    arr_mtp, dt_m = tf.read(
                        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
                        rows=None,
                        metal_backed=False,
                    )
                    self.assertEqual(dt_m, "F32")
                    np.testing.assert_array_equal(arr_mtp, mtp_w)

    def test_mode_c_hybrid_80_local_2_remote_engram_routing(self):
        import importlib.util
        import json
        import os
        import shutil
        from pathlib import Path
        from mlx_tb_moe import all_expert_shards_local, local_first_enabled

        with workspace_tmp() as remote_root, workspace_tmp() as local_root:
            # Build an 82-shard DeepSeek-V4.1 layout on the M4 server:
            #   shards 00001..00002 = pure Engram (remote only on M4!)
            #   shards 00003..00082 = 80 dense + routed expert + MTP shards (copied locally to M1 Max!)
            codes = (np.arange(60 * 32).reshape(60, 32) + np.arange(60)[:, None]) % 16
            packed = np.zeros((60, 4), dtype="<u4")
            for nibble in range(8):
                packed |= codes[:, nibble::8].astype(np.uint32) << (nibble * 4)
            scales = np.full((60, 1), 0x3D80, dtype="<u2")
            biases = np.full((60, 1), 0xBE00, dtype="<u2")
            exp_w = np.arange(24, dtype="<f4").reshape((2, 3, 4))
            mtp_w = np.arange(24, 48, dtype="<f4").reshape((2, 3, 4))

            shards = [
                {
                    "language_model.layers.14.engram.embed.weight": ("U32", packed),
                    "language_model.layers.14.engram.embed.scales": ("BF16", scales),
                    "language_model.layers.14.engram.embed.biases": ("BF16", biases),
                },
                {
                    "language_model.layers.1.engram.embed.weight": ("U32", packed),
                    "language_model.layers.1.engram.embed.scales": ("BF16", scales),
                    "language_model.layers.1.engram.embed.biases": ("BF16", biases),
                },
            ]
            for idx in range(80):
                layer_idx = idx // 2
                if idx < 77:
                    proj = "w1" if idx % 2 == 0 else "w2"
                    shards.append({f"language_model.layers.{layer_idx}.ffn.experts.{proj}.weight": ("F32", exp_w + idx)})
                else:
                    shards.append({f"language_model.mtp.{idx - 77}.ffn.experts.w1.weight": ("F32", mtp_w + idx)})
            safe_shards(remote_root, shards)

            # Copy metadata + ONLY shards 00003..00082 (80 local shards) into local_root;
            # shards 00001 & 00002 (Engram) remain remote-only on M4!
            shutil.copy2(remote_root / "model.safetensors.index.json", local_root / "model.safetensors.index.json")
            wm = json.loads((local_root / "model.safetensors.index.json").read_text())["weight_map"]
            shard_names = sorted(set(wm.values()))
            self.assertEqual(len(shard_names), 82)
            remote_only = set(shard_names[:2])
            for name in shard_names[2:]:
                shutil.copy2(remote_root / name, local_root / name)

            self.assertTrue(all_expert_shards_local(local_root, wm))
            (local_root / shard_names[2]).unlink()
            self.assertFalse(all_expert_shards_local(local_root, wm))
            shutil.copy2(remote_root / shard_names[2], local_root / shard_names[2])
            self.assertTrue(all_expert_shards_local(local_root, wm))

            with live_server(remote_root) as endpoint, TbWeightClient(endpoint) as client:
                class NativePlan:
                    def __init__(self, path, raw, mapping, config, fraction, mtp_resident=False):
                        self.native_used = True
                        self.path = path
                        self.fraction = fraction
                        self.mtp_resident = mtp_resident

                # Direct RemoteExpertOffloadPlan.for_omlx honors OMLX_TB4_LOCAL_FIRST=1
                with patch.dict(os.environ, {"OMLX_TB4_LOCAL_FIRST": "1"}):
                    self.assertTrue(local_first_enabled())
                    native = RemoteExpertOffloadPlan.for_omlx(
                        client,
                        SimpleNamespace(),
                        0.068,
                        path=local_root,
                        raw={},
                        mapping=wm,
                        mtp_resident=True,
                        base_cls=NativePlan,
                    )
                    self.assertIs(type(native), NativePlan)
                    self.assertTrue(native.native_used)

                # End-to-end verification of scripts/launch_omlx_tb4.py install_tb4_hooks in Mode C
                launcher_path = Path(__file__).resolve().parents[2] / "scripts" / "launch_omlx_tb4.py"
                if launcher_path.is_file():
                    spec = importlib.util.spec_from_file_location("launch_omlx_tb4_test", launcher_path)
                    launcher = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(launcher)

                    local_opened = []
                    native_plans = []

                    class OrigTensorFile:
                        def __init__(self, path):
                            self.path = Path(path)
                            local_opened.append(self.path.name)

                    class OrigPlan:
                        def __init__(self, path, raw, mapping, config, fraction, mtp_resident=False):
                            native_plans.append(str(path))
                            self.is_native = True

                    class OrigSlots:
                        def ensure_ids(self, ids):
                            raise AssertionError("the routing test should not allocate expert slots")

                        def _resize(self, capacity):
                            raise AssertionError("the routing test should not resize expert slots")

                    mod_omlx = ModuleType("omlx")
                    mod_disc = ModuleType("omlx.model_discovery")
                    mod_disc._missing_weight_shards = lambda d: ("should_not_run",)
                    mod_disc.estimate_model_size = lambda d: -1
                    mod_patches = ModuleType("omlx.patches")
                    mod_dsv = ModuleType("omlx.patches.deepseek_v41")
                    mod_load = ModuleType("omlx.patches.deepseek_v41.loading")
                    mod_moe = ModuleType("omlx.patches.deepseek_v41.moe_offload")
                    mod_res = ModuleType("omlx.patches.deepseek_v41.residency")
                    mod_stor = ModuleType("omlx.patches.deepseek_v41.storage")
                    mod_stor.TensorFile = OrigTensorFile
                    mod_load.TensorFile = OrigTensorFile
                    mod_moe.ExpertOffloadPlan = OrigPlan
                    mod_moe._ExpertSlots = OrigSlots
                    mod_res.header_with_offset = lambda fn, sz, mt: ({"local": fn}, 16)
                    mod_res.checkpoint_signature = lambda mp: tuple(
                        sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in Path(mp).glob("*.safetensors"))
                    )
                    mod_moe.header_with_offset = mod_res.header_with_offset
                    mod_moe.checkpoint_signature = mod_res.checkpoint_signature

                    fake_mods = {
                        "omlx": mod_omlx,
                        "omlx.model_discovery": mod_disc,
                        "omlx.patches": mod_patches,
                        "omlx.patches.deepseek_v41": mod_dsv,
                        "omlx.patches.deepseek_v41.loading": mod_load,
                        "omlx.patches.deepseek_v41.moe_offload": mod_moe,
                        "omlx.patches.deepseek_v41.residency": mod_res,
                        "omlx.patches.deepseek_v41.storage": mod_stor,
                    }
                    with patch.dict(sys.modules, fake_mods), patch.dict(
                        os.environ, {"OMLX_TB4_LOCAL_FIRST": "1", "OMLX_TB4_CLIENT": "rust", "OMLX_TB4_NVME_CACHE_DIR": ""}
                    ):
                        launcher.install_tb4_hooks(local_root, endpoint)
                        self.assertIsNone(mod_disc._missing_weight_shards(local_root))
                        sig = mod_res.checkpoint_signature(local_root)
                        self.assertEqual(len(sig), 82)
                        self.assertEqual({Path(x[0]).name for x in sig}, set(shard_names))
                        est = mod_disc.estimate_model_size(local_root)
                        self.assertGreater(est, sum((local_root / n).stat().st_size for n in shard_names[2:]))

                        # Local shard (00003) -> native OrigTensorFile
                        tf_local = mod_stor.TensorFile(local_root / shard_names[2])
                        self.assertIsInstance(tf_local, OrigTensorFile)
                        self.assertEqual(local_opened, [shard_names[2]])

                        # Remote Engram shards (00001 & 00002) -> RemoteTensorFile over TB4!
                        for rem in sorted(remote_only):
                            with mod_stor.TensorFile(local_root / rem) as tf_rem:
                                self.assertIsInstance(tf_rem, RemoteTensorFile)
                                layer_key = next(k for k in tf_rem.header if k.endswith(".weight"))
                                arr, dt = tf_rem.read(layer_key, rows=np.array([0, 59]))
                                self.assertEqual(dt, "U32")
                                np.testing.assert_array_equal(arr, packed[[0, 59]])

                        # ExpertOffloadPlan -> native OrigPlan (0 TB4 expert traffic!)
                        before_stats = client.ping_stats()
                        plan = mod_moe.ExpertOffloadPlan(local_root, {}, wm, SimpleNamespace(), 0.068, mtp_resident=True)
                        self.assertIsInstance(plan, OrigPlan)
                        self.assertEqual(len(native_plans), 1)
                        self.assertEqual(client.ping_stats()["expert_reqs"], before_stats["expert_reqs"])
