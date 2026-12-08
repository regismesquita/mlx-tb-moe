from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np

from mlx_tb_moe import (ExpertSlotCache, OnDemandSwitchGLU, PagedExpertBank, PagedSwitchGLU,
                        RustPagedExpertBank, RustTbWeightClient, TbWeightClient)
from mlx_tb_moe._arrays import mx
from test_protocol_roundtrip import live_server, safe_shards, workspace_tmp

_PROJ = ("gate_proj", "up_proj", "down_proj")


def model_fixture(root, mode):
    rng = np.random.default_rng(42)
    stored, weights = {}, []
    fp4_levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    for layer in (0, 1):
        for proj, name in enumerate(_PROJ):
            shape = (5, 32, 32)
            key = f"model.layers.{layer}.mlp.switch_mlp.{name}"
            if mode in ("F32", "F16"):
                weight = rng.normal(0, 0.1, size=shape).astype(np.float32 if mode == "F32" else np.float16)
                stored[key + ".weight"] = mode, weight
                if layer == 0:
                    weights.append(weight)
                continue
            bits = 8 if mode == "mxfp8" else 4
            if mode == "mxfp8":
                # E4M3FN codes for exactly representable small normal values and both signs.
                samples = np.array([0, 32, 40, 48, 56, 64, 72, 160, 168, 176, 184, 192, 200], dtype=np.uint8)
                levels = np.array([0, .125, .25, .5, 1, 2, 4, -.125, -.25, -.5, -1, -2, -4], dtype=np.float32)
                indices = rng.integers(len(samples), size=shape)
                codes, unpacked = samples[indices], levels[indices]
            else:
                codes = rng.integers(0, 16, size=shape, dtype=np.uint8)
                unpacked = fp4_levels[codes]
            steps = 32 // bits
            packed = np.zeros((*shape[:-1], shape[-1] // steps), dtype=np.uint32)
            for shift in range(steps):
                packed |= codes[..., shift::steps].astype(np.uint32) << (bits * shift)
            stored[key + ".weight"] = "U32", packed
            if mode == "affine":
                scales = rng.uniform(0.01, 0.04, (*shape[:-1], 1)).astype(np.float32)
                biases = rng.uniform(-0.2, -0.05, (*shape[:-1], 1)).astype(np.float32)
                stored[key + ".scales"] = "F32", scales
                stored[key + ".biases"] = "F32", biases
                weight = codes.astype(np.float32) * scales + biases
            else:
                exponents = rng.integers(-7, -4, (*shape[:-1], 1), dtype=np.int16)
                stored[key + ".scales"] = "U8", (exponents + 127).astype(np.uint8)
                weight = unpacked * (np.float32(2) ** exponents)
            if layer == 0:
                weights.append(weight)
    all_keys = list(stored)
    safe_shards(root, [{k: stored[k] for k in all_keys[::2]}, {k: stored[k] for k in all_keys[1::2]}])
    return stored, weights


def cpu_reference(x, ids, weights):
    mapped = [weight[ids] for weight in weights]

    def project(values, weight):
        return np.matmul(values.astype(np.float32), weight.astype(np.float32).swapaxes(-1, -2)).astype(x.dtype)

    gate, up = (project(x[:, :, None, None, :], weight) for weight in mapped[:2])
    hidden = (gate / (1 + np.exp(-gate))) * up
    return project(hidden, mapped[2]).squeeze(-2)


def mlx_reference(x, ids, stored, mode):
    def project(values, name):
        key = f"model.layers.0.mlp.switch_mlp.{name}"
        weight = mx.array(stored[key + ".weight"][1])
        if mode in ("F32", "F16"):
            return mx.gather_mm(values, weight.swapaxes(-1, -2), rhs_indices=ids)
        scales = mx.array(stored[key + ".scales"][1])
        biases = mx.array(stored[key + ".biases"][1]) if mode == "affine" else None
        return mx.gather_qmm(values, weight, scales, biases, rhs_indices=ids, mode=mode,
                             group_size=32, bits=8 if mode == "mxfp8" else 4)
    expanded = mx.expand_dims(x, (-2, -3))
    gate = project(expanded, _PROJ[0])
    up = project(expanded, _PROJ[1])
    return project((gate * mx.sigmoid(gate)) * up, _PROJ[2]).squeeze(-2)


class PagedExpertTests(unittest.TestCase):
    @unittest.skipIf(mx is None, "requires MLX")
    def test_lazy_hit_outputs_survive_same_slot_eviction(self):
        rng = np.random.default_rng(42)
        with workspace_tmp() as root:
            stored, _ = model_fixture(root, "affine")
            inputs = [mx.array(rng.standard_normal((1, 32), dtype=np.float32)) for _ in range(3)]
            routes = [np.array([[expert]], dtype=np.uint32) for expert in (0, 0, 1)]
            expected = [mlx_reference(x, mx.array(ids), stored, "affine")
                        for x, ids in zip(inputs, routes)]
            mx.eval(*expected)
            with live_server(root) as endpoint:
                for bank_type, client_type in ((PagedExpertBank, TbWeightClient),
                                               (RustPagedExpertBank, RustTbWeightClient)):
                    with self.subTest(bank=bank_type.__name__), ExitStack() as stack:
                        client = stack.enter_context(client_type(endpoint))
                        bank = bank_type(client, k_slots=1, use_mlx=True)
                        if bank_type is RustPagedExpertBank:
                            stack.enter_context(bank)
                        switch = PagedSwitchGLU(bank, 0)
                        with patch.object(mx, "eval", wraps=mx.eval) as evaluate, \
                                patch.object(mx, "depends", wraps=mx.depends) as depends:
                            first = switch(inputs[0], routes[0])
                            evaluate.assert_not_called()
                            second = switch(inputs[1], routes[1])
                            evaluate.assert_not_called()
                            third = switch(inputs[2], routes[2])
                            evaluate.assert_called_once()
                            self.assertEqual(list(map(id, evaluate.call_args.args)),
                                             [id(first), id(second)])
                            depends.assert_not_called()
                        self.assertEqual(list(switch._slot_readers), [0])
                        self.assertEqual(bank.stats()["evictions"], 1)
                        for actual, ref in zip((first, second, third), expected):
                            self.assertEqual(float(np.max(np.abs(np.asarray(actual) - np.asarray(ref)))), 0.0)

    @unittest.skipIf(mx is None, "requires MLX")
    def test_next_router_releases_completed_layer_readers(self):
        def route(x):
            return (mx.argmax(x, axis=-1, keepdims=True) % 5).astype(mx.uint32)

        with workspace_tmp() as root:
            model_fixture(root, "F32")
            with live_server(root) as endpoint:
                for bank_type, client_type in ((PagedExpertBank, TbWeightClient),
                                               (RustPagedExpertBank, RustTbWeightClient)):
                    with self.subTest(bank=bank_type.__name__), ExitStack() as stack:
                        client = stack.enter_context(client_type(endpoint))
                        bank = bank_type(client, k_slots=1, use_mlx=True)
                        if bank_type is RustPagedExpertBank:
                            stack.enter_context(bank)
                        first, second = (PagedSwitchGLU(bank, layer) for layer in (0, 1))
                        eval_token = mx.eval
                        with patch.object(mx, "eval", wraps=mx.eval) as evaluate, \
                                patch.object(mx, "depends", wraps=mx.depends) as depends:
                            output = first(mx.ones((1, 32)), mx.array([[0]])).squeeze(-2)
                            self.assertEqual(len(first._slot_readers), 1)
                            output = second(output, route(output))
                            self.assertEqual(len(first._slot_readers), 0)
                            self.assertEqual(len(second._slot_readers), 1)
                            eval_token(output)
                            first(mx.ones((1, 32)), mx.array([[1]]))
                            self.assertEqual(len(second._slot_readers), 0)
                            self.assertEqual(sum(map(len, first._slot_readers.values())), 1)
                            self.assertEqual(bank._last_layer, 0)
                            evaluate.assert_not_called()
                            depends.assert_not_called()

    def test_prefetch_skips_prefill_and_resident_experts(self):
        with workspace_tmp() as root:
            model_fixture(root, "F32")
            with live_server(root) as endpoint, TbWeightClient(endpoint) as client:
                bank = PagedExpertBank(client, k_slots=2, use_mlx=False)
                bank.ensure_and_remap(1, [1])
                with patch.object(client, "submit_prefetch") as submit:
                    switch = PagedSwitchGLU(bank, 0)
                    switch(np.ones((2, 1, 32)), np.array([[[0]], [[0]]]), predicted_ids=[2])
                    switch(np.ones((1, 32)), np.array([[0]]), predicted_ids=[1])
                    submit.assert_not_called()
                    switch(np.ones((1, 32)), np.array([[0]]), predicted_ids=[1, 2])
                    submit.assert_called_once_with(client.prefetch_experts, 1, (2,))

    def test_lru_pinning_and_no_slot_reallocation(self):
        self.assertIs(ExpertSlotCache, PagedExpertBank)
        self.assertIs(OnDemandSwitchGLU, PagedSwitchGLU)
        with workspace_tmp() as directory:
            _, weights = model_fixture(directory, "F32")
            with live_server(directory) as endpoint, TbWeightClient(endpoint) as client:
                bank = PagedExpertBank(client, k_slots=2, use_mlx=False)
                state = bank.layers[0]
                pointers = {key: value.ctypes.data for key, value in state.host.items()}
                first = bank.ensure_and_remap(0, [1, 2])
                np.testing.assert_array_equal(first, [0, 1])
                original = state.expert_to_slot[1]
                warm = bank.ensure_and_remap(0, [1, 3, 1])
                self.assertEqual(warm.tolist(), [original, 1, original])
                self.assertEqual(state.expert_to_slot[2], -1)
                np.testing.assert_array_equal(state.host[0, 0][warm[1]], weights[0][3])
                bank.ensure_and_remap(0, [4])
                self.assertEqual(state.expert_to_slot[3], -1)
                self.assertEqual(state.expert_to_slot[1], original)
                with self.assertRaises(ValueError):
                    bank.ensure_and_remap(0, [0, 1, 3])
                with self.assertRaises(IndexError):
                    bank.ensure_and_remap(0, [-1])
                self.assertEqual({key: value.ctypes.data for key, value in state.host.items()}, pointers)
                stats = bank.stats()
                self.assertEqual((stats["hits"], stats["misses"], stats["evictions"]), (2, 4, 2))
                self.assertEqual(stats["hit_rate"], 1 / 3)
                self.assertEqual(stats["bytes_fetched"], 4 * (3 * 32 * 32 * 4))
                self.assertEqual(client.ping_stats()["expert_reqs"], 3)

    def test_cache_budget_and_nvme_reuse(self):
        with workspace_tmp() as directory:
            model_fixture(directory, "F16")
            with live_server(directory) as endpoint, TbWeightClient(endpoint) as client:
                total_per_slot = 2 * 3 * 32 * 32 * 2
                with self.assertRaises(ValueError):
                    PagedExpertBank(client, cache_gb=(total_per_slot - 1) / 1024**3, use_mlx=False)
                bank = PagedExpertBank(client, cache_gb=total_per_slot / 1024**3,
                                       nvme_cache_dir=directory / "nvme", use_mlx=False)
                self.assertEqual((bank.k_slots, bank.allocated_bytes), (1, total_per_slot))
                for expert in [2, 1, 2]:
                    bank.ensure_and_remap(0, [expert])
                self.assertEqual((bank.stats()["nvme_hits"], client.ping_stats()["expert_reqs"]), (1, 2))
                reloaded = PagedExpertBank(client, k_slots=1, nvme_cache_dir=directory / "nvme", use_mlx=False)
                reloaded.ensure_and_remap(0, [2])
                self.assertEqual(reloaded.stats()["nvme_hits"], 1)
                self.assertEqual(client.ping_stats()["expert_reqs"], 2)

    def test_failed_page_in_can_be_retried(self):
        with workspace_tmp() as directory:
            model_fixture(directory, "F32")
            with live_server(directory) as endpoint, TbWeightClient(endpoint) as client:
                bank = PagedExpertBank(client, k_slots=2, use_mlx=False)
                bank.ensure_and_remap(0, [0, 1])
                fetch = client.get_experts_into

                def broken(layer, ids, targets):
                    fetch(layer, ids, targets)
                    raise OSError("failed after a partial slot update")

                client.get_experts_into = broken
                with self.assertRaises(OSError):
                    bank.ensure_and_remap(0, [1, 2])
                state = bank.layers[0]
                self.assertEqual(state.expert_to_slot[:3], [-1, 1, -1])
                client.get_experts_into = fetch
                np.testing.assert_array_equal(bank.ensure_and_remap(0, [1, 2]), [1, 0])

    def test_pinned_batches_serialize_slot_reuse(self):
        with workspace_tmp() as directory:
            model_fixture(directory, "F16")
            with live_server(directory) as endpoint, TbWeightClient(endpoint) as client:
                bank = PagedExpertBank(client, k_slots=1, use_mlx=False)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    with bank.pinned(0, [0]):
                        future = pool.submit(bank.ensure_and_remap, 0, [1])
                        self.assertFalse(future.done())
                        self.assertEqual(bank.layers[0].slot_to_expert, [0])
                    np.testing.assert_array_equal(future.result(timeout=3), [0])
                    self.assertEqual(bank.layers[0].slot_to_expert, [1])

    def check_parity(self, mode):
        with workspace_tmp() as directory:
            stored, weights = model_fixture(directory, mode)
            with live_server(directory) as endpoint, TbWeightClient(endpoint) as client:
                rng = np.random.default_rng(22)
                dtype = np.float16 if mode == "F16" else np.float32
                x = rng.normal(0, .5, (2, 1, 32)).astype(dtype)
                bank = PagedExpertBank(client, k_slots=3, use_mlx=False)
                switch = PagedSwitchGLU(bank, 0)
                for ids in (np.array([[[4, 1]], [[2, 4]]]), np.array([[[0, 1]], [[3, 0]]])):
                    with self.subTest(mode=mode, ids=ids.tolist()):
                        expected = cpu_reference(x, ids, weights)
                        actual = switch(x, ids)
                        np.testing.assert_array_equal(actual.view(np.uint16 if mode == "F16" else np.uint32),
                                                      expected.view(np.uint16 if mode == "F16" else np.uint32))
                        np.testing.assert_array_equal(switch(x, ids), expected)
                if mx is not None:
                    bank = PagedExpertBank(client, k_slots=3, use_mlx=True)
                    switch = PagedSwitchGLU(bank, 0)
                    mx_x = mx.array(x)
                    for ids in (np.array([[[4, 1]], [[2, 4]]]), np.array([[[0, 1]], [[3, 0]]])):
                        ref = mlx_reference(mx_x, mx.array(ids.astype(np.uint32)), stored, mode)
                        bits = np.uint16 if mode == "F16" else np.uint32
                        np.testing.assert_array_equal(np.asarray(switch(mx_x, ids)).view(bits), np.asarray(ref).view(bits))

    def test_parity_dense_float32(self):
        self.check_parity("F32")

    def test_parity_dense_float16(self):
        self.check_parity("F16")

    def test_parity_affine_4(self):
        self.check_parity("affine")

    def test_parity_mxfp4(self):
        self.check_parity("mxfp4")

    def test_parity_mxfp8(self):
        self.check_parity("mxfp8")
