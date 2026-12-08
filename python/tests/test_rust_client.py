"""Live native TBMOE protocol, replacement policies, and kernel parity."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Barrier, Event
import time
import unittest
from unittest.mock import patch

import numpy as np

from mlx_tb_moe import (PagedSwitchGLU, RemoteExpertOffloadPlan, RustPagedExpertBank,
                        RustTbWeightClient, open_tb_client)
from mlx_tb_moe import protocol as p
from mlx_tb_moe._arrays import mx
from test_cache_and_switch_glu import cpu_reference, mlx_reference, model_fixture
from test_protocol_roundtrip import live_server, safe_shards, workspace_tmp


class RustClientTests(unittest.TestCase):
    def check_roundtrip(self, bind):
        weights = np.arange(60, dtype=np.uint8).reshape(6, 2, 5)
        rows = np.arange(18, dtype=np.uint8).reshape(6, 3)
        with workspace_tmp() as root:
            safe_shards(root, [{
                "language_model.layers.2.mlp.switch_mlp.gate_proj.weight": ("U8", weights),
                "language_model.layers.2.mlp.switch_mlp.up_proj.weight": ("U8", weights + 2),
                "language_model.layers.1.engram.embed.weight": ("U8", rows),
            }])
            with live_server(root, bind=bind) as endpoint, RustTbWeightClient(
                    endpoint, streams=3, verify=True) as client:
                manifest = client.hello()
                self.assertEqual(client.hello(refresh=True), manifest)
                self.assertEqual(len(client.get_shard_headers()), 1)
                ids = [5, 0, 3]
                backing = np.full((3, 2, 12), 255, dtype=np.uint8)
                views = {(expert, proj, 0): backing[i, proj, 1:-1]
                         for i, expert in enumerate(ids) for proj in range(2)}
                slabs = client.get_experts_into(2, ids, views)
                self.assertEqual([meta.offset_in_data for meta, _ in slabs], list(range(0, 384, 64)))
                for meta, dst in slabs:
                    self.assertIs(dst, views[meta.key])
                    self.assertEqual(bytes(dst), (weights[meta.expert_id] + 2 * meta.proj_id).tobytes())
                np.testing.assert_array_equal(backing[..., [0, -1]], 255)
                self.assertGreaterEqual(client.ping_stats()["expert_reqs"], 3)
                self.assertEqual(client.get_experts(2, []), [])
                self.assertEqual(len(client.get_experts(2, [0], proj_mask=2)), 1)
                self.assertEqual(bytes(client.get_experts(2, [1, 1], proj_mask=1)[1][1]),
                                 weights[1].tobytes())
                aliased = {(1, 0, 0): bytearray(10)}
                self.assertIs(client.get_experts_into(2, [1, 1], aliased, 1)[1][1], aliased[1, 0, 0])

                comp = bytearray(9)
                self.assertIs(client.get_engram_into(0, [4, 1, 4], {0: comp})[0], comp)
                self.assertEqual(bytes(comp), rows[[4, 1, 4]].tobytes())
                self.assertEqual(bytes(client.get_engram(0, [4, 4, 1], dedupe=True)[0]),
                                 rows[[4, 1]].tobytes())
                self.assertEqual(client.get_engram(0, []), {0: b""})
                key = manifest["layers"][0]["tensors"][0]["key_id"]
                result = client.get_slabs_into([(key, 1, 3), (key, 60, 0)],
                                               lambda item: bytearray(item.nbytes))
                self.assertEqual(result, [b"\x01\x02\x03", b""])

                self.assertTrue(client.prefetch_experts(2, ids, ack=True))
                client.submit_prefetch(client.prefetch_engram, 0, [0, 4]).result(timeout=3)
                fetch = client.submit_prefetch(lambda: client.get_engram(0, [2]))
                self.assertEqual(fetch.result(timeout=3), {0: rows[2].tobytes()})
                deadline = time.monotonic() + 3
                while client.ping_stats()["prefetch_reqs"] < 2:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.005)

                failures = {
                    p.Status.ERR_NOT_FOUND: lambda: client.get_experts(50, [0]),
                    p.Status.ERR_OUT_OF_RANGE: lambda: client.get_engram(0, [6]),
                    p.Status.ERR_BAD_REQUEST: lambda: client.get_experts(2, [0], proj_mask=0),
                }
                for status, call in failures.items():
                    with self.assertRaises(p.RemoteError) as error:
                        call()
                    self.assertEqual(error.exception.status, status)
                with self.assertRaises(ValueError):
                    client.get_slabs_into([(key, 0, 3)], [bytearray(2)])
                self.assertEqual(client.get_slabs([(key, 2, 2)]), [b"\x02\x03"])
                telemetry = client.telemetry.snapshot()
                self.assertGreater(telemetry["wire_gbps"], 0)
                self.assertGreater(telemetry["engram_rtt_ms"], 0)

    def test_roundtrip_ipv4(self):
        self.check_roundtrip("127.0.0.1:0")

    def test_roundtrip_ipv6(self):
        self.check_roundtrip("[::1]:0")

    def test_zipf_and_outlier_trace(self):
        weights = np.arange(128, dtype=np.uint8).reshape(64, 1, 2)
        with workspace_tmp() as root:
            safe_shards(root, [{"model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U8", weights)}])
            with live_server(root) as endpoint, RustTbWeightClient(endpoint) as client:
                hit_rates = {}
                hot = [0, 0, 1, 2, 0, 1, 3, 0, 1, 2, 4, 5]
                trace = hot * 10 + list(range(6, 54)) + [0, 1, 2, 3, 4, 5]
                for policy in ("lru", "lfu", "slru"):
                    with RustPagedExpertBank(client, k_slots=8, policy=policy, use_mlx=False) as bank:
                        for expert in trace:
                            with bank.pinned_batch(0, [expert]) as slots:
                                np.testing.assert_array_equal(bank.layers[0].host[0, 0][slots[0]],
                                                              weights[expert])
                        stats = bank.stats()
                        self.assertEqual(stats["hits"] + stats["misses"], len(trace))
                        self.assertGreater(stats["evictions"], 0)
                        hit_rates[policy] = stats["hit_rate"]
                self.assertGreater(hit_rates["lfu"], hit_rates["lru"])
                self.assertGreater(hit_rates["slru"], hit_rates["lru"])

    def test_active_batch_pins_and_nvme_spill(self):
        with workspace_tmp() as root:
            _, weights = model_fixture(root, "F16")
            with live_server(root) as endpoint, RustTbWeightClient(endpoint) as client:
                options = dict(k_slots=2, use_mlx=False, nvme_cache_dir=root / "nvme")
                with RustPagedExpertBank(client, **options) as bank:
                    state = bank.layers[0]
                    before = state.host[0, 0].ctypes.data
                    with bank.pinned_batch(0, [[1, 2, 1]]) as slots:
                        self.assertEqual(slots.tolist(), [[0, 1, 0]])
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            retry = pool.submit(bank.ensure_and_remap, 0, [2, 3])
                            with self.assertRaisesRegex(p.ProtocolError, "unpinned"):
                                retry.result(timeout=3)
                        np.testing.assert_array_equal(state.host[0, 0][slots[0, 0]], weights[0][1])
                    coactive = bank.ensure_and_remap(0, [2, 3])
                    self.assertEqual(coactive.tolist(), [1, 0])
                    bank.flush_nvme()
                    bank.ensure_and_remap(0, [1])
                    stats = bank.stats()
                    self.assertEqual((stats["nvme_hits"], stats["fetch_calls"], stats["evictions"]),
                                     (1, 2, 2))
                    self.assertEqual(before, state.host[0, 0].ctypes.data)
                    bank.prefetch_next(1, [1, 2])
                    self.assertEqual(bank.stats()["prefetch_enqueued"], 1)
                    bank.ensure_and_remap(1, [4])
                before = client.ping_stats()["expert_reqs"]
                with RustPagedExpertBank(client, **options) as bank:
                    bank.ensure_and_remap(0, [1, 2])
                    bank.ensure_and_remap(1, [4])
                    self.assertEqual(bank.stats()["nvme_hits"], 3)
                    self.assertEqual(client.ping_stats()["expert_reqs"], before)

    def test_split_fetch_releases_pins_after_callback_failure(self):
        def interrupted(victims):
            self.assertEqual(victims, [0])
            np.testing.assert_array_equal(bank.layers[0].host[0, 0][0], weights[0][0])
            raise RuntimeError("interrupted reader flush")

        with workspace_tmp() as root:
            _, weights = model_fixture(root, "F16")
            with live_server(root) as endpoint, RustTbWeightClient(endpoint) as client:
                with RustPagedExpertBank(client, k_slots=2, use_mlx=False) as bank:
                    bank.ensure_and_remap(0, [0, 1])
                    with bank.pinned(0, [1, 1], before_overwrite=interrupted) as slots:
                        self.assertEqual(slots.tolist(), [1, 1])
                    with self.assertRaisesRegex(RuntimeError, "interrupted reader flush"):
                        with bank.pinned(0, [1, 2], before_overwrite=interrupted):
                            self.fail("failed callback yielded slots")
                    with bank.pinned(0, [3, 4], before_overwrite=lambda _: None) as slots:
                        self.assertEqual(slots.tolist(), [0, 1])

    def test_split_fetch_serializes_inflight_reservations(self):
        planning, resume, second_started = Event(), Event(), Event()

        def wait_for_second(victims):
            self.assertEqual(victims, [0])
            planning.set()
            self.assertTrue(resume.wait(3))

        def read(callback):
            with bank.pinned(0, [2], before_overwrite=callback) as slots:
                np.testing.assert_array_equal(bank.layers[0].host[0, 0][slots[0]], weights[0][2])

        def second_read():
            second_started.set()
            read(lambda _: self.fail("the second reader should hit the page"))

        with workspace_tmp() as root:
            _, weights = model_fixture(root, "F16")
            with live_server(root) as endpoint, RustTbWeightClient(endpoint) as client:
                with RustPagedExpertBank(client, k_slots=1, use_mlx=False) as bank:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        first = pool.submit(read, wait_for_second)
                        self.assertTrue(planning.wait(3))
                        second = pool.submit(second_read)
                        try:
                            self.assertTrue(second_started.wait(3))
                            self.assertFalse(second.done())
                        finally:
                            resume.set()
                        first.result(timeout=3)
                        second.result(timeout=3)
                    self.assertEqual(bank.stats()["fetch_calls"], 1)

    def check_parity(self, mode):
        with workspace_tmp() as root:
            stored, weights = model_fixture(root, mode)
            with live_server(root) as endpoint, RustTbWeightClient(endpoint, verify=True) as client:
                x = np.random.default_rng(42).standard_normal((2, 1, 32), dtype=np.float32)
                batches = [np.array([[[4, 1]], [[2, 4]]], dtype=np.uint32),
                           np.array([[[0, 1]], [[3, 0]]], dtype=np.uint32)]
                for use_mlx in (False, True) if mx is not None else (False,):
                    with RustPagedExpertBank(client, k_slots=3, use_mlx=use_mlx) as bank:
                        switch = PagedSwitchGLU(bank, 0)
                        for ids in batches:
                            if use_mlx:
                                inputs, routes = mx.array(x), mx.array(ids)
                                expected = np.asarray(mlx_reference(inputs, routes, stored, mode))
                            else:
                                inputs, routes = x, ids
                                expected = cpu_reference(x, ids, weights)
                            actual = np.asarray(switch(inputs, routes))
                            self.assertEqual(float(np.max(np.abs(actual - expected))), 0.0)
                            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_affine_4_mlx_and_numpy_exact_parity(self):
        self.check_parity("affine")

    def test_mxfp4_mlx_and_numpy_exact_parity(self):
        self.check_parity("mxfp4")

    def test_native_nvme_partitions_slab_and_expert_batches(self):
        key = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        weights = np.arange(48, dtype=np.uint8).reshape(6, 2, 4)
        with workspace_tmp() as root:
            safe_shards(root, [{key: ("U8", weights), key.replace("gate_proj", "up_proj"):
                                ("U8", weights + 50)}])
            cache = root / "nvme"
            options = dict(streams=1, verify=True, nvme_cache_dir=cache, nvme_max_bytes=1024,
                           nvme_max_entry_bytes=20)
            with live_server(root) as endpoint, RustTbWeightClient(endpoint, **options) as client:
                ranges = [(0, 0, 4), (0, 12, 4)]
                self.assertEqual(client.get_slabs(ranges[:1]), [bytes(range(4))])
                client.flush_nvme()
                self.assertEqual(client.stats()["nvme_used_bytes"], 4)
                self.assertEqual(len(list((cache / "default").glob("*.slab"))), 1)

                checkpoint = client.hello()["checkpoint_id"][:16]
                self.assertEqual(client.stats()["nvme_used_bytes"], 0)
                self.assertEqual(list((cache / "default").glob("*.slab")), [])
                self.assertEqual(client.get_slabs(ranges[:1]), [bytes(range(4))])
                client.flush_nvme()
                wire = client.stats()
                self.assertEqual(client.get_slabs(ranges), [bytes(range(4)), bytes(range(12, 16))])
                mixed = client.stats()
                self.assertEqual(mixed["bytes_fetched"] - wire["bytes_fetched"], 4)
                self.assertEqual(mixed["fetch_calls"] - wire["fetch_calls"], 1)
                self.assertEqual(mixed["nvme_hits"] - wire["nvme_hits"], 1)
                self.assertEqual(mixed["nvme_misses"] - wire["nvme_misses"], 1)
                client.flush_nvme()
                self.assertEqual(len(list((cache / checkpoint).glob("*.slab"))), 2)
                wire = client.stats()
                for _ in range(2):
                    self.assertEqual(client.get_slabs([(0, 0, 21)]), [bytes(range(21))])
                    client.flush_nvme()
                self.assertEqual(client.stats()["fetch_calls"] - wire["fetch_calls"], 2)
                self.assertEqual(client.stats()["nvme_used_bytes"], 8)

                def experts(ids, mask=0xFFFF):
                    return [bytes(dst) for _, dst in client.get_experts(0, ids, proj_mask=mask)]

                def reference(ids):
                    return [(weights[i] + delta).tobytes() for i in ids for delta in (0, 50)]

                self.assertEqual(experts([2]), reference([2]))
                client.flush_nvme()
                requests = client.ping_stats()["expert_reqs"]
                wire = client.stats()
                self.assertEqual(experts([3, 2, 2]), reference([3, 2, 2]))
                client.flush_nvme()
                mixed = client.stats()
                self.assertEqual(mixed["bytes_fetched"] - wire["bytes_fetched"], 16)
                self.assertEqual(mixed["fetched_experts"] - wire["fetched_experts"], 1)
                self.assertEqual(mixed["nvme_hits"] - wire["nvme_hits"], 2)
                self.assertEqual(experts([2, 3]), reference([2, 3]))
                self.assertEqual(client.ping_stats()["expert_reqs"], requests + 1)
                self.assertEqual(experts([2], mask=2), [(weights[2] + 50).tobytes()])
                self.assertEqual(client.ping_stats()["expert_reqs"], requests + 2)

            with live_server(root) as endpoint, RustTbWeightClient(endpoint, **options) as reopened:
                # HELLO loads the persisted namespace before any range or expert is read.
                self.assertEqual(reopened.hello()["checkpoint_id"][:16], checkpoint)
                self.assertEqual(reopened.stats()["nvme_used_bytes"], 48)
                self.assertEqual(reopened.get_slabs(ranges), [bytes(range(4)), bytes(range(12, 16))])
                self.assertEqual(reopened.stats()["fetch_calls"], 0)

    def test_open_tb_client_configures_nvme_from_environment(self):
        key = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        with workspace_tmp() as root:
            safe_shards(root, [{key: ("U8", np.arange(8, dtype=np.uint8).reshape(2, 2, 2))}])
            with live_server(root) as endpoint:
                for directory, gb, expected in (("", "ignored", {}), ("default-cap", None, {
                        "nvme_cache_dir": str(root / "default-cap"), "nvme_max_bytes": 64 * 1024**3}),
                        ("explicit-cap", "2", {
                            "nvme_cache_dir": str(root / "explicit-cap"), "nvme_max_bytes": 2 * 1024**3})):
                    env = {"OMLX_TB4_CLIENT": "rust", "OMLX_TB4_NVME_CACHE_DIR":
                           str(root / directory) if directory else ""}
                    if gb is not None:
                        env["OMLX_TB4_NVME_MAX_GB"] = gb
                    with self.subTest(directory=directory), patch.dict(os.environ, env, clear=True), \
                            patch("mlx_tb_moe.rust_client.RustTbWeightClient", wraps=RustTbWeightClient) as init, \
                            open_tb_client(endpoint, streams=1) as client:
                        init.assert_called_once_with(endpoint, streams=1, timeout=30.0, verify=False, **expected)
                        plan = RemoteExpertOffloadPlan(client)
                        slab = plan.slab(key, 1)
                        self.assertEqual(plan.read(slab), bytes(range(4, 8)))
                        client.flush_nvme()
                        self.assertEqual(plan.read(slab), bytes(range(4, 8)))
                        self.assertEqual(client.stats()["fetch_calls"], 1 if directory else 2)
                        self.assertEqual(client.stats()["nvme_hits"], int(bool(directory)))

    def test_omlx_nvme_24_thread_reads_and_bounded_eviction(self):
        key = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        weights = np.random.default_rng(42).integers(0, 256, size=(72, 32, 128), dtype=np.uint8)
        cap = 24 * weights[0].nbytes
        with workspace_tmp() as root:
            safe_shards(root, [{key: ("U8", weights)}])
            cache = root / "nvme"
            with live_server(root, pread=True) as endpoint, RustTbWeightClient(
                    endpoint, streams=24, verify=True, nvme_cache_dir=cache,
                    nvme_max_bytes=cap) as client, ThreadPoolExecutor(max_workers=24) as pool:
                plan = RemoteExpertOffloadPlan(client)
                checkpoint = client.hello()["checkpoint_id"][:16]
                barrier = Barrier(24, timeout=10)

                def worker(expert):
                    slab = plan.slab(key, expert)
                    backing = bytearray(slab.nbytes + 2)
                    backing[0] = backing[-1] = 0xff
                    dst = memoryview(backing)[1:-1]
                    barrier.wait()
                    self.assertEqual(plan.read_into(slab, dst), slab.nbytes)
                    self.assertEqual(bytes(dst), weights[expert].tobytes())
                    self.assertEqual((backing[0], backing[-1]), (0xff, 0xff))

                def run_batch(experts):
                    list(pool.map(worker, experts, timeout=20))
                    client.flush_nvme()
                    on_disk = sum(p.stat().st_size for p in (cache / checkpoint).glob("*.slab"))
                    self.assertLessEqual(on_disk, cap)
                    self.assertEqual(on_disk, client.stats()["nvme_used_bytes"])

                def warm(experts):
                    before = client.telemetry.snapshot()
                    served = client.ping_stats()["bytes_served"]
                    for _ in range(3):
                        run_batch(experts)
                    after = client.stats()
                    self.assertEqual(after["fetch_calls"], before["fetch_calls"])
                    self.assertEqual(after["nvme_misses"], before["nvme_misses"])
                    self.assertEqual(after["nvme_hits"] - before["nvme_hits"], 3 * 24)
                    self.assertEqual(after["nvme_bytes_read"] - before["nvme_bytes_read"], 3 * cap)
                    self.assertEqual(client.ping_stats()["bytes_served"], served)

                run_batch(range(24))
                self.assertEqual(client.stats()["fetch_calls"], 24)
                warm(range(24))
                run_batch([*range(12), *range(24, 36)])
                run_batch(range(48, 72))
                self.assertGreater(client.stats()["nvme_evictions"], 0)
                self.assertEqual(client.stats()["nvme_used_bytes"], cap)
                warm(range(48, 72))

    def test_omlx_adapters_24_thread_concurrency_and_backend_selection(self):
        from concurrent.futures import ThreadPoolExecutor
        import os
        from unittest.mock import patch
        from mlx_tb_moe import RemoteExpertOffloadPlan, RemoteTensorFile, TbWeightClient, open_tb_client
        from test_engram_and_omlx import _EXPERT_KEY, _KEY, table_fixture

        with workspace_tmp() as root:
            packed, scales, biases, _, expert_weight = table_fixture(root)
            with live_server(root) as endpoint:
                with patch.dict(os.environ, {"OMLX_TB4_CLIENT": "python"}):
                    with open_tb_client(endpoint, streams=4) as py_client:
                        self.assertIsInstance(py_client, TbWeightClient)
                        self.assertIn("bytes_fetched", py_client.stats())
                with patch.dict(os.environ, {"OMLX_TB4_CLIENT": "rust", "TBMOE_CLIENT_LIB": "/nonexistent/libtbmoe.dylib"}):
                    with self.assertLogs("mlx_tb_moe.omlx_adapter", level="WARNING") as logs:
                        with open_tb_client(endpoint, streams=4) as fb_client:
                            self.assertIsInstance(fb_client, TbWeightClient)
                    self.assertIn("falling back to Python TbWeightClient", logs.output[0])
                with patch.dict(os.environ, {"OMLX_TB4_CLIENT": "rust"}):
                    with open_tb_client(endpoint, streams=8) as client:
                        self.assertIsInstance(client, RustTbWeightClient)
                        self.assertEqual(len(client.get_shard_headers()), 2)
                        plan = RemoteExpertOffloadPlan(client)
                        tf = RemoteTensorFile(client)

                        def worker(idx):
                            exp = idx % 3
                            slab = plan.slab(_EXPERT_KEY, exp)
                            buf = np.empty(slab.shape, dtype=np.float32)
                            self.assertEqual(plan.read_into(slab, buf), slab.nbytes)
                            np.testing.assert_array_equal(buf, expert_weight[exp])
                            rows = np.array([idx % 60, (idx * 7 + 3) % 60], dtype=np.int64)
                            w_arr, w_dt = tf.read(_KEY + ".weight", rows=rows)
                            self.assertEqual(w_dt, "U32")
                            np.testing.assert_array_equal(w_arr, packed[rows])
                            if idx % 4 == 0:
                                full_s, s_dt = tf.read(_KEY + ".scales", rows=None, metal_backed=False)
                                self.assertEqual(s_dt, "BF16")
                                np.testing.assert_array_equal(full_s, scales)
                            if idx % 3 == 0:
                                tf.advise_rows(_KEY + ".biases", rows)
                                plan.prefetch_experts(0, [exp])
                            return idx

                        with ThreadPoolExecutor(max_workers=24) as pool:
                            done = list(pool.map(worker, range(96)))
                        self.assertEqual(done, list(range(96)))
                        s = client.stats()
                        self.assertGreater(s["bytes_fetched"], 0)
                        self.assertGreater(client.ping_stats()["engram_reqs"], 0)


if __name__ == "__main__":
    unittest.main()
