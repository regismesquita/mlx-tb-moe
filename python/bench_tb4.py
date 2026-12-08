#!/usr/bin/env python3
"""Measure TBMOE throughput, Engram RTT and native MLX SwitchGLU parity."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import struct
import subprocess
import time

import numpy as np

from mlx_tb_moe import PagedExpertBank, PagedSwitchGLU, TbWeightClient
from mlx_tb_moe._arrays import dequantize_numpy, mx
from mlx_tb_moe.client import Telemetry

_SERVER = Path(__file__).resolve().parents[1] / "server/target/release/tb-weight-srv"


def generate_synthetic(root, num_experts=8, num_rows=4096, layers=1):
    """Write genuine DeepSeek-sized MXFP4 slab and 4-bit affine Engram layouts."""
    root.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for layer in range(layers):
        fields = {}
        for proj, out, dim in (("w1", 2304, 5120), ("w3", 2304, 5120), ("w2", 5120, 2304)):
            key = f"language_model.layers.{layer}.ffn.experts.{proj}"
            fields[f"{key}.weight"] = ("U32", (num_experts, out, dim // 8), 0x219A1089)
            fields[f"{key}.scales"] = ("U8", (num_experts, out, dim // 32), 119)
        name = f"experts-{layer:05}.safetensors"
        write_fixture(root / name, fields)
        weight_map.update(dict.fromkeys(fields, name))
    fields = {
        "language_model.layers.1.engram.embed.weight": ("U32", (num_rows, 32), 0x01234567),
        "language_model.layers.1.engram.embed.scales": ("BF16", (num_rows, 8), 0x3D80),
        "language_model.layers.1.engram.embed.biases": ("BF16", (num_rows, 8), 0xBB80),
    }
    write_fixture(root / "engram.safetensors", fields)
    weight_map.update(dict.fromkeys(fields, "engram.safetensors"))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def write_fixture(path, fields):
    storage = {"U32": np.dtype("<u4"), "U8": np.dtype("u1"), "BF16": np.dtype("<u2")}
    header = {}
    offset = 0
    for key, (dtype, shape, _) in fields.items():
        end = offset + int(np.prod(shape)) * storage[dtype].itemsize
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(raw)))
        file.write(raw)
        for dtype, shape, fill in fields.values():
            # Write one leading slice repeatedly so generation stays bounded in RAM.
            row = np.full(shape[1:], fill, dtype=storage[dtype])
            for _ in range(shape[0]):
                file.write(memoryview(row).cast("B"))


@contextmanager
def local_server(binary, path):
    with subprocess.Popen([str(binary), "serve", "--model", str(path), "--bind", "127.0.0.1:0"],
                          stderr=subprocess.PIPE, text=True) as server:
        try:
            line = server.stderr.readline().strip()
            if not line.startswith("listening on "):
                raise RuntimeError(f"server startup failed: {line}")
            yield line.removeprefix("listening on ")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def _reference(client, layer, ids, x, switch):
    weight = {}
    state = switch._bank.layers[layer]
    for meta, raw in client.get_experts(layer, ids):
        field = state.descriptors[(meta.proj_id, meta.field_kind)]
        dtype = state.host[(meta.proj_id, meta.field_kind)].dtype
        array = np.frombuffer(raw, dtype=dtype).reshape(field["shape"])
        if switch._bank.use_mlx:
            array = mx.array(array)
            if field["dtype"] == "BF16":
                array = array.view(mx.bfloat16)
        weight[meta.key] = array

    def project(values, expert, proj):
        packed = weight[expert, proj, 0]
        scales = weight.get((expert, proj, 1))
        biases = weight.get((expert, proj, 2))
        spec = switch._specs[proj]
        if spec is not None:
            mode, group, bits = spec
            if switch._bank.use_mlx:
                return mx.quantized_matmul(values, packed, scales, biases, transpose=True,
                                          group_size=group, bits=bits, mode=mode)
            packed = dequantize_numpy(packed, scales, biases, group_size=group, bits=bits, mode=mode)
        return values @ packed.T

    xp = mx if switch._bank.use_mlx else np
    outputs = []
    for expert in ids:
        gate = project(x, expert, 0)
        up = project(x, expert, 1)
        if switch._swiglu_limit is not None:
            limit = switch._swiglu_limit
            gate = xp.minimum(gate, limit)
            up = xp.clip(up, -limit, limit)
        hidden = (gate * mx.sigmoid(gate)) * up if xp is mx else (gate / (1 + np.exp(-gate))) * up
        outputs.append(project(hidden, expert, 2))
    result = xp.stack(outputs, axis=-2)
    if xp is mx:
        mx.eval(result)
    return np.asarray(result)


def benchmark(args, endpoint):
    with TbWeightClient(endpoint, streams=args.streams, verify=args.verify) as client:
        model = client.hello()
        layers = {l["layer_id"]: l for l in model["layers"]}
        layer_id = args.layer if args.layer is not None else next(iter(layers))
        layer = layers[layer_id]
        if args.experts > layer["num_experts"]:
            raise ValueError(f"layer {layer_id} contains {layer['num_experts']} experts")
        ids = tuple(range(args.experts))
        use_mlx = mx is not None and not args.cpu
        bank = PagedExpertBank(client, k_slots=len(ids), use_mlx=use_mlx and not args.no_compute)
        host = bank.layers[layer_id].host
        destinations = {(expert, *key): array[expert:expert + 1]
                        for expert in ids for key, array in host.items()}
        streams = min(args.streams, len(ids))
        groups = [ids[i::streams] for i in range(streams)]

        def load(group):
            return client.get_experts_into(layer_id, group, lambda meta: destinations[meta.key])

        with ThreadPoolExecutor(max_workers=streams) as pool:
            list(pool.map(load, groups))
            timings = []
            for _ in range(args.iterations):
                start = time.perf_counter()
                list(pool.map(load, groups))
                timings.append(time.perf_counter() - start)
        batch_bytes = len(ids) * layer["bytes_per_expert"]
        gbps = batch_bytes * len(timings) / sum(timings) / 1e9
        print(f"GET_EXPERTS  {len(ids)} × {layer['bytes_per_expert'] / 1024**2:.2f} MiB, "
              f"{streams} streams, {gbps:.3f} GB/s ({gbps * 8:.2f} Gbps), "
              f"{sum(timings) * 1000 / len(timings):.3f} ms/layer")

        if model["engram_tables"]:
            table = model["engram_tables"][0]
            rows = np.random.default_rng(42).integers(0, table["num_rows"], (args.engram_iterations + 1, 24))
            buffers = {c["comp_kind"]: bytearray(24 * c["row_bytes"]) for c in table["components"]}
            client.get_engram_into(table["table_id"], rows[0], buffers)
            samples = []
            for batch in rows[1:]:
                start = time.perf_counter()
                client.get_engram_into(table["table_id"], batch, buffers)
                samples.append((time.perf_counter() - start) * 1000)
            p50 = Telemetry.percentile(samples, 0.50)
            p99 = Telemetry.percentile(samples, 0.99)
            print(f"GET_ENGRAM   24 × {table['row_bytes']} B, p50 {p50:.3f} ms, p99 {p99:.3f} ms")

        if not args.no_compute and (use_mlx or args.compute):
            switch = PagedSwitchGLU(bank, layer_id)
            hidden_size = bank.layers[layer_id].descriptors[(2, 0)]["shape"][0]
            x = np.random.default_rng(17).normal(0, 0.02, (1, hidden_size)).astype(np.float32)
            x = mx.array(x) if use_mlx else x
            inds = np.array([ids], dtype=np.uint32)
            start = time.perf_counter()
            result = np.asarray(switch(x, inds))
            cold = time.perf_counter() - start
            start = time.perf_counter()
            hot_result = np.asarray(switch(x, inds))
            hot = time.perf_counter() - start
            reference = _reference(client, layer_id, ids, x, switch)
            diff = np.max(np.abs(result - reference))
            print(f"SwitchGLU    {'MLX' if use_mlx else 'NumPy'}, cold {cold * 1000:.3f} ms, "
                  f"hot {hot * 1000:.3f} ms, max abs diff {float(diff):.9g}")
            np.testing.assert_array_equal(result, hot_result)
            np.testing.assert_allclose(result, reference, rtol=2e-5, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", help="e.g. [fe80::1234%%bridge0]:9555 or 127.0.0.1:9555")
    parser.add_argument("--generate-synthetic", type=Path, metavar="DIR")
    parser.add_argument("--local", type=Path, metavar="MODEL", help="start a local release server for MODEL")
    parser.add_argument("--server-bin", type=Path, default=_SERVER)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--experts", type=int, default=6)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--engram-iterations", type=int, default=50)
    parser.add_argument("--synthetic-experts", type=int, default=8)
    parser.add_argument("--synthetic-rows", type=int, default=4096)
    parser.add_argument("--synthetic-layers", type=int, default=1)
    parser.add_argument("--verify", action="store_true", help="enable BLAKE3 frame trailers")
    parser.add_argument("--cpu", action="store_true", help="force NumPy even if MLX is installed")
    compute = parser.add_mutually_exclusive_group()
    compute.add_argument("--compute", action="store_true", help="also measure NumPy SwitchGLU when MLX is unavailable")
    compute.add_argument("--no-compute", action="store_true")
    args = parser.parse_args()
    for field in ("experts", "streams", "iterations", "engram_iterations", "synthetic_experts",
                  "synthetic_rows", "synthetic_layers"):
        if getattr(args, field) < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.endpoint and args.local:
        parser.error("--endpoint and --local are mutually exclusive")
    if args.generate_synthetic:
        generate_synthetic(args.generate_synthetic, args.synthetic_experts, args.synthetic_rows, args.synthetic_layers)
        print(f"Generated {args.generate_synthetic}", flush=True)
        if args.local is None and args.endpoint is None:
            return
    endpoint = local_server(args.server_bin, args.local) if args.local else nullcontext(args.endpoint or "127.0.0.1:9555")
    with endpoint as address:
        benchmark(args, address)


if __name__ == "__main__":
    main()
