import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from mlx_tb_moe import TbWeightClient
from mlx_tb_moe import protocol as p
from mlx_tb_moe._blake3 import Blake3

_ROOT = Path(__file__).resolve().parents[2]
_BINARY = _ROOT / "server/target/release/tb-weight-srv"


@contextlib.contextmanager
def workspace_tmp():
    with tempfile.TemporaryDirectory(prefix=".test-", dir=_ROOT) as temp:
        yield Path(temp)


def save_safe(path, tensors):
    header = {}
    chunks = []
    end = 0
    for name, (dtype, arr) in tensors.items():
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [end, end + len(data)]}
        end += len(data)
        chunks.append(data)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(chunks))


def safe_shards(root, assignments):
    mapping = {}
    for i, tensors in enumerate(assignments):
        name = f"model-{i + 1:05}-of-{len(assignments):05}.safetensors"
        save_safe(root / name, tensors)
        mapping.update(dict.fromkeys(tensors, name))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


def ggstr(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def save_gguf(path, tensors, alignment=32):
    meta = ggstr("general.alignment") + struct.pack("<II", 4, alignment)
    nested = ggstr("test.array") + struct.pack("<IIQIQ", 9, 9, 1, 8, 2) + ggstr("a") + ggstr("b")
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2) + meta + nested)
    data = bytearray()
    for name, dtype, shape, contents in tensors:
        data.extend(bytes(-len(data) % alignment))
        header.extend(ggstr(name) + struct.pack("<I", len(shape)))
        header.extend(struct.pack(f"<{len(shape)}QIQ", *reversed(shape), dtype, len(data)))
        data.extend(contents)
    path.write_bytes(header + bytes(-len(header) % alignment) + data)


@contextlib.contextmanager
def live_server(model, *, bind="127.0.0.1:0", pread=False):
    args = [str(_BINARY), "serve", "--model", str(model), "--bind", bind]
    if pread:
        args.append("--pread")
    with subprocess.Popen(args, stderr=subprocess.PIPE, text=True) as process:
        try:
            startup = process.stderr.readline()
            if not startup.startswith("listening on "):
                raise RuntimeError(startup + process.stderr.read())
            yield startup.strip().removeprefix("listening on ")
        finally:
            process.terminate()
            try:
                status = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
            if status:
                raise RuntimeError(process.stderr.read())


class ProtocolRoundtripTests(unittest.TestCase):
    def test_wire_header_and_blake3_vectors(self):
        raw = b"TBMO\x01\x03\x05\x00\x01\x02\x03\x04\x05\x06\x07\x08\x40" + bytes(7)
        header = p.Header(3, 5, 0x0807060504030201, 64)
        self.assertEqual(header.encode(), raw)
        self.assertEqual(p.Header.decode(raw), header)
        with self.assertRaises(p.ProtocolError):
            p.Header.decode(b"bad!" + raw[4:])
        self.assertEqual(Blake3().digest().hex(),
                         "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")
        hasher = Blake3()
        for value in (b"a", b"b", b"c"):
            hasher.update(value)
        self.assertEqual(hasher.digest().hex(),
                         "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85")

    def check_model(self, endpoint, format, nbytes, expected, engram):
        with TbWeightClient(endpoint, streams=3, verify=True) as client:
            manifest = client.hello()
            self.assertEqual(manifest["format"], format)
            self.assertEqual(len(manifest["shards"]), 2)
            fields = manifest["layers"][0]["tensors"]
            self.assertEqual([f["proj_id"] for f in fields], [0, 1, 2])
            self.assertEqual([f["dtype_id"] for f in fields], [0 if format == "safetensors" else 7] * 3)
            ids = [2, 0]
            backing = np.full((2, 3, nbytes + 2), 255, dtype=np.uint8)
            destinations = {(expert, proj, 0): backing[i, proj, 1:-1]
                            for i, expert in enumerate(ids) for proj in range(3)}
            slabs = client.get_experts_into(2, ids, destinations)
            self.assertEqual(len(slabs), 6)
            for i, (meta, data) in enumerate(slabs):
                self.assertIs(data, destinations[meta.key])
                self.assertEqual(meta.offset_in_data, i * p.align64(nbytes))
                self.assertEqual(bytes(data), expected(meta.expert_id, meta.proj_id))
            np.testing.assert_array_equal(backing[..., [0, -1]], 255)
            self.assertEqual(len(client.get_experts(2, [1], proj_mask=4)), 1)
            self.assertEqual(client.get_experts(2, []), [])
            buf = np.empty((1, 3, 2), dtype=np.uint8)
            values = client.get_engram_into(0, [3, 1, 3], {0: buf})
            self.assertIs(values[0], buf)
            np.testing.assert_array_equal(buf, engram[[3, 1, 3]].reshape(1, 3, 2))
            self.assertEqual(bytes(client.get_engram(0, [3, 1, 3], dedupe=True)[0]), engram[[3, 1]].tobytes())
            self.assertEqual(bytes(client.get_engram(0, [])[0]), b"")
            key = next(t["key_id"] for t in manifest["tensors"] if t["key"] == "other.tensor")
            self.assertEqual(client.get_slabs([(key, 1, 2), (key, 0, 1), (key, 4, 0)]), [b"\x02\x03", b"\x01", b""])
            slab_destination = bytearray(4)
            self.assertIs(client.get_slabs_into([(key, 0, 4)], [slab_destination])[0], slab_destination)
            self.assertEqual(slab_destination, b"\x01\x02\x03\x04")
            self.assertTrue(client.prefetch_experts(2, ids, ack=True))
            self.assertIsNone(client.prefetch_engram(0, [3]))
            self.assertEqual(client.ping_stats()["prefetch_reqs"], 2)

            calls = [
                (p.Status.ERR_NOT_FOUND, lambda: client.get_experts(9, [0])),
                (p.Status.ERR_OUT_OF_RANGE, lambda: client.get_experts(2, [3])),
                (p.Status.ERR_OUT_OF_RANGE, lambda: client.get_engram(0, [4])),
                (p.Status.ERR_NOT_FOUND, lambda: client.get_slabs([(999, 0, 1)])),
                (p.Status.ERR_OUT_OF_RANGE, lambda: client.get_slabs([(key, 4, 1)])),
                (p.Status.ERR_BAD_REQUEST, lambda: client.get_experts(2, [0], proj_mask=0)),
                (p.Status.ERR_NOT_FOUND, lambda: client.prefetch_engram(33, [0], ack=True)),
            ]
            for expected_status, call in calls:
                with self.assertRaises(p.RemoteError) as caught:
                    call()
                self.assertEqual(caught.exception.status, expected_status)
            with self.assertRaises(ValueError):
                client.get_slabs_into([(key, 0, 4)], [bytes(4)])
            # A local destination failure must evict the partially drained connection.
            self.assertEqual(client.get_slabs([(key, 0, 4)]), [slab_destination])
            with ThreadPoolExecutor(max_workers=3) as executor:
                self.assertEqual(list(executor.map(lambda i: bytes(client.get_slabs([(key, i, 1)])[0]),
                                                   range(3))), [b"\x01", b"\x02", b"\x03"])
            with socket.create_connection(client.endpoint, timeout=2) as raw:
                frame = p.encode_frame(p.Opcode.PING, p.HAS_BLAKE3, 99)
                raw.sendall(frame[:-1] + bytes([frame[-1] ^ 1]))
                header = bytearray(p.HEADER.size)
                p.recv_exact(raw, header)
                h = p.Header.decode(header)
                self.assertEqual((h.flags, h.req_id), (p.HAS_BLAKE3 | p.ERROR_RESP, 99))
                status = bytearray(h.payload_len)
                p.recv_exact(raw, status)
                self.assertEqual(p.U32.unpack(status)[0], p.Status.ERR_CHECKSUM)
            self.assertGreater(client.telemetry.snapshot()["bytes_fetched"], 0)

    def test_multi_shard_safetensors_ipv4(self):
        weights = np.arange(600, dtype=np.uint16).astype(np.uint8).reshape(3, 2, 100)
        table = np.arange(8, dtype=np.uint8).reshape(4, 2)
        with workspace_tmp() as root:
            a = {"language_model.layers.2.ffn.experts.w1.weight": ("U8", weights),
                 "other.tensor": ("I32", np.array([0x04030201], dtype="<i4"))}
            b = {"model.layers.2.mlp.switch_mlp.up_proj.weight": ("U8", weights + 1),
                 "model.layers.2.mlp.experts.down_proj.weight": ("U8", weights + 2),
                 "language_model.layers.1.engram.embed.weight": ("U8", table)}
            safe_shards(root, [a, b])
            with live_server(root) as endpoint:
                self.check_model(endpoint, "safetensors", 200, lambda e, proj: (weights[e] + proj).tobytes(), table)

    def test_multi_shard_gguf_ipv6(self):
        table = np.arange(8, dtype=np.uint8).reshape(4, 2)
        with workspace_tmp() as root:
            save_gguf(root / "model-00001-of-00002.gguf", [
                ("blk.2.ffn_gate_exps.weight", 39, (3, 1, 32), b"".join(bytes([e]) * 17 for e in range(3))),
                ("other.tensor", 26, (1,), b"\x01\x02\x03\x04"),
            ], alignment=64)
            save_gguf(root / "model-00002-of-00002.gguf", [
                ("blk.2.ffn_up_exps.weight", 39, (3, 1, 32), b"".join(bytes([e + 1]) * 17 for e in range(3))),
                ("blk.2.ffn_down_exps.weight", 39, (3, 1, 32), b"".join(bytes([e + 2]) * 17 for e in range(3))),
                ("per_layer_token_embd.weight", 24, (4, 2), table.tobytes()),
            ])
            with live_server(root / "model-00002-of-00002.gguf", bind="[::1]:0", pread=True) as endpoint:
                self.check_model(endpoint, "gguf", 17, lambda e, proj: bytes([e + proj]) * 17, table)


if __name__ == "__main__":
    unittest.main()
