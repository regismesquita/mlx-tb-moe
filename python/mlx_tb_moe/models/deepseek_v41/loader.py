# SPDX-License-Identifier: Apache-2.0
"""Load standalone DeepSeek-V4.1-Flash text and DSpark checkpoints.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

import codecs
from contextlib import ExitStack
import fcntl
import json
from math import prod
import os
from pathlib import Path
import struct
import sys

import mlx.core as mx
import numpy as np

from mlx_tb_moe import NgramHash, RemoteEngramTable, RustPagedExpertBank, RustTbWeightClient
from mlx_tb_moe._arrays import allocate, layout
from mlx_tb_moe.protocol import Dtype, writable_bytes

from .attention import CSA2Attention, Compressor, Indexer
from .config import DeepSeekV41Config
from .dspark import ConfidenceHead, DSparkAttention, DSparkBlock, DSparkHead, MarkovHead
from .engram import (EngramLayer, LocalAffineEngramTable, _ByteLevelBPE, _CHAR_TO_BYTE,
                     build_compressed_token_map)
from .model import Block, DeepSeekV41Model
from .moe import Gate, LocalSlruExpertBank, MoELayer, PagedRoutedExperts, ResidentRoutedExperts, SharedExpert
from .quant import MXLinear, MXSwitchLinear, RMSNorm


_READ_CHUNK = 64 * 1024**2
_PREFIX = "language_model."
_PROJECTIONS = ("w1", "w3", "w2")


def _tokenizer_file(path):
    path = Path(path).expanduser()
    return path / "tokenizer.json" if path.is_dir() else path


class StandaloneTokenizer:
    """ByteLevel BPE tokenizer for the text checkpoint."""

    def __init__(self, path, *, use_tokenizers=True):
        self.path = _tokenizer_file(path)
        backend = None
        if use_tokenizers:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                pass
            else:
                backend = Tokenizer.from_file(str(self.path))
        self.backend_tokenizer = backend if backend is not None else _ByteLevelBPE(self.path)
        self._native = backend is not None

    def encode(self, text):
        result = self.backend_tokenizer.encode(text)
        return result.ids if self._native else result

    def decode(self, ids, *, skip_special_tokens=True):
        return self.backend_tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def decode_stream(self, ids, *, skip_special_tokens=True):
        """Decode partial UTF-8 bytes across consecutive token boundaries."""
        backend = self.backend_tokenizer
        if self._native:
            if type(backend.decoder).__name__ != "ByteLevel":
                raise ValueError("streaming text requires a ByteLevel decoder")
            special = {i for i, t in backend.get_added_tokens_decoder().items() if t.special}
        utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for idx in ids:
            if self._native:
                if skip_special_tokens and idx in special:
                    continue
                token = backend.id_to_token(idx)
                try:
                    data = bytes(_CHAR_TO_BYTE[c] for c in token)
                except KeyError:
                    data = token.encode("utf-8")
            else:
                data = backend.decode_bytes([idx], skip_special_tokens=skip_special_tokens)
            part = utf8.decode(data)
            if part:
                yield part
        tail = utf8.decode(b"", final=True)
        if tail:
            yield tail


class _LocalCheckpoint:
    def __init__(self, root):
        self.tensors, self._files = {}, {}
        try:
            self._open(root)
        except BaseException:
            self.close()
            raise

    def _open(self, root):
        index = root / "model.safetensors.index.json"
        mapping = json.loads(index.read_text())["weight_map"] if index.is_file() else None
        paths = (sorted({root / name for name in mapping.values() if (root / name).is_file()})
                 if mapping is not None else sorted(root.glob("*.safetensors")))
        for path in paths:
            fd = os.open(path, os.O_RDONLY)
            self._files[path] = fd
            size = os.fstat(fd).st_size
            prefix = os.pread(fd, 8, 0)
            if len(prefix) != 8:
                raise ValueError(f"short safetensors header in {path}")
            header_size = struct.unpack("<Q", prefix)[0]
            base = 8 + header_size
            if header_size > 100_000_000 or base > size:
                raise ValueError(f"invalid safetensors header size in {path}")
            header = json.loads(os.pread(fd, header_size, 8))
            for name, info in header.items():
                if name == "__metadata__" or (mapping is not None and root / mapping.get(name, "") != path):
                    continue
                start, end = info["data_offsets"]
                if start < 0 or end < start or base + end > size or name in self.tensors:
                    raise ValueError(f"invalid safetensors span for {name}")
                self.tensors[name] = dict(key=name, dtype=info["dtype"], shape=info["shape"],
                                          fd=fd, data_offset=base + start, nbytes=end - start)

    def close(self):
        for fd in self._files.values():
            os.close(fd)
        self._files.clear()

    def read_into(self, name, offset, destination):
        meta = self.tensors[name]
        data = writable_bytes(destination)
        if offset < 0 or offset + data.nbytes > meta["nbytes"]:
            raise ValueError(f"read beyond tensor {name}")
        start = meta["data_offset"] + offset
        while data:
            # preadv uses positional pread semantics and fills the host alias directly.
            count = os.preadv(meta["fd"], [data[:_READ_CHUNK]], start)
            if not count:
                raise EOFError(f"short positional read for {name}")
            data, start = data[count:], start + count

    def read_rows_into(self, name, rows, row_bytes, destination):
        if not len(rows):
            return
        start = 0
        # Coalesce adjacent row IDs while preserving random access to the table.
        for end in (*np.flatnonzero(np.diff(rows) != 1) + 1, len(rows)):
            self.read_into(name, int(rows[start]) * row_bytes, destination[start:end])
            start = end

    def advise(self, name, offset, size):
        info = self.tensors[name]
        start = info["data_offset"] + offset
        try:
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(info["fd"], start, size, os.POSIX_FADV_WILLNEED)
            elif sys.platform == "darwin":
                fcntl.fcntl(info["fd"], 65, struct.pack("@qi4x", start, size))  # F_RDADVISE
        except OSError:
            pass  # The hint is opportunistic.

    def expert_manifest(self, config):
        layers, tensors = [], []
        for i in range(config.n_layers):
            fields = []
            for proj, projection in enumerate(_PROJECTIONS):
                key = f"layers.{i}.ffn.experts.{projection}"
                for kind, suffix in enumerate(("weight", "scales")):
                    name = _find(self.tensors, f"{key}.{suffix}")
                    info = self.tensors[name]
                    experts, *shape = info["shape"]
                    if experts != config.n_routed_experts or info["nbytes"] % experts:
                        raise ValueError(f"invalid paged expert tensor {name}")
                    size = info["nbytes"] // experts
                    fields.append(dict(proj_id=proj, field_kind=kind, key_id=len(tensors),
                                       dtype=info["dtype"], dtype_id=int(Dtype[info["dtype"]]),
                                       shape=shape, bytes_per_expert=size))
                    tensors.append({"key": name})
            layers.append(dict(layer_id=i, num_experts=config.n_routed_experts, tensors=fields,
                               bytes_per_expert=sum(item["bytes_per_expert"] for item in fields)))
        return {"layers": layers, "tensors": tensors}


def _find(tensors, key):
    if _PREFIX + key in tensors:
        return _PREFIX + key
    if key in tensors:
        return key
    raise KeyError(f"missing checkpoint tensor {key}")


class _Weights:
    def __init__(self, config, local, remote, manifest):
        self.config, self.local, self.remote = config, local, remote
        self.local_tensors = local.tensors if local is not None else {}
        self.remote_tensors = {item["key"]: item for item in manifest.get("tensors", [])}
        self.tensors = {**self.remote_tensors, **self.local_tensors}

    def tensor(self, key, *, optional=False):
        try:
            name = _find(self.tensors, key)
        except KeyError:
            if optional:
                return None
            raise
        meta = self.tensors[name]
        dtype, shape = meta["dtype"], meta["shape"]
        dt, actual = layout(dtype, shape, meta["nbytes"])
        if tuple(shape) != actual or prod(shape) * dt.itemsize != meta["nbytes"]:
            raise ValueError(f"invalid storage layout for {name}")
        host, array = allocate(tuple(shape), dtype, use_mlx=True)
        if name in self.local_tensors:
            self.local.read_into(name, 0, host)
        else:
            data = writable_bytes(host)
            for offset in range(0, data.nbytes, _READ_CHUNK):
                dst = data[offset:offset + _READ_CHUNK]
                self.remote.get_slabs_into([(meta["key_id"], offset, dst.nbytes)], [dst])
        return array

    def norm(self, key):
        return RMSNorm(weight=self.tensor(key + ".weight"), eps=self.config.norm_eps)

    def embed(self, key):
        weight = self.tensor(key + ".weight")
        return weight.__getitem__

    def linear(self, key, *, act_quant=False, switch=False):
        weight = self.tensor(key + ".weight")
        spec = self.config.module_quant(key)
        cls = MXSwitchLinear if switch else MXLinear
        if spec is not None:
            return cls(weight, self.tensor(key + ".scales"), act_quant=act_quant, **spec)
        if weight.dtype not in (mx.bfloat16, mx.float32, mx.float16):
            raise ValueError(f"missing quantization metadata for {key}")
        return cls(weight, act_quant=act_quant)


def _moe(w, prefix, *, bank=None, layer=None, mtp=False):
    c = w.config
    gate = Gate(c, w.tensor(prefix + ".gate.weight"), w.tensor(prefix + ".gate.bias"),
                w.tensor(prefix + ".gate.bias_vl", optional=True),
                top_k=c.dspark_num_experts_per_tok if mtp else c.top_k)
    n_experts = c.dspark_n_routed_experts if mtp else c.n_routed_experts
    if gate.weight.shape[0] != n_experts or not 1 <= gate.top_k <= n_experts:
        raise ValueError(f"router shape does not match the expert configuration for {prefix}")
    shared = SharedExpert(*(w.linear(f"{prefix}.shared_experts.{p}") for p in _PROJECTIONS),
                          limit=c.swiglu_limit)
    if bank is None:
        routed = ResidentRoutedExperts(
            *(w.linear(f"{prefix}.experts.{p}", switch=True) for p in _PROJECTIONS),
            limit=c.swiglu_limit)
    else:
        routed = PagedRoutedExperts(bank, layer, c.swiglu_limit)
    return MoELayer(gate, shared, routed)


def _block(w, prefix, layer, *, bank=None, table=None, mtp=False):
    c = w.config
    ap = prefix + ".attn"
    attention = {name: w.linear(f"{ap}.{name}") for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")}
    attention.update(q_norm=w.norm(ap + ".q_norm"), kv_norm=w.norm(ap + ".kv_norm"),
                     attn_sink=w.tensor(ap + ".attn_sink"))
    ffn = _moe(w, prefix + ".ffn", bank=bank, layer=layer, mtp=mtp)
    mixes = [tuple(w.tensor(f"{prefix}.hc_{kind}_{part}") for part in ("fn", "scale", "base"))
             for kind in ("attn", "ffn")]
    norms = w.norm(prefix + ".attn_norm"), w.norm(prefix + ".ffn_norm")
    if mtp:
        return DSparkBlock(c, DSparkAttention(c, **attention), ffn, *norms, *mixes)

    compressor = indexer = engram = None
    owns_kv = c.is_kv_source(layer)
    if owns_kv:
        comp = ap + ".compressor"
        ratio = c.compress_ratio(layer)
        compressor = Compressor(ratio, w.linear(comp + ".wkv"), w.norm(comp + ".norm"),
                                w.linear(comp + ".wgate") if ratio == 2 else None)
    if c.is_index_source(layer):
        idx = ap + ".indexer"
        indexer = Indexer(c, layer, w.linear(idx + ".wq_b"), w.linear(idx + ".weights_proj"),
                          w.linear(idx + ".wk") if owns_kv else None,
                          w.norm(idx + ".k_norm") if owns_kv else None)
    if table is not None:
        ep = prefix + ".engram"
        engram = EngramLayer(table, w.linear(ep + ".wkv", act_quant=True),
                             w.tensor(ep + ".q_weight"), w.tensor(ep + ".k_weight"), c.norm_eps)
    return Block(c, CSA2Attention(c, layer, compressor=compressor, indexer=indexer, **attention),
                 ffn, *norms, *mixes, engram=engram)


def _dspark(w):
    count = w.config.num_nextn_predict_layers
    if count < 1:
        raise ValueError("the checkpoint has no DSpark stages")
    stages = [_block(w, f"mtp.{i}", i, mtp=True) for i in range(count)]
    last = f"mtp.{count - 1}"
    return DSparkHead(w.config, w.linear("mtp.0.main_proj"), w.norm("mtp.0.main_norm"), stages,
                      w.norm(last + ".norm"),
                      MarkovHead(w.embed(last + ".markov_head.embed"), w.linear(last + ".markov_head.head")),
                      ConfidenceHead(w.linear(last + ".confidence_head.proj")))


def _engram_tables(w, mode, manifest):
    tables = {}
    for layer in w.config.engram_layer_ids:
        key = f"layers.{layer}.engram.embed"
        spec = w.config.module_quant(key) or {"bits": 4, "group_size": 32, "mode": "affine"}
        if spec["mode"] != "affine":
            raise ValueError("Engram requires an affine or dense table")
        bits, group_size = spec["bits"], spec["group_size"]
        if mode == "tb4":
            descriptor = next((t for t in manifest["engram_tables"] if t["layer_id"] == layer), None)
            if descriptor is None:
                raise ValueError(f"TBMOE manifest has no Engram table for layer {layer}")
            table = RemoteEngramTable(w.remote, descriptor["table_id"], bits=bits,
                                      group_size=group_size, use_mlx=True)
        elif mode == "local":
            full = _find(w.local_tensors, key + ".weight").removesuffix(".weight")
            table = LocalAffineEngramTable(source=w.local, key=full, bits=bits, group_size=group_size)
        else:
            components = [w.tensor(f"{key}.{part}", optional=part != "weight")
                          for part in ("weight", "scales", "biases")]
            table = LocalAffineEngramTable(*components, bits=bits, group_size=group_size)
        tables[layer] = table
    return tables


def load_deepseek_v41(model_path=None, *, tb4_endpoint=None, expert_source="tb4", engram_source="tb4",
                      slots=32, cache_gb=None, eviction="slru", nvme_cache_dir=None, enable_mtp=False,
                      streams=4, verify_blake3=False, tokenizer_path=None):
    """Load a ready-to-call model. Use as a context manager to release file and client handles.

    A remote-only checkpoint with Engram requires a local tokenizer.json. A cache
    budget sizes the default expert slot count. Explicit non-default counts must fit it.
    """
    if expert_source not in ("tb4", "local", "resident") or engram_source not in ("tb4", "local", "resident"):
        raise ValueError("invalid expert or Engram source")
    root = Path(model_path).expanduser() if model_path is not None else None
    if root is not None and not root.is_dir():
        raise ValueError(f"checkpoint directory does not exist: {root}")
    if root is None and tb4_endpoint is None:
        raise ValueError("provide a checkpoint directory or a TBMOE endpoint")
    with ExitStack() as resources:
        local = None
        if root is not None:
            local = _LocalCheckpoint(root)
            resources.callback(local.close)
        client, manifest = None, {}
        if tb4_endpoint is not None:
            client = resources.enter_context(RustTbWeightClient(
                tb4_endpoint, streams=streams, verify=verify_blake3, nvme_cache_dir=nvme_cache_dir))
            manifest = client.hello()
        config_path = root / "config.json" if root is not None else None
        if config_path is not None and config_path.is_file():
            config = DeepSeekV41Config.from_file(config_path)
        elif manifest.get("config"):
            config = DeepSeekV41Config.from_dict(manifest["config"])
        else:
            raise ValueError("checkpoint configuration is missing")
        if (expert_source == "tb4" or (engram_source == "tb4" and config.engram_layer_ids)) and client is None:
            raise ValueError("TBMOE sources require tb4_endpoint")

        token_path = tokenizer_path or (root / "tokenizer.json" if root is not None else None)
        tokenizer = StandaloneTokenizer(token_path) if token_path and _tokenizer_file(token_path).is_file() else None
        if tokenizer_path and tokenizer is None:
            raise ValueError(f"tokenizer file does not exist: {tokenizer_path}")
        ngram_hash = None
        if config.engram_layer_ids:
            if tokenizer is None:
                raise ValueError("Engram requires a local tokenizer.json; pass tokenizer_path")
            token_map = build_compressed_token_map(tokenizer, config.engram_compressed_vocab_size)
            if len(token_map) != config.vocab_size:
                raise ValueError("tokenizer vocabulary length does not match the checkpoint")
            ngram_hash = NgramHash(config, token_map)

        bank = None
        k_slots = None if cache_gb is not None and slots == 32 else slots
        layer_ids = list(range(config.n_layers))
        if expert_source == "local":
            if local is None:
                raise ValueError("local expert paging requires local safetensors shards")
            bank = resources.enter_context(LocalSlruExpertBank(local, config, cache_gb,
                                                               k_slots=k_slots, policy=eviction))
        elif expert_source == "tb4":
            bank = resources.enter_context(RustPagedExpertBank(
                client, cache_gb, k_slots=k_slots, policy=eviction, use_mlx=True,
                nvme_cache_dir=nvme_cache_dir, layer_ids=layer_ids))
        if bank is not None and bank.k_slots < config.top_k:
            raise ValueError("expert cache must hold at least top_k experts per layer")

        weights = _Weights(config, local, client, manifest)
        tables = _engram_tables(weights, engram_source, manifest)
        embed = weights.embed("embed")
        layers = [_block(weights, f"layers.{i}", i, bank=bank, table=tables.get(i)) for i in layer_ids]
        dspark = _dspark(weights) if enable_mtp else None
        norm, head = weights.norm("norm"), weights.linear("head")
        return DeepSeekV41Model(config, embed, layers, norm, head, dspark=dspark, ngram_hash=ngram_hash,
                               engram_tables=tables, expert_bank=bank, tokenizer=tokenizer, client=client,
                               resources=resources.pop_all())
