# SPDX-License-Identifier: Apache-2.0
"""Normalize token IDs and inject n-gram memory into the residual streams.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import mlx.core as mx
import numpy as np

from mlx_tb_moe._arrays import allocate


def _byte_alphabet():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extras = dict(zip((b for b in range(256) if b not in visible), range(256, 512)))
    return {b: chr(extras.get(b, b)) for b in range(256)}


_BYTE_TO_CHAR = _byte_alphabet()
_CHAR_TO_BYTE = {c: b for b, c in _BYTE_TO_CHAR.items()}
_GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


@lru_cache(maxsize=1)
def _unicode_ranges():
    """Build character-class ranges for the Unicode categories in the checkpoint regex."""
    ranges = {c: [] for c in "LMNPS"}
    first, prev = 0, "C"
    for cp in range(0x110000):
        category = unicodedata.category(chr(cp))[0]
        if category != prev:
            if prev in ranges:
                ranges[prev].append((first, cp - 1))
            first, prev = cp, category
    return {name: "".join(f"\\U{start:08x}" + (f"-\\U{end:08x}" if end > start else "")
                          for start, end in spans)
            for name, spans in ranges.items()}


@lru_cache(maxsize=16)
def _regex(pattern):
    def translate(match):
        atom = match[0]
        if r"\p{" not in atom:
            return atom
        replace = lambda m: _unicode_ranges()[m[1]]
        if atom.startswith("["):
            return re.sub(r"\\p\{([LMNPS])\}", replace, atom)
        return "[" + replace(re.fullmatch(r"\\p\{([LMNPS])\}", atom)) + "]"
    return re.compile(re.sub(r"\[(?:\\.|[^\]\\])*\]|\\p\{[LMNPS]\}|\\.", translate, pattern))


def _isolated_split(parts, pattern):
    for part in parts:
        start = 0
        for match in pattern.finditer(part):
            if match.start() > start:
                yield part[start:match.start()]
            yield match[0]
            start = match.end()
        if start < len(part):
            yield part[start:]


class _ByteLevelBPE:
    def __init__(self, path):
        data = json.loads(path.read_text())
        model = data["model"]
        if model["type"] != "BPE" or (data["decoder"] or {}).get("type") != "ByteLevel":
            raise ValueError("the standalone tokenizer requires a ByteLevel BPE checkpoint")
        normalizer = data.get("normalizer")
        if normalizer and normalizer != {"type": "Sequence", "normalizers": []}:
            raise ValueError("unsupported ByteLevel BPE text normalizer")
        self.vocab = model["vocab"]
        self.added = {x["content"]: x for x in data.get("added_tokens", [])}
        self.special = {x["id"] for x in self.added.values() if x["special"]}
        self.tokens = {i: token for token, i in self.vocab.items()}
        self.tokens.update({x["id"]: token for token, x in self.added.items()})
        self.size = max(self.tokens) + 1
        self.added_pattern = (re.compile("|".join(map(re.escape, sorted(self.added, key=len, reverse=True))))
                              if self.added else None)
        self.merges = {tuple(pair.split(" ", 1) if isinstance(pair, str) else pair): rank
                       for rank, pair in enumerate(model["merges"])}
        pre = data["pre_tokenizer"]
        self.steps = pre["pretokenizers"] if pre["type"] == "Sequence" else [pre]
        self.unknown = model.get("unk_token")
        self._merge = lru_cache(maxsize=8192)(self._merge)

    def id_to_token(self, idx):
        return self.tokens[idx]

    def _merge(self, word):
        parts = list(word)
        missing = len(self.merges)
        while len(parts) > 1:
            pairs = list(zip(parts, parts[1:]))
            index = min(range(len(pairs)), key=lambda i: self.merges.get(pairs[i], missing))
            if pairs[index] not in self.merges:
                break
            parts[index:index + 2] = ["".join(pairs[index])]
        return tuple(self.vocab[p] if p in self.vocab else self.vocab[self.unknown] for p in parts)

    def _encode_text(self, text):
        parts = [text]
        for step in self.steps:
            if step["type"] == "Split" and step["behavior"] == "Isolated" and not step["invert"]:
                pattern = step["pattern"]
                regex = _regex(pattern["Regex"]) if "Regex" in pattern else re.compile(re.escape(pattern["String"]))
                parts = list(_isolated_split(parts, regex))
            elif step["type"] == "ByteLevel":
                if step["add_prefix_space"]:
                    parts = [p if p.startswith(" ") else " " + p for p in parts]
                if step["use_regex"]:
                    parts = list(_isolated_split(parts, _regex(_GPT2_PATTERN)))
                parts = ["".join(_BYTE_TO_CHAR[b] for b in p.encode("utf-8")) for p in parts]
            else:
                raise ValueError(f"unsupported BPE pre-tokenizer {step['type']!r}")
        return [i for piece in parts for i in self._merge(piece)]

    def encode(self, text):
        if self.added_pattern is None:
            return self._encode_text(text)
        ids, start = [], 0
        for match in self.added_pattern.finditer(text):
            token = self.added[match[0]]
            left, right = match.span()
            if left < start:
                continue
            if token["single_word"] and ((left and text[left - 1].isalnum())
                                         or (right < len(text) and text[right].isalnum())):
                continue
            if token["lstrip"]:
                left = start + len(text[start:left].rstrip())
            if left > start:
                ids.extend(self._encode_text(text[start:left]))
            ids.append(token["id"])
            start = right
            if token["rstrip"]:
                while start < len(text) and text[start].isspace():
                    start += 1
        return ids + self._encode_text(text[start:])

    def decode_bytes(self, ids, *, skip_special_tokens=False):
        result = bytearray()
        for idx in ids:
            if skip_special_tokens and idx in self.special:
                continue
            token = self.id_to_token(idx)
            try:
                result.extend(bytes(_CHAR_TO_BYTE[c] for c in token))
            except KeyError:
                result.extend(token.encode("utf-8"))
        return bytes(result)

    def decode(self, ids, *, skip_special_tokens=False):
        return self.decode_bytes(ids, skip_special_tokens=skip_special_tokens).decode("utf-8", "replace")


def _normalize(text):
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    text = "".join(c.lower() for c in text if not unicodedata.category(c).startswith("M"))
    text = re.sub(r"[ \t\r\n]+", " ", text)
    return (text if text == " " else text.strip()).replace("\ue000", " ")


def build_compressed_token_map(tokenizer_or_path, expected_vocab_size=None):
    """Build the first-occurrence mapping from raw IDs to normalized vocabulary IDs."""
    backend = getattr(tokenizer_or_path, "backend_tokenizer", tokenizer_or_path)
    if isinstance(backend, (str, Path)):
        path = Path(backend)
        if path.is_dir():
            path /= "tokenizer.json"
        try:
            from tokenizers import Tokenizer
        except ImportError:
            backend = _ByteLevelBPE(path)
        else:
            backend = Tokenizer.from_file(str(path))
    if isinstance(backend, _ByteLevelBPE):
        normalize, count = _normalize, backend.size
    else:
        from tokenizers import Regex, normalizers

        normalizer = normalizers.Sequence([
            normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(),
            normalizers.Lowercase(), normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), "\ue000"), normalizers.Strip(),
            normalizers.Replace("\ue000", " "),
        ])
        normalize = normalizer.normalize_str
        count = backend.get_vocab_size(with_added_tokens=True)
    vocab, lookup = {}, []
    for idx in range(count):
        text = backend.decode([idx], skip_special_tokens=False)
        key = backend.id_to_token(idx) if "\ufffd" in text else (normalize(text) or text)
        lookup.append(vocab.setdefault(key, len(vocab)))
    if expected_vocab_size is not None and len(vocab) != expected_vocab_size:
        raise ValueError(f"Engram vocabulary size {len(vocab)} != {expected_vocab_size}")
    return lookup


class LocalAffineEngramTable:
    """Lookup affine or dense rows from resident tensors or a positional reader."""

    def __init__(self, weight=None, scales=None, biases=None, *, source=None, key=None,
                 bits=4, group_size=32):
        self.components = {"weight": weight, "scales": scales, "biases": biases}
        self.source, self.key = source, key
        self.bits, self.group_size = bits, group_size

    def lookup(self, rows):
        rows = np.asarray(rows)
        if rows.dtype.kind not in "ui":
            raise ValueError("Engram row IDs must be integers")
        weight, scales, biases = (self._read(part, rows) for part in self.components)
        if scales is None:
            return weight
        return mx.dequantize(weight, scales, biases, bits=self.bits,
                             group_size=self.group_size, mode="affine")

    def _read(self, part, rows):
        if self.source is None:
            component = self.components[part]
            if component is None:
                return None
            if rows.size and (rows.min() < 0 or rows.max() >= component.shape[0]):
                raise IndexError("Engram row outside the table")
            return component[mx.array(rows.astype(np.int32))]
        name = f"{self.key}.{part}"
        info = self.source.tensors.get(name)
        if info is None and part != "weight":
            return None
        count, *shape = info["shape"]
        if rows.size and (rows.min() < 0 or rows.max() >= count):
            raise IndexError("Engram row outside the table")
        unique, inverse = np.unique(rows, return_inverse=True)
        host, out = allocate((len(unique), *shape), info["dtype"], use_mlx=True)
        size = info["nbytes"] // count
        self.source.read_rows_into(name, unique, size, host)
        return out[mx.array(inverse.astype(np.int32).reshape(rows.shape))]


class EngramLayer:
    def __init__(self, table, wkv, q_weight, k_weight, eps=1e-20):
        self.table, self.wkv = table, wkv
        self.q_weight, self.k_weight = q_weight, k_weight
        self.eps = eps

    def __call__(self, h, hashes, image_mask=None):
        rows = self.table.lookup(hashes).reshape(*h.shape[:2], -1)
        kv = self.wkv(rows)
        key, value = mx.split(kv, [h.shape[-2] * h.shape[-1]], axis=-1)
        key = key.astype(mx.float32).reshape(h.shape)
        x = h.astype(mx.float32)
        inv = (mx.rsqrt(mx.mean(x * x, axis=-1) + self.eps)
               * mx.rsqrt(mx.mean(key * key, axis=-1) + self.eps))
        w = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        dot = mx.sum(x * w * key, axis=-1) * inv * (h.shape[-1]**-0.5)
        magnitude = mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
        gate = mx.sigmoid(mx.where(dot < 0, -magnitude, magnitude))
        if image_mask is not None:
            gate = mx.where(image_mask[..., None], 0.0, gate)
        return (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(h.dtype)
