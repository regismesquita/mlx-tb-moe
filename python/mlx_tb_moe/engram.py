"""DeepSeek V4.1 n-gram hashing and remote Engram row lookup."""

from math import isqrt
import threading

import numpy as np

from ._arrays import allocate, dequantize_numpy, floats, layout, mx


def _cfg(config, key):
    return config[key] if isinstance(config, dict) else getattr(config, key)


def _prime(n):
    return n >= 2 and all(n % divisor for divisor in range(2, isqrt(n) + 1))


class NgramHash:
    """DeepSeek V4.1's layer-seeded multiplicative XOR hash over compressed IDs."""

    def __init__(self, config, token_map):
        self.token_map = np.asarray(token_map, dtype=np.int64)
        if self.token_map.ndim != 1 or not self.token_map.size or self.token_map.min() < 0:
            raise ValueError("invalid Engram token map")
        self.vocab_size = int(self.token_map.max()) + 1
        if self.vocab_size != _cfg(config, "engram_compressed_vocab_size"):
            raise ValueError("Engram compressed vocabulary mismatch")
        try:
            pad_id = _cfg(config, "engram_pad_id")
        except (AttributeError, KeyError):
            pad_id = _cfg(config, "engram_pad_token_id")
        self.pad_id = self.token_map[pad_id]
        self.depth = _cfg(config, "engram_max_ngram_size") - 1
        heads = _cfg(config, "engram_n_heads")
        minimum = _cfg(config, "engram_vocab_size")
        if self.depth < 1 or heads < 1 or minimum < 2:
            raise ValueError("invalid Engram hash dimensions")
        self.layer_ids = tuple(_cfg(config, "engram_layer_ids"))
        if not self.layer_ids:
            raise ValueError("Engram hash requires at least one layer")
        primes, multipliers = [], []
        current = minimum - 1
        bound = max(1, np.iinfo(np.int64).max // self.vocab_size // 2)
        for layer in self.layer_ids:
            layer_primes = []
            for _ in range(self.depth * heads):
                current += 1
                while not _prime(current):
                    current += 1
                layer_primes.append(current)
            primes.append(layer_primes)
            rng = np.random.default_rng(10007 * layer)
            multipliers.append(rng.integers(0, bound, self.depth + 1, dtype=np.int64) * 2 + 1)
        flat = np.asarray(primes, dtype=np.int64)
        sizes = np.asarray(_cfg(config, "engram_num_embeddings"), dtype=np.int64)
        if sizes.shape != (len(primes),) or not np.array_equal(flat.sum(-1), sizes):
            raise ValueError("Engram table sizes do not match the prime layout")
        self.primes = flat.reshape(len(primes), self.depth, heads)
        self.multipliers = np.asarray(multipliers)
        self.offsets = flat.cumsum(axis=-1) - flat

    def __call__(self, ids, history=None, image_mask=None):
        ids = np.asarray(ids, dtype=np.int64)
        unbatched = ids.ndim == 1
        if unbatched:
            ids = ids[None, :]
        if ids.ndim != 2 or (ids.size and (ids.min() < 0 or ids.max() >= len(self.token_map))):
            raise ValueError("invalid Engram token IDs")
        tokens = self.token_map[ids]
        if image_mask is not None:
            tokens = np.where(np.broadcast_to(image_mask, ids.shape), -1, tokens)
        if history is None:
            history = np.full((len(ids), self.depth), -1, dtype=np.int64)
        else:
            history = np.asarray(history, dtype=np.int64)
            if unbatched and history.ndim == 1:
                history = history[None, :]
            if history.shape != (len(ids), self.depth) or np.any((history < -1) | (history >= self.vocab_size)):
                raise ValueError("invalid Engram history")
        joined = np.concatenate((history, tokens), axis=1)
        blocked = np.zeros_like(tokens, dtype=bool)
        rolling = np.zeros((*tokens.shape, len(self.layer_ids)), dtype=np.int64)
        hashes = []
        for shift in range(self.depth + 1):
            values = joined[:, self.depth - shift:self.depth - shift + tokens.shape[1]]
            blocked |= values == -1
            rolling ^= np.where(blocked, self.pad_id, values)[..., None] * self.multipliers[:, shift]
            if shift:
                hashes.append(rolling[..., None] % self.primes[:, shift - 1])
        rows = np.concatenate(hashes, axis=-1) + self.offsets
        next_history = joined[:, -self.depth:]
        return (rows[0], next_history[0]) if unbatched else (rows, next_history)


class RemoteEngramTable:
    def __init__(self, client, table_id, *, ngram_hash=None, mode="affine", bits=None,
                 group_size=None, use_mlx=None):
        self.client = client
        self.table_id = table_id
        self.table = next(t for t in client.hello()["engram_tables"] if t["table_id"] == table_id)
        self.components = {c["comp_kind"]: c for c in self.table["components"]}
        if 0 not in self.components:
            raise ValueError("Engram table is missing weights")
        self.ngram_hash = ngram_hash
        self.hash_index = ngram_hash.layer_ids.index(self.table["layer_id"]) if ngram_hash is not None else None
        self.mode = mode
        self.group_size = group_size or 32
        self.bits = bits
        if 1 in self.components and bits is None:
            packed_width = self.components[0]["shape"][-1] * 32
            elements = self.components[1]["shape"][-1] * self.group_size
            self.bits, remainder = divmod(packed_width, elements)
            if remainder or not 2 <= self.bits <= 8:
                raise ValueError("Engram weight layout does not match the group size")
        self.use_mlx = mx is not None if use_mlx is None else use_mlx
        if self.use_mlx and mx is None:
            raise RuntimeError("MLX is unavailable")
        self._lock = threading.Lock()
        self._lookahead = (None, None)

    def _plan(self, rows):
        rows = np.asarray(rows)
        if rows.size and rows.dtype.kind not in "ui":
            raise ValueError("Engram rows must be integers")
        return rows.shape, tuple(int(row) for row in rows.flat)

    def _fetch(self, rows):
        host, arrays = {}, {}
        for kind, comp in self.components.items():
            dt, shape = layout(comp["dtype"], comp["shape"], comp["row_bytes"])
            dtype = comp["dtype"] if dt.itemsize > 1 or dt.kind != "u" else "U8"
            host[kind], owner = allocate((len(rows), *shape), dtype, use_mlx=self.use_mlx)
            arrays[kind] = owner if owner is not None else host[kind]
        self.client.get_engram_into(self.table_id, rows, host)
        return arrays

    def _prefetch(self, rows):
        self.client.prefetch_engram(self.table_id, rows)
        return self._fetch(rows)

    def prefetch_rows(self, rows):
        _, flat = self._plan(rows)
        with self._lock:
            key, pending = self._lookahead
            if key == flat:
                return pending
            if pending is not None and not pending.done() and not pending.cancel():
                return None
            future = self.client.submit_prefetch(self._prefetch, flat)
            if future is not None:
                self._lookahead = (flat, future)
            return future

    def _row_ids(self, token_ids, history, image_mask):
        if self.ngram_hash is None:
            return token_ids, history
        rows, state = self.ngram_hash(token_ids, history, image_mask)
        return rows[..., self.hash_index, :], state

    def prefetch(self, token_ids, history=None, image_mask=None):
        rows, _ = self._row_ids(token_ids, history, image_mask)
        return self.prefetch_rows(rows)

    def lookup(self, rows):
        shape, flat = self._plan(rows)
        with self._lock:
            key, future = self._lookahead
            if key == flat:
                self._lookahead = (None, None)
            else:
                future = None
        arrays = future.result() if future is not None else self._fetch(flat)
        if 1 in arrays:
            if self.use_mlx:
                values = mx.dequantize(arrays[0], arrays[1], arrays.get(2), group_size=self.group_size,
                                       bits=self.bits, mode=self.mode)
            else:
                scale = floats(arrays[1], self.components[1]["dtype"])
                bias = floats(arrays[2], self.components[2]["dtype"]) if 2 in arrays else None
                values = dequantize_numpy(arrays[0], scale, bias, group_size=self.group_size,
                                          bits=self.bits, mode=self.mode)
        elif self.use_mlx:
            values = arrays[0]
        else:
            values = floats(arrays[0], self.components[0]["dtype"])
        return values.reshape(*shape, *values.shape[1:])

    def __call__(self, token_ids, history=None, image_mask=None, *, return_history=False):
        rows, state = self._row_ids(token_ids, history, image_mask)
        result = self.lookup(rows)
        return (result, state) if return_history else result
