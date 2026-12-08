"""Persistent TBMOE connections and direct scatter receive."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import itertools
import json
import math
import queue
import socket
import threading
import time

from . import protocol as p

_STATS = ("bytes_served", "expert_reqs", "engram_reqs", "prefetch_reqs", "avg_pread_us")
_MAX_DATA_BYTES = 512 * 1024 * 1024
_MAX_RESPONSE_BYTES = _MAX_DATA_BYTES + 32 * 1024 * 1024


def _endpoint(endpoint):
    if isinstance(endpoint, tuple):
        return endpoint
    if endpoint.startswith("["):
        host, sep, port = endpoint[1:].partition("]:")
        if not sep:
            raise ValueError(f"invalid IPv6 endpoint {endpoint!r}")
    else:
        host, port = endpoint.rsplit(":", 1)
    return host, int(port)


def _connect(endpoint, timeout):
    host, port = endpoint
    host, scoped, zone = host.partition("%")
    scope = (int(zone) if zone.isdecimal() else socket.if_nametoindex(zone)) if scoped else 0
    last_error = None
    for family, kind, proto, _, addr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        if scoped:
            if family != socket.AF_INET6:
                continue
            addr = (*addr[:3], scope)
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
                for mib in (16, 8, 4):
                    try:
                        sock.setsockopt(socket.SOL_SOCKET, option, mib * 1024 * 1024)
                    except OSError:
                        continue
                    break
            sock.connect(addr)
            return sock
        except OSError as error:
            last_error = error
            sock.close()
    raise last_error or OSError(f"could not connect to {endpoint!r}")


class _Connection:
    def __init__(self):
        self.sock = None

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class Telemetry:
    def __init__(self):
        self._lock = threading.Lock()
        self._fetch = deque(maxlen=4096)
        self._engram = deque(maxlen=4096)
        self.bytes_fetched = self.miss_count = 0
        self._fetch_bytes = 0
        self._fetch_seconds = 0.0
        self._fetch_calls = 0

    def record(self, nbytes, seconds, *, experts=0, engram=False):
        with self._lock:
            self.bytes_fetched += nbytes
            self.miss_count += experts
            if engram:
                self._engram.append(seconds * 1000)
            elif nbytes:
                self._fetch_bytes += nbytes
                self._fetch_calls += 1
                self._fetch_seconds += seconds
                self._fetch.append(seconds * 1000)

    @staticmethod
    def percentile(samples, fraction):
        if not samples:
            return 0.0
        ordered = sorted(samples)
        # Ceil on ranks, including for a single sample.
        return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]

    def snapshot(self):
        with self._lock:
            return {
                "bytes_fetched": self.bytes_fetched,
                "miss_count": self.miss_count,
                "fetch_ns_total": round(self._fetch_seconds * 1e9),
                "fetch_calls": self._fetch_calls,
                "wire_gbps": self._fetch_bytes * 8 / (self._fetch_seconds * 1e9) if self._fetch_seconds else 0.0,
                "p50_fetch_ms": self.percentile(self._fetch, 0.50),
                "p99_fetch_ms": self.percentile(self._fetch, 0.99),
                "engram_rtt_ms": self.percentile(self._engram, 0.50),
                "p99_engram_rtt_ms": self.percentile(self._engram, 0.99),
            }


@dataclass(frozen=True)
class ExpertSlab:
    layer_id: int
    proj_id: int
    expert_id: int
    field_kind: int
    dtype_id: p.Dtype
    offset_in_data: int
    nbytes: int

    @property
    def key(self):
        return self.expert_id, self.proj_id, self.field_kind


@dataclass(frozen=True)
class EngramComponent:
    comp_kind: int
    dtype_id: p.Dtype
    row_bytes: int
    offset_in_data: int
    nbytes: int

    @property
    def key(self):
        return self.comp_kind


@dataclass(frozen=True)
class _Range:
    key: int
    offset_in_data: int
    nbytes: int


class _Response:
    def __init__(self, connection, request):
        self.sock = connection.sock
        raw = bytearray(p.HEADER.size)
        p.recv_exact(self.sock, raw)
        header = p.Header.decode(raw)
        if (header.req_id != request.req_id or header.opcode != request.opcode
                or header.flags & ~(p.HAS_BLAKE3 | p.ERROR_RESP)
                or header.flags & p.HAS_BLAKE3 != request.flags & p.HAS_BLAKE3
                or not p.U32.size <= header.payload_len <= _MAX_RESPONSE_BYTES):
            raise p.ProtocolError("invalid TBMOE response header")
        self.remaining = header.payload_len
        self.hasher = p.new_hasher() if header.flags & p.HAS_BLAKE3 else None
        self.padding = bytearray(64)
        if self.hasher:
            self.hasher.update(raw)
        status, = p.U32.unpack(self.take(p.U32.size))
        if bool(status) != bool(header.flags & p.ERROR_RESP):
            raise p.ProtocolError("error flag and status disagree")
        if status:
            self.finish()
            if status not in p.Status._value2member_map_:
                raise p.ProtocolError(f"unknown response status {status}")
            raise p.RemoteError(status, header.opcode)

    def recv(self, dst):
        view = p.writable_bytes(dst)
        if len(view) > self.remaining:
            raise p.ProtocolError("response data exceeds advertised frame length")
        p.recv_exact(self.sock, view)
        self.remaining -= len(view)
        if self.hasher:
            self.hasher.update(view)

    def take(self, size):
        if size > self.remaining:
            raise p.ProtocolError("response metadata exceeds advertised frame length")
        data = bytearray(size)
        self.recv(data)
        return data

    def pad(self, size):
        if size:
            view = memoryview(self.padding)[:size]
            self.recv(view)
            if any(view):
                raise p.ProtocolError("nonzero TBMOE alignment padding")

    def finish(self):
        if self.remaining:
            raise p.ProtocolError(f"{self.remaining} unexpected bytes in response")
        if self.hasher:
            trailer = bytearray(32)
            p.recv_exact(self.sock, trailer)
            if trailer != self.hasher.digest():
                raise p.ProtocolError("TBMOE BLAKE3 checksum mismatch")


class TbWeightClient:
    def __init__(self, endpoint="127.0.0.1:9555", *, streams=4, timeout=30.0, verify=False):
        if streams < 1:
            raise ValueError("streams must be positive")
        self.endpoint = _endpoint(endpoint)
        self.timeout = timeout
        self.verify = verify
        self.telemetry = Telemetry()
        self._ids = itertools.count(1)
        self._state_lock = threading.Lock()
        self._closed = False
        self._bulk = queue.LifoQueue()
        self._control = queue.LifoQueue()
        self._connections = [_Connection() for _ in range(streams + 1)]
        for conn in self._connections[:-1]:
            self._bulk.put(conn)
        self._control.put(self._connections[-1])
        self._background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tb-prefetch")
        self._background_slots = threading.BoundedSemaphore(16)
        self._manifest_lock = threading.Lock()
        self._manifest = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            for conn in self._connections:
                sock = conn.sock
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
        self._background.shutdown(wait=True, cancel_futures=True)
        for pool in (self._bulk, self._control):
            # Idle connections can close now; leased ones close on return.
            while True:
                try:
                    pool.get_nowait().close()
                except queue.Empty:
                    break

    @contextmanager
    def _lease(self, control):
        pool = self._control if control else self._bulk
        while True:
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("TBMOE client is closed")
            try:
                conn = pool.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        try:
            if conn.sock is None:
                sock = _connect(self.endpoint, self.timeout)
                with self._state_lock:
                    if self._closed:
                        sock.close()
                        raise RuntimeError("TBMOE client is closed")
                    conn.sock = sock
            yield conn
        except p.RemoteError:
            raise
        except BaseException:
            conn.close()
            raise
        finally:
            with self._state_lock:
                if self._closed:
                    conn.close()
                else:
                    pool.put(conn)

    def _rpc(self, opcode, payload, decode=None, *, flags=0, control=False):
        if len(payload) > p.MAX_REQUEST_BYTES:
            raise ValueError("TBMOE request exceeds frame size limit")
        if self.verify:
            flags |= p.HAS_BLAKE3
        with self._lease(control) as conn:
            req_id = next(self._ids)
            conn.sock.sendall(p.encode_frame(opcode, flags, req_id, payload))
            if decode is None:
                return None
            response = _Response(conn, p.Header(opcode, flags, req_id, len(payload)))
            result = decode(response)
            response.finish()
            return result

    def hello(self, client_flags=0, *, refresh=False):
        def decode(response):
            length, = p.U32.unpack(response.take(p.U32.size))
            return json.loads(response.take(length))

        with self._manifest_lock:
            if self._manifest is None or refresh or client_flags:
                self._manifest = self._rpc(p.Opcode.HELLO, p.U32.pack(client_flags), decode)
            return self._manifest

    def get_shard_headers(self):
        """Return {filename: (header_dict, data_start, virtual_file_size)} for oMLX."""
        manifest = self.hello()
        shards = manifest.get("shards") or []
        per_shard = {name: ({}, 0) for name in shards}
        for tensor in manifest.get("tensors") or []:
            shard_idx = tensor["shard"]
            fname = shards[shard_idx]
            header, cursor = per_shard[fname]
            nbytes = int(tensor["nbytes"])
            header[tensor["key"]] = {
                "dtype": tensor["dtype"],
                "shape": list(tensor["shape"]),
                "data_offsets": [cursor, cursor + nbytes],
            }
            per_shard[fname] = (header, cursor + nbytes)
        return {fname: (header, 0, total) for fname, (header, total) in per_shard.items()}

    @staticmethod
    def _read_data(response, meta, destinations, aligned, header_size):
        response.pad(p.align64(header_size) - header_size)
        expected = 0
        output = []
        for i, item in enumerate(meta):
            if item.offset_in_data != expected:
                raise p.ProtocolError("invalid TBMOE data offset")
            if item.nbytes > response.remaining:
                raise p.ProtocolError("invalid TBMOE data length")
            if destinations is None:
                dst = bytearray(item.nbytes)
            elif callable(destinations):
                dst = destinations(item)
            elif hasattr(destinations, "keys"):
                dst = destinations[item.key]
            else:
                dst = destinations[i]
            view = p.writable_bytes(dst)
            if len(view) != item.nbytes:
                raise ValueError(f"expected destination of {item.nbytes} bytes, got {len(view)}")
            response.recv(view)
            end = expected + item.nbytes
            expected = p.align64(end) if aligned else end
            response.pad(expected - end)
            output.append(dst)
        return output

    def get_experts(self, layer, expert_ids, proj_mask=0xFFFF):
        return self.get_experts_into(layer, expert_ids, None, proj_mask)

    def get_experts_into(self, layer, expert_ids, destinations, proj_mask=0xFFFF):
        ids = tuple(expert_ids)
        payload = p.QUERY.pack(layer, proj_mask, len(ids)) + b"".join(p.U32.pack(i) for i in ids)

        def decode(response):
            count, = p.U32.unpack(response.take(p.U32.size))
            raw = response.take(count * p.SLAB_META.size)
            meta = []
            valid_ids = set(ids)
            for l, proj, expert, field, dtype, reserved, offset, size in p.SLAB_META.iter_unpack(raw):
                if (l != layer or expert not in valid_ids or proj > 15 or not proj_mask & (1 << proj)
                        or reserved or field > 2 or dtype > 7):
                    raise p.ProtocolError("invalid expert slab metadata")
                meta.append(ExpertSlab(l, proj, expert, field, p.Dtype(dtype), offset, size))
            if destinations is not None and not callable(destinations) and len(destinations) != count:
                raise ValueError("destination count does not match expert slabs")
            return list(zip(meta, self._read_data(response, meta, destinations, True, 8 + len(raw))))

        start = time.perf_counter()
        result = self._rpc(p.Opcode.GET_EXPERTS, payload, decode)
        self.telemetry.record(sum(meta.nbytes for meta, _ in result), time.perf_counter() - start, experts=len(ids))
        return result

    def get_engram(self, table, rows, comp_mask=0xFFFF, *, dedupe=False):
        return self.get_engram_into(table, rows, None, comp_mask, dedupe=dedupe)

    def get_engram_into(self, table, rows, destinations, comp_mask=0xFFFF, *, dedupe=False):
        rows = tuple(rows)
        expected_rows = len(set(rows)) if dedupe else len(rows)
        payload = p.QUERY.pack(table, comp_mask, len(rows)) + b"".join(p.U64.pack(row) for row in rows)

        def decode(response):
            count, = p.U32.unpack(response.take(p.U32.size))
            if count > 3:
                raise p.ProtocolError("too many Engram components")
            raw = response.take(count * p.COMP_META.size)
            meta = []
            seen = set()
            for kind, dtype, reserved, row_size, offset, size in p.COMP_META.iter_unpack(raw):
                if (kind > 2 or not comp_mask & (1 << kind) or kind in seen or dtype > 7
                        or reserved or not row_size or size != expected_rows * row_size):
                    raise p.ProtocolError("invalid Engram component metadata")
                meta.append(EngramComponent(kind, p.Dtype(dtype), row_size, offset, size))
                seen.add(kind)
            if destinations is not None and not callable(destinations) and len(destinations) != count:
                raise ValueError("destination count does not match Engram components")
            return dict(zip((m.comp_kind for m in meta), self._read_data(response, meta, destinations, False, 8 + len(raw))))

        start = time.perf_counter()
        result = self._rpc(p.Opcode.GET_ENGRAM, payload, decode, control=True, flags=p.DEDUPE if dedupe else 0)
        self.telemetry.record(sum(p.writable_bytes(dst).nbytes for dst in result.values()), time.perf_counter() - start, engram=True)
        return result

    def get_slabs(self, ranges):
        return self.get_slabs_into(ranges, None)

    def get_slabs_into(self, ranges, destinations):
        ranges = tuple(ranges)
        if destinations is not None and not callable(destinations) and len(destinations) != len(ranges):
            raise ValueError("destination count does not match slab requests")
        payload = p.U32.pack(len(ranges)) + b"".join(p.SLAB_QUERY.pack(*r) for r in ranges)

        def decode(response):
            count, = p.U32.unpack(response.take(p.U32.size))
            if count != len(ranges):
                raise p.ProtocolError("GET_SLABS response count mismatch")
            raw = response.take(16 * count)
            meta = []
            for i, (_, _, size) in enumerate(ranges):
                offset, = p.U64.unpack_from(raw, i * 8)
                length, = p.U64.unpack_from(raw, (count + i) * 8)
                if length != size:
                    raise p.ProtocolError("GET_SLABS response length mismatch")
                meta.append(_Range(i, offset, size))
            return self._read_data(response, meta, destinations, False, 8 + len(raw))

        start = time.perf_counter()
        result = self._rpc(p.Opcode.GET_SLABS, payload, decode)
        self.telemetry.record(sum(r[2] for r in ranges), time.perf_counter() - start)
        return result

    def _prefetch(self, kind, target, ids, ack):
        ids = tuple(ids)
        payload = p.PREFETCH_QUERY.pack(kind, 0, target, len(ids)) + b"".join(p.U64.pack(i) for i in ids)
        return self._rpc(p.Opcode.PREFETCH, payload, (lambda _: True) if ack else None,
                         flags=p.ACK_REQ if ack else 0, control=True)

    def prefetch_experts(self, layer, ids, *, ack=False):
        return self._prefetch(0, layer, ids, ack)

    def prefetch_engram(self, table, rows, *, ack=False):
        return self._prefetch(1, table, rows, ack)

    def submit_prefetch(self, fn, *args):
        if not self._background_slots.acquire(blocking=False):
            return None
        try:
            future = self._background.submit(fn, *args)
        except RuntimeError:
            self._background_slots.release()
            return None
        future.add_done_callback(lambda _: self._background_slots.release())
        return future

    def ping_stats(self):
        def decode(response):
            raw = response.take(p.STATS.size - p.U32.size)
            return dict(zip(_STATS, (value for value, in p.U64.iter_unpack(raw))))

        return self._rpc(p.Opcode.PING, b"", decode, control=True)

    def stats(self):
        return self.telemetry.snapshot()
