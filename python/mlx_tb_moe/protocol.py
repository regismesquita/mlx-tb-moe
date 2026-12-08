"""TBMOE v1 wire structures. Offsets are relative to the aligned data section."""

from dataclasses import dataclass
from enum import IntEnum
import struct

try:
    from blake3 import blake3 as new_hasher
except ImportError:
    from ._blake3 import Blake3 as new_hasher

MAGIC = b"TBMO"
VERSION = 1
HAS_BLAKE3 = 1
ERROR_RESP = 2
DEDUPE = ACK_REQ = 4
ALIGNMENT = 64
MAX_REQUEST_BYTES = 16 * 1024 * 1024

HEADER = struct.Struct("<4sBBHQQ")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
PAIR = struct.Struct("<II")
QUERY = struct.Struct("<HHI")
SLAB_META = struct.Struct("<HHIBBHQQ")
COMP_META = struct.Struct("<BBHIQQ")
SLAB_QUERY = struct.Struct("<IQQ")
PREFETCH_QUERY = struct.Struct("<BBHI")
STATS = struct.Struct("<I5Q")


class Opcode(IntEnum):
    HELLO = 1
    GET_EXPERTS = 2
    GET_ENGRAM = 3
    PREFETCH = 4
    GET_SLABS = 5
    PING = 255


class Dtype(IntEnum):
    U8 = 0
    U16 = 1
    U32 = 2
    I32 = 3
    F16 = 4
    BF16 = 5
    F32 = 6
    GGUF_RAW = 7


class Status(IntEnum):
    OK = 0
    ERR_BAD_REQUEST = 1
    ERR_NOT_FOUND = 2
    ERR_OUT_OF_RANGE = 3
    ERR_IO = 4
    ERR_CHECKSUM = 5


class ProtocolError(OSError):
    pass


class RemoteError(Exception):
    def __init__(self, status, opcode):
        self.status = Status(status)
        self.opcode = opcode
        super().__init__(f"TBMOE operation {opcode:#x}: {self.status.name}")


@dataclass(frozen=True)
class Header:
    opcode: int
    flags: int
    req_id: int
    payload_len: int

    def encode(self):
        return HEADER.pack(MAGIC, VERSION, self.opcode, self.flags, self.req_id, self.payload_len)

    @classmethod
    def decode(cls, data):
        if len(data) != HEADER.size:
            raise ProtocolError("invalid TBMOE header length")
        magic, version, *fields = HEADER.unpack(data)
        if magic != MAGIC or version != VERSION:
            raise ProtocolError("invalid TBMOE magic or version")
        return cls(*fields)


def align64(length):
    return (length + ALIGNMENT - 1) & -ALIGNMENT


def encode_frame(opcode, flags, req_id, payload=b""):
    header = Header(opcode, flags, req_id, len(payload)).encode()
    if flags & HAS_BLAKE3:
        hasher = new_hasher()
        hasher.update(header)
        hasher.update(payload)
        return b"".join((header, payload, hasher.digest()))
    return b"".join((header, payload))


def writable_bytes(dst):
    view = memoryview(dst)
    if view.readonly or not view.c_contiguous:
        raise ValueError("destination must be writable and C-contiguous")
    # NumPy rejects casting a zero-sized view with some multidimensional shapes.
    return view.cast("B") if view.nbytes else memoryview(bytearray())


def recv_exact(sock, dst):
    view = writable_bytes(dst)
    while view:
        count = sock.recv_into(view)
        if count == 0:
            raise EOFError("connection closed during TBMOE frame")
        view = view[count:]
