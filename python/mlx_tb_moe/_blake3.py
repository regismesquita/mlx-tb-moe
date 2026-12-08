"""Unkeyed BLAKE3 for installations without the optional native extension."""

import struct

_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
       0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_WORDS = struct.Struct("<16I")
_START, _END, _PARENT, _ROOT = 1, 2, 4, 8
_MASK = 0xFFFFFFFF


def _ror(x, n):
    return (x >> n) | ((x << (32 - n)) & _MASK)


def _mix(s, a, b, c, d, x, y):
    s[a] = (s[a] + s[b] + x) & _MASK
    s[d] = _ror(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _MASK
    s[b] = _ror(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + y) & _MASK
    s[d] = _ror(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _MASK
    s[b] = _ror(s[b] ^ s[c], 7)


def _output(cv, words, counter, length, flags):
    s = [*cv, *_IV[:4], counter & _MASK, counter >> 32, length, flags]
    for _ in range(7):
        _mix(s, 0, 4, 8, 12, words[0], words[1])
        _mix(s, 1, 5, 9, 13, words[2], words[3])
        _mix(s, 2, 6, 10, 14, words[4], words[5])
        _mix(s, 3, 7, 11, 15, words[6], words[7])
        _mix(s, 0, 5, 10, 15, words[8], words[9])
        _mix(s, 1, 6, 11, 12, words[10], words[11])
        _mix(s, 2, 7, 8, 13, words[12], words[13])
        _mix(s, 3, 4, 9, 14, words[14], words[15])
        words = tuple(words[i] for i in _PERM)
    return tuple(s[i] ^ s[i + 8] for i in range(8))


def _chunk(data, number):
    cv = _IV
    start = 0
    flags = _START
    while start + 64 < len(data):
        cv = _output(cv, _WORDS.unpack_from(data, start), number, 64, flags)
        flags = 0
        start += 64
    last = bytes(data[start:])
    return cv, _WORDS.unpack(last.ljust(64, b"\0")), number, len(last), flags | _END


def _parent(left, right):
    return _IV, left + right, 0, 64, _PARENT


class Blake3:
    def __init__(self):
        self._number = 0
        self._chunk = bytearray()
        self._stack = []

    def update(self, data):
        data = memoryview(data).cast("B")
        while data:
            if len(self._chunk) == 1024:
                cv = _output(*_chunk(self._chunk, self._number))
                self._number += 1
                completed = self._number
                while completed % 2 == 0:
                    cv = _output(*_parent(self._stack.pop(), cv))
                    completed //= 2
                self._stack.append(cv)
                self._chunk.clear()
            size = min(len(data), 1024 - len(self._chunk))
            self._chunk.extend(data[:size])
            data = data[size:]

    def digest(self):
        node = _chunk(self._chunk, self._number)
        for left in reversed(self._stack):
            node = _parent(left, _output(*node))
        cv, words, _, length, flags = node
        return struct.pack("<8I", *_output(cv, words, 0, length, flags | _ROOT))
