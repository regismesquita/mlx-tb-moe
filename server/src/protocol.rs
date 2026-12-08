use crate::invalid;
use serde::{Serialize, Serializer};
use std::io::{self, IoSlice, Read, Write};

pub const MAGIC: &[u8; 4] = b"TBMO";
pub const VERSION: u8 = 1;
pub const HEADER_SIZE: usize = 24;
pub const ALIGNMENT: usize = 64;
pub const HAS_BLAKE3: u16 = 1;
pub const ERROR_RESP: u16 = 2;
pub const DEDUPE: u16 = 4;
pub const ACK_REQ: u16 = 4;
pub const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Opcode {
    Hello = 1,
    GetExperts = 2,
    GetEngram = 3,
    Prefetch = 4,
    GetSlabs = 5,
    Ping = 255,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Dtype {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    I32 = 3,
    F16 = 4,
    BF16 = 5,
    F32 = 6,
    GgufRaw = 7,
}

impl Serialize for Dtype {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(*self as u8)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Status {
    Ok = 0,
    BadRequest = 1,
    NotFound = 2,
    OutOfRange = 3,
    Io = 4,
    Checksum = 5,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Header {
    pub opcode: u8,
    pub flags: u16,
    pub req_id: u64,
    pub payload_len: u64,
}

impl Header {
    pub fn encode(self) -> [u8; HEADER_SIZE] {
        let mut bytes = [0; HEADER_SIZE];
        bytes[..4].copy_from_slice(MAGIC);
        bytes[4] = VERSION;
        bytes[5] = self.opcode;
        bytes[6..8].copy_from_slice(&self.flags.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.req_id.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.payload_len.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8; HEADER_SIZE]) -> io::Result<Self> {
        if &bytes[..4] != MAGIC || bytes[4] != VERSION {
            return Err(invalid("invalid TBMOE magic or version"));
        }
        Ok(Self {
            opcode: bytes[5],
            flags: u16::from_le_bytes(bytes[6..8].try_into().unwrap()),
            req_id: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            payload_len: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        })
    }
}

pub fn read_request(reader: &mut impl Read, payload: &mut Vec<u8>) -> io::Result<(Header, bool)> {
    let mut bytes = [0; HEADER_SIZE];
    reader.read_exact(&mut bytes)?;
    let header = Header::decode(&bytes)?;
    if header.payload_len > MAX_REQUEST_BYTES as u64 {
        return Err(invalid("request exceeds frame size limit"));
    }
    payload.resize(header.payload_len as usize, 0);
    reader.read_exact(payload)?;
    let mut verified = true;
    if header.flags & HAS_BLAKE3 != 0 {
        let mut trailer = [0; 32];
        reader.read_exact(&mut trailer)?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes).update(payload);
        verified = hasher.finalize().as_bytes() == &trailer;
    }
    Ok((header, verified))
}

pub fn write_frame(writer: &mut impl Write, header: Header, segments: &[&[u8]]) -> io::Result<()> {
    debug_assert_eq!(
        header.payload_len,
        segments.iter().map(|s| s.len() as u64).sum::<u64>()
    );
    let bytes = header.encode();
    let digest = (header.flags & HAS_BLAKE3 != 0).then(|| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes);
        for segment in segments {
            hasher.update(segment);
        }
        hasher.finalize()
    });
    let mut vectors = Vec::with_capacity(segments.len() + 2);
    vectors.push(IoSlice::new(&bytes));
    vectors.extend(
        segments
            .iter()
            .filter(|s| !s.is_empty())
            .map(|s| IoSlice::new(s)),
    );
    if let Some(ref digest) = digest {
        vectors.push(IoSlice::new(digest.as_bytes()));
    }
    let mut pending = vectors.as_mut_slice();
    while !pending.is_empty() {
        let count = pending.len().min(64);
        match writer.write_vectored(&pending[..count]) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => IoSlice::advance_slices(&mut pending, n),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

pub fn align64(value: usize) -> usize {
    value.next_multiple_of(ALIGNMENT)
}

pub fn status_payload(status: Status) -> Vec<u8> {
    (status as u32).to_le_bytes().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_header_layout() {
        let header = Header {
            opcode: 3,
            flags: 5,
            req_id: 0x0807060504030201,
            payload_len: 64,
        };
        let expected = *b"TBMO\x01\x03\x05\x00\x01\x02\x03\x04\x05\x06\x07\x08\x40\0\0\0\0\0\0\0";
        assert_eq!(header.encode(), expected);
        assert_eq!(Header::decode(&expected).unwrap(), header);
        assert_eq!(align64(64), 64);
        assert_eq!(align64(65), 128);
    }

    #[test]
    fn segmented_checksum_roundtrip() {
        let header = Header {
            opcode: 5,
            flags: HAS_BLAKE3,
            req_id: 9,
            payload_len: 3,
        };
        let mut frame = Vec::new();
        write_frame(&mut frame, header, &[b"a", b"", b"bc", b""]).unwrap();
        let mut payload = Vec::new();
        assert_eq!(
            read_request(&mut &frame[..], &mut payload).unwrap(),
            (header, true)
        );
        assert_eq!(payload, b"abc");
        frame[HEADER_SIZE] ^= 0x80;
        assert!(!read_request(&mut &frame[..], &mut payload).unwrap().1);
    }
}
