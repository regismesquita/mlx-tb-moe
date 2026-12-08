use crate::{invalid, Error, Result};
use socket2::SockRef;
use std::io::{self, Read, Write};
use std::mem::MaybeUninit;
use std::net::TcpStream;

const HEADER_SIZE: usize = 24;
pub(crate) const MAX_REQUEST: usize = 16 * 1024 * 1024;
pub(crate) const MAX_DATA: usize = 512 * 1024 * 1024;
const MAX_RESPONSE: usize = MAX_DATA + 32 * 1024 * 1024;
pub(crate) const HASH: u16 = 1;
const ERROR: u16 = 2;
pub(crate) const FLAG_ACK_OR_DEDUPE: u16 = 4;
pub(crate) const HELLO: u8 = 1;
pub(crate) const EXPERTS: u8 = 2;
pub(crate) const ENGRAM: u8 = 3;
pub(crate) const PREFETCH: u8 = 4;
pub(crate) const SLABS: u8 = 5;
pub(crate) const PING: u8 = 255;

pub(crate) type Bytes<'a> = &'a mut [MaybeUninit<u8>];

pub(crate) unsafe fn initialized(bytes: &[MaybeUninit<u8>]) -> &[u8] {
    // All callers have already filled the complete slice by a successful read.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
}

pub(crate) fn align(value: usize) -> usize {
    value.next_multiple_of(64)
}

macro_rules! integer {
    ($fn:ident, $ty:ty) => {
        pub(crate) fn $fn(bytes: &[u8], at: usize) -> $ty {
            <$ty>::from_le_bytes(bytes[at..at + size_of::<$ty>()].try_into().unwrap())
        }
    };
}
integer!(u16_at, u16);
integer!(u32_at, u32);
integer!(u64_at, u64);

pub(crate) fn count_limit(count: usize, prefix: usize, width: usize) -> Result<u32> {
    if count > (MAX_REQUEST - prefix) / width {
        return Err(invalid("TBMOE request exceeds frame size limit"));
    }
    Ok(count as u32)
}

fn header(opcode: u8, flags: u16, id: u64, length: usize) -> [u8; HEADER_SIZE] {
    let mut bytes = [0; HEADER_SIZE];
    bytes[..5].copy_from_slice(b"TBMO\x01");
    bytes[5] = opcode;
    bytes[6..8].copy_from_slice(&flags.to_le_bytes());
    bytes[8..16].copy_from_slice(&id.to_le_bytes());
    bytes[16..].copy_from_slice(&(length as u64).to_le_bytes());
    bytes
}

pub(crate) fn send(
    mut stream: &TcpStream,
    opcode: u8,
    flags: u16,
    id: u64,
    payload: &[u8],
) -> Result<()> {
    let mut frame = Vec::with_capacity(HEADER_SIZE + payload.len() + 32);
    frame.extend(header(opcode, flags, id, payload.len()));
    frame.extend(payload);
    if flags & HASH != 0 {
        frame.extend(blake3::hash(&frame).as_bytes());
    }
    stream.write_all(&frame)?;
    Ok(())
}

pub(crate) fn recv_exact(stream: &SockRef<'_>, mut dest: Bytes<'_>) -> io::Result<()> {
    while !dest.is_empty() {
        match stream.recv(dest) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => dest = &mut dest[n..],
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

pub(crate) struct Response<'a> {
    stream: &'a TcpStream,
    remaining: usize,
    hasher: Option<blake3::Hasher>,
}

impl<'a> Response<'a> {
    pub(crate) fn open(mut stream: &'a TcpStream, opcode: u8, flags: u16, id: u64) -> Result<Self> {
        let mut bytes = [0; HEADER_SIZE];
        stream.read_exact(&mut bytes)?;
        let response_flags = u16_at(&bytes, 6);
        let len = u64_at(&bytes, 16);
        if &bytes[..5] != b"TBMO\x01"
            || bytes[5] != opcode
            || u64_at(&bytes, 8) != id
            || response_flags & !(HASH | ERROR) != 0
            || flags & HASH != response_flags & HASH
            || !(4..=MAX_RESPONSE as u64).contains(&len)
        {
            return Err(invalid("invalid TBMOE response header"));
        }
        let mut result = Self {
            stream,
            remaining: len as usize,
            hasher: (flags & HASH != 0).then(|| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(&bytes);
                hasher
            }),
        };
        let mut status = [0; 4];
        result.read(&mut status)?;
        let status = u32_at(&status, 0);
        if (status != 0) != (response_flags & ERROR != 0) || status > 5 {
            return Err(invalid("invalid TBMOE response status"));
        }
        if status != 0 {
            result.finish()?;
            return Err(Error::Remote(status, opcode));
        }
        Ok(result)
    }

    fn reserve(&mut self, size: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(size)
            .ok_or_else(|| invalid("TBMOE data exceeds advertised frame length"))?;
        Ok(())
    }

    fn read(&mut self, dest: &mut [u8]) -> Result<()> {
        self.reserve(dest.len())?;
        self.stream.read_exact(dest)?;
        if let Some(hasher) = &mut self.hasher {
            hasher.update(dest);
        }
        Ok(())
    }

    pub(crate) fn scatter(&mut self, dest: Bytes<'_>) -> Result<()> {
        self.reserve(dest.len())?;
        recv_exact(&SockRef::from(self.stream), dest)?;
        if let Some(hasher) = &mut self.hasher {
            // A successful recv_exact initialized every byte.
            hasher.update(unsafe { initialized(dest) });
        }
        Ok(())
    }

    pub(crate) fn number(&mut self) -> Result<usize> {
        let mut value = [0; 4];
        self.read(&mut value)?;
        Ok(u32_at(&value, 0) as usize)
    }

    pub(crate) fn take(&mut self, len: usize) -> Result<Vec<u8>> {
        if len > self.remaining {
            return Err(invalid("TBMOE metadata exceeds advertised frame length"));
        }
        let mut data = vec![0; len];
        self.read(&mut data)?;
        Ok(data)
    }

    pub(crate) fn pad(&mut self, offset: usize) -> Result<()> {
        let mut padding = [0; 64];
        let bytes = &mut padding[..align(offset) - offset];
        self.read(bytes)?;
        if bytes.iter().any(|&byte| byte != 0) {
            return Err(invalid("nonzero TBMOE alignment padding"));
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        if self.remaining != 0 {
            return Err(invalid("unexpected bytes in TBMOE response"));
        }
        if let Some(hasher) = self.hasher {
            let mut trailer = [0; 32];
            self.stream.read_exact(&mut trailer)?;
            if &trailer != hasher.finalize().as_bytes() {
                return Err(invalid("TBMOE BLAKE3 checksum mismatch"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_header_layout_and_padding() {
        assert_eq!(
            header(3, 5, 0x0807060504030201, 64),
            *b"TBMO\x01\x03\x05\x00\x01\x02\x03\x04\x05\x06\x07\x08\x40\0\0\0\0\0\0\0"
        );
        assert_eq!((align(64), align(65)), (64, 128));
    }
}
