mod client;
mod ffi;
mod net;
mod nvme;
mod paged;
mod protocol;

use std::io;

#[derive(Debug)]
enum Error {
    Local(io::Error),
    Remote(u32, u8),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local(error) => error.fmt(f),
            Self::Remote(status, opcode) => {
                write!(f, "TBMOE opcode {opcode:#x}: remote status {status}")
            }
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Local(error)
    }
}

type Result<T> = std::result::Result<T, Error>;

fn invalid(message: impl Into<String>) -> Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

#[cfg(test)]
mod tests;
