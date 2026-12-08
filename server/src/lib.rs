pub mod gguf;
pub mod index;
pub mod net;
pub mod protocol;
pub mod safetensors;
pub mod server;

use std::io;

pub(crate) fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
