use crate::{invalid, Result};
use socket2::{Domain, Protocol, Socket, Type};
use std::ffi::CString;
use std::net::{Ipv6Addr, SocketAddr, SocketAddrV6, TcpStream, ToSocketAddrs};
use std::time::Duration;

pub(crate) fn resolve(endpoint: &str) -> Result<Vec<SocketAddr>> {
    if let Some((host, port)) = endpoint.strip_prefix('[').and_then(|s| s.split_once("]:")) {
        if let Some((ip, zone)) = host.split_once('%') {
            let ip: Ipv6Addr = ip
                .parse()
                .map_err(|_| invalid("invalid scoped IPv6 address"))?;
            let port = port.parse().map_err(|_| invalid("invalid endpoint port"))?;
            let scope = match zone.parse::<u32>() {
                Ok(index) => index,
                Err(_) => {
                    let name = CString::new(zone).map_err(|_| invalid("invalid interface name"))?;
                    // The CString remains live for the duration of this call.
                    let index = unsafe { libc::if_nametoindex(name.as_ptr()) };
                    if index == 0 {
                        return Err(invalid(format!("unknown interface: {zone}")));
                    }
                    index
                }
            };
            return Ok(vec![SocketAddrV6::new(ip, port, 0, scope).into()]);
        }
    }
    let addresses: Vec<_> = endpoint.to_socket_addrs()?.collect();
    if addresses.is_empty() {
        return Err(invalid("endpoint resolved to no addresses"));
    }
    Ok(addresses)
}

pub(crate) fn connect(addresses: &[SocketAddr], timeout: Duration) -> Result<TcpStream> {
    let mut last = invalid("no endpoint addresses");
    for &addr in addresses {
        let open = || -> std::io::Result<TcpStream> {
            let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))?;
            socket.set_nodelay(true)?;
            socket.set_read_timeout(Some(timeout))?;
            socket.set_write_timeout(Some(timeout))?;
            for set in [Socket::set_send_buffer_size, Socket::set_recv_buffer_size] {
                for mib in [16, 8, 4] {
                    if set(&socket, mib * 1024 * 1024).is_ok() {
                        break;
                    }
                }
            }
            socket.connect_timeout(&addr.into(), timeout)?;
            Ok(socket.into())
        };
        match open() {
            Ok(stream) => return Ok(stream),
            Err(error) => last = error.into(),
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_ipv4_ipv6_and_named_scope() {
        assert!(resolve("127.0.0.1:9555").unwrap()[0].is_ipv4());
        assert!(resolve("[::1]:9555").unwrap()[0].is_ipv6());
        let interface = if cfg!(target_os = "macos") {
            "lo0"
        } else {
            "lo"
        };
        let address = resolve(&format!("[fe80::a%{interface}]:9555")).unwrap()[0];
        let SocketAddr::V6(address) = address else {
            panic!("expected IPv6")
        };
        assert_ne!(address.scope_id(), 0);
        assert!(resolve("[fe80::a%nonexistent_tb_interface]:9555").is_err());
    }
}
