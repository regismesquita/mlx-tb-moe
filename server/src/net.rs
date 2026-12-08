use socket2::{Domain, Protocol, SockRef, Socket, Type};
use std::ffi::CString;
use std::io;
use std::net::{Ipv6Addr, SocketAddr, SocketAddrV6, TcpListener, TcpStream};

pub fn parse_addr(spec: &str) -> io::Result<SocketAddr> {
    if let Ok(addr) = spec.parse() {
        return Ok(addr);
    }
    let bad_addr = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid address: {spec}"),
        )
    };
    let (host, port) = spec
        .strip_prefix('[')
        .and_then(|s| s.split_once("]:"))
        .ok_or_else(bad_addr)?;
    let (ip, zone) = host.split_once('%').ok_or_else(bad_addr)?;
    let ip: Ipv6Addr = ip.parse().map_err(|_| bad_addr())?;
    let port = port.parse().map_err(|_| bad_addr())?;
    let scope = match zone.parse::<u32>() {
        Ok(scope) => scope,
        Err(_) => {
            let name = CString::new(zone).map_err(|_| bad_addr())?;
            // name is a valid, NUL-terminated interface name for the duration of the call.
            let scope = unsafe { libc::if_nametoindex(name.as_ptr()) };
            if scope == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown interface: {zone}"),
                ));
            }
            scope
        }
    };
    Ok(SocketAddrV6::new(ip, port, 0, scope).into())
}

fn tune_buffers(socket: &SockRef<'_>) {
    const MIB: usize = 1024 * 1024;
    for set in [Socket::set_send_buffer_size, Socket::set_recv_buffer_size] {
        for mib in [16, 8, 4] {
            if set(socket, mib * MIB).is_ok() {
                break;
            }
        }
    }
}

pub fn listen(addr: SocketAddr) -> io::Result<TcpListener> {
    let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    if addr.ip().is_unspecified() && addr.is_ipv6() {
        let _ = socket.set_only_v6(false);
    }
    tune_buffers(&SockRef::from(&socket));
    socket.bind(&addr.into())?;
    socket.listen(128)?;
    Ok(socket.into())
}

pub fn tune_stream(stream: &TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    tune_buffers(&SockRef::from(stream));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_stream_uses_nodelay_and_large_buffers() {
        let listener = listen(parse_addr("127.0.0.1:0").unwrap()).unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream, _) = listener.accept().unwrap();
        tune_stream(&stream).unwrap();
        assert!(stream.nodelay().unwrap());
        let socket = SockRef::from(&stream);
        assert!(socket.send_buffer_size().unwrap() >= 64 * 1024);
        assert!(socket.recv_buffer_size().unwrap() >= 64 * 1024);
    }

    #[test]
    fn ipv4_and_scoped_ipv6() {
        assert!(parse_addr("127.0.0.1:9555").unwrap().is_ipv4());
        assert_eq!(
            parse_addr("[fe80::a%7]:9555").unwrap(),
            "[fe80::a%7]:9555".parse().unwrap()
        );
        let loopback = if cfg!(target_os = "macos") {
            "lo0"
        } else {
            "lo"
        };
        let SocketAddr::V6(scoped) = parse_addr(&format!("[fe80::a%{loopback}]:9555")).unwrap()
        else {
            panic!("expected IPv6")
        };
        assert_ne!(scoped.scope_id(), 0);
        assert!(parse_addr("[fe80::a%no_such_tb_interface]:9555").is_err());
    }
}
