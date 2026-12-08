use crate::client::{Client, Field, ServerStats};
use crate::ffi::*;
use crate::protocol::{self as p, u16_at, u32_at, u64_at, Bytes};
use std::io::{Read, Write};
use std::mem::MaybeUninit;
use std::net::{TcpListener, TcpStream};
use std::ptr;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

fn listen() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").unwrap()
}

fn request(mut socket: &TcpStream, opcode: u8) -> (u16, u64, Vec<u8>) {
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut header = [0; 24];
    socket.read_exact(&mut header).unwrap();
    assert_eq!(&header[..5], b"TBMO\x01");
    assert_eq!(header[5], opcode);
    let flags = u16_at(&header, 6);
    let mut body = vec![0; u64_at(&header, 16) as usize];
    socket.read_exact(&mut body).unwrap();
    if flags & p::HASH != 0 {
        let mut trailer = [0; 32];
        socket.read_exact(&mut trailer).unwrap();
        assert_eq!(
            blake3::Hasher::new()
                .update(&header)
                .update(&body)
                .finalize()
                .as_bytes(),
            &trailer
        );
    }
    (flags, u64_at(&header, 8), body)
}

fn expert_reply(payload: &[u8]) -> Vec<u8> {
    let count = u32_at(payload, 4) as usize;
    let layer = u16_at(payload, 0);
    let mut meta = vec![0; 4];
    meta.extend((count as u32).to_le_bytes());
    let mut data = Vec::new();
    for i in 0..count {
        let expert = u32_at(payload, 8 + i * 4);
        meta.extend(layer.to_le_bytes());
        meta.extend(0u16.to_le_bytes());
        meta.extend(expert.to_le_bytes());
        meta.extend([0, 0, 0, 0]);
        meta.extend((data.len() as u64).to_le_bytes());
        meta.extend(3u64.to_le_bytes());
        data.extend([expert as u8; 3]);
        data.resize(p::align(data.len()), 0);
    }
    meta.resize(p::align(meta.len()), 0);
    meta.extend(data);
    meta
}

#[test]
fn paged_prefetch_filters_residents_and_sends_without_ack() {
    let listener = listen();
    let endpoint = listener.local_addr().unwrap().to_string();
    let server = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        for expected in [2, 3] {
            let (flags, _, payload) = request(&socket, p::PREFETCH);
            assert_eq!(flags, 0);
            assert_eq!(u16_at(&payload, 2), 7);
            assert_eq!(u32_at(&payload, 4), 1);
            assert_eq!(u64_at(&payload, 8), expected);
        }
    });
    unsafe {
        let client = tb_client_create(endpoint.as_ptr(), endpoint.len(), 1, 2000, 1);
        let bank = tb_paged_bank_create(1, 4, 1, 0);
        assert!(!client.is_null() && !bank.is_null());
        let (mut slot, mut expert, mut miss_slot, mut count) = (0, 0, 0, 0);
        assert_eq!(
            tb_paged_bank_plan_and_pin(
                bank,
                0,
                &1,
                1,
                &mut slot,
                &mut expert,
                &mut miss_slot,
                &mut count
            ),
            0
        );
        assert_eq!(count, 1);
        assert_eq!(
            tb_paged_bank_commit_misses(bank, 0, &expert, &miss_slot, count),
            0
        );
        for ids in [&[1][..], &[1, 2], &[3, 1]] {
            assert_eq!(
                tb_paged_bank_prefetch_layer_async(bank, client, 0, 7, ids.as_ptr(), ids.len()),
                0
            );
        }
        server.join().unwrap();
        tb_paged_bank_destroy(bank);
        tb_client_destroy(client);
    }
}

#[test]
fn striped_scatter_uses_persistent_parallel_connections_and_blake3() {
    let listener = listen();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        let (ready, barrier) = mpsc::channel();
        let sockets: Vec<_> = (0..2).map(|_| listener.accept().unwrap().0).collect();
        thread::scope(|scope| {
            let gates: Vec<_> = sockets
                .into_iter()
                .map(|socket| {
                    let ready = ready.clone();
                    let (dial, run) = mpsc::channel();
                    scope.spawn(move || {
                        for _ in 0..2 {
                            let (flags, id, body) = request(&socket, p::EXPERTS);
                            assert_eq!(flags, p::HASH);
                            assert_eq!(u32_at(&body, 4), 2);
                            ready.send(()).unwrap();
                            run.recv_timeout(Duration::from_secs(3)).unwrap();
                            p::send(&socket, p::EXPERTS, flags, id, &expert_reply(&body)).unwrap();
                        }
                    });
                    dial
                })
                .collect();
            for _ in 0..2 {
                for _ in &gates {
                    barrier.recv_timeout(Duration::from_secs(3)).unwrap();
                }
                for gate in &gates {
                    gate.send(()).unwrap();
                }
            }
        });
    });
    let client = Client::new(&address.to_string(), 2, Duration::from_secs(3), true).unwrap();
    let field = Field {
        proj: 0,
        kind: 0,
        dtype: 0,
    };
    for ids in [[3, 5, 2, 1], [1, 0, 2, 6]] {
        let mut storage = [[MaybeUninit::new(0xff); 5]; 4];
        let mut buffers: Vec<Bytes<'_>> = storage.iter_mut().map(|x| &mut x[1..4]).collect();
        client.experts(7, 1, &ids, &[field], &mut buffers).unwrap();
        for (i, row) in storage.iter().enumerate() {
            assert_eq!(
                unsafe { p::initialized(row) },
                &[255, ids[i] as u8, ids[i] as u8, ids[i] as u8, 255]
            );
        }
    }
    assert_eq!(
        (client.stats().bytes_fetched, client.stats().fetch_calls),
        (24, 2)
    );
    server.join().unwrap();
}

#[test]
fn corrupted_scatter_rolls_back_bank_and_remote_status_keeps_connection() {
    let listener = listen();
    let address = listener.local_addr().unwrap().to_string();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let (flags, id, body) = request(&socket, p::EXPERTS);
        let reply = expert_reply(&body);
        let mut header = *b"TBMO\x01\x02\x01\x00\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";
        header[8..16].copy_from_slice(&id.to_le_bytes());
        header[16..].copy_from_slice(&(reply.len() as u64).to_le_bytes());
        assert_eq!(flags, p::HASH);
        socket.write_all(&header).unwrap();
        socket.write_all(&reply).unwrap();
        socket.write_all(&[0; 32]).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let (flags, id, body) = request(&socket, p::EXPERTS);
        p::send(&socket, p::EXPERTS, flags, id, &expert_reply(&body)).unwrap();
        let (flags, id, _) = request(&socket, p::EXPERTS);
        p::send(&socket, p::EXPERTS, flags | 2, id, &3u32.to_le_bytes()).unwrap();
        let (control, _) = listener.accept().unwrap();
        let (flags, id, _) = request(&control, p::PING);
        p::send(&control, p::PING, flags, id, &[0; 44]).unwrap();
    });
    unsafe {
        let client = tb_client_create(address.as_ptr(), address.len(), 1, 3000, 1);
        let bank = tb_paged_bank_create(1, 8, 1, 1);
        assert!(!client.is_null() && !bank.is_null());
        let mut weights = [0xffu8; 4];
        let fields = [SlotField {
            field: Field {
                proj: 0,
                kind: 0,
                dtype: 0,
            },
            data: weights.as_mut_ptr(),
            len: weights.len(),
            stride: 4,
            nbytes: 3,
        }];
        let mut slot = u32::MAX;
        let ensure = |slot: &mut u32| {
            tb_paged_ensure_and_fetch(bank, client, 0, 7, &5, 1, fields.as_ptr(), 1, slot)
        };
        assert_eq!(ensure(&mut slot), -1);
        assert_eq!(slot, u32::MAX);
        let mut message = [0u8; 128];
        let n = tb_client_last_error(client, message.as_mut_ptr(), message.len());
        assert!(std::str::from_utf8(&message[..n])
            .unwrap()
            .contains("checksum mismatch"));
        assert_eq!(ensure(&mut slot), 0);
        assert_eq!((slot, weights), (0, [5, 5, 5, 255]));
        let mut stats = crate::paged::BankStats::default();
        assert_eq!(tb_paged_bank_stats(bank, &mut stats), 0);
        assert_eq!(
            (
                stats.hits,
                stats.misses,
                stats.bytes_fetched,
                stats.fetch_calls
            ),
            (0, 2, 3, 1)
        );
        assert_eq!(tb_paged_bank_unpin(bank, 0, &slot, 1), 0);

        let overlapping = [
            Buffer {
                data: weights.as_mut_ptr(),
                len: 3,
            },
            Buffer {
                data: weights.as_mut_ptr().add(1),
                len: 3,
            },
        ];
        assert_eq!(
            tb_client_get_experts_scatter(
                client,
                7,
                1,
                [9, 8].as_ptr(),
                2,
                &fields[0].field,
                1,
                overlapping.as_ptr(),
                2
            ),
            -1
        );
        assert_eq!(
            tb_client_get_experts_scatter(client, 7, 1, &9, 1, ptr::null(), 0, ptr::null(), 0),
            3
        );
        assert_eq!(tb_client_ping_stats(client, &mut ServerStats::default()), 0);
        tb_paged_bank_destroy(bank);
        tb_client_destroy(client);
    }
    server.join().unwrap();
}
