use serde_json::{json, Map, Value};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tb_weight_srv::{
    index::WeightIndex,
    net,
    protocol::{self, Header, Status, ACK_REQ, DEDUPE, ERROR_RESP, HAS_BLAKE3},
    server,
};

static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!(
                "test-fixture-{}-{}",
                std::process::id(),
                NEXT_TMP.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn save_safe(path: &Path, entries: &[(&str, &str, &[u64], &[u8])]) {
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            (*name).into(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = fs::File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.write_all(&data).unwrap();
}

fn safe_fixture(root: &Path) {
    let a = "language_model.layers.2.ffn.experts.w1.weight";
    let b = "model.layers.2.mlp.switch_mlp.up_proj.weight";
    let c = "model.layers.2.mlp.experts.down_proj.weight";
    let d = "language_model.layers.7.engram.embed.weight";
    let e = "some.unrelated.weight";
    save_safe(
        &root.join("a.safetensors"),
        &[
            (a, "U8", &[3, 1, 2], &[1, 2, 3, 4, 5, 6]),
            (e, "I32", &[1], &[1, 2, 3, 4]),
        ],
    );
    save_safe(
        &root.join("b.safetensors"),
        &[
            (b, "U8", &[3, 1, 2], &[11, 12, 13, 14, 15, 16]),
            (c, "U8", &[3, 1, 2], &[21, 22, 23, 24, 25, 26]),
            (d, "U8", &[4, 2], &[0, 1, 10, 11, 20, 21, 30, 31]),
        ],
    );
    fs::write(root.join("model.safetensors.index.json"), json!({"weight_map": {
        a:"a.safetensors", b:"b.safetensors", c:"b.safetensors", d:"b.safetensors", e:"a.safetensors"
    }}).to_string()).unwrap();
}

fn gg_string(dst: &mut Vec<u8>, value: &str) {
    dst.extend((value.len() as u64).to_le_bytes());
    dst.extend(value.as_bytes());
}

fn save_gguf(path: &Path, entries: &[(&str, u32, &[u64], &[u8])], metadata: bool) {
    let mut header = b"GGUF\x03\0\0\0".to_vec();
    header.extend((entries.len() as u64).to_le_bytes());
    header.extend(u64::from(if metadata { 14u32 } else { 0 }).to_le_bytes());
    let alignment = if metadata { 64 } else { 32 };
    if metadata {
        gg_string(&mut header, "general.alignment");
        header.extend(4u32.to_le_bytes());
        header.extend((alignment as u32).to_le_bytes());
        for ty in 0u32..=12 {
            gg_string(&mut header, &format!("meta_{ty}"));
            header.extend(ty.to_le_bytes());
            match ty {
                8 => gg_string(&mut header, "hello"),
                9 => {
                    header.extend(9u32.to_le_bytes());
                    header.extend(1u64.to_le_bytes());
                    header.extend(8u32.to_le_bytes());
                    header.extend(2u64.to_le_bytes());
                    gg_string(&mut header, "a");
                    gg_string(&mut header, "b");
                }
                _ => header.extend_from_slice(
                    &[0; 8][..match ty {
                        0 | 1 | 7 => 1,
                        2 | 3 => 2,
                        4..=6 => 4,
                        _ => 8,
                    }],
                ),
            }
        }
    }
    let mut data = Vec::new();
    for (name, ty, shape, bytes) in entries {
        data.resize(data.len().next_multiple_of(alignment), 0);
        gg_string(&mut header, name);
        header.extend((shape.len() as u32).to_le_bytes());
        for dim in *shape {
            header.extend(dim.to_le_bytes());
        }
        header.extend(ty.to_le_bytes());
        header.extend((data.len() as u64).to_le_bytes());
        data.extend_from_slice(bytes);
    }
    header.resize(header.len().next_multiple_of(alignment), 0);
    header.extend(data);
    fs::write(path, header).unwrap();
}

fn gg_fixture(root: &Path) {
    save_gguf(
        &root.join("model-00001-of-00002.gguf"),
        &[
            ("blk.2.ffn_gate_exps.weight", 39, &[32, 1, 3], &[1; 51]),
            ("some.unrelated.weight", 26, &[1], &[1, 2, 3, 4]),
        ],
        true,
    );
    save_gguf(
        &root.join("model-00002-of-00002.gguf"),
        &[
            ("blk.2.ffn_up_exps.weight", 39, &[32, 1, 3], &[2; 51]),
            ("blk.2.ffn_down_exps.weight", 39, &[32, 1, 3], &[3; 51]),
            (
                "blk.7.engram_embd.weight",
                24,
                &[2, 4],
                &[0, 1, 10, 11, 20, 21, 30, 31],
            ),
        ],
        false,
    );
}

fn rpc(
    stream: &mut TcpStream,
    opcode: u8,
    flags: u16,
    payload: &[u8],
    req_id: u64,
) -> (Header, Vec<u8>) {
    protocol::write_frame(
        stream,
        Header {
            opcode,
            flags,
            req_id,
            payload_len: payload.len() as u64,
        },
        &[payload],
    )
    .unwrap();
    let mut reply = Vec::new();
    let (header, verified) = protocol::read_request(stream, &mut reply)
        .unwrap_or_else(|e| panic!("opcode {opcode:#x}, request {req_id}: {e}"));
    assert!(verified);
    assert_eq!((header.opcode, header.req_id), (opcode, req_id));
    (header, reply)
}

fn u32_at(data: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(data[n..n + 4].try_into().unwrap())
}

fn u64_at(data: &[u8], n: usize) -> u64 {
    u64::from_le_bytes(data[n..n + 8].try_into().unwrap())
}

fn error(stream: &mut TcpStream, opcode: u8, request: &[u8], status: Status) {
    let (h, response) = rpc(stream, opcode, HAS_BLAKE3, request, 777);
    assert_eq!(h.flags, HAS_BLAKE3 | ERROR_RESP);
    assert_eq!(response, protocol::status_payload(status));
}

fn with_server(index: WeightIndex, test: impl FnOnce(&mut TcpStream)) {
    let listener = net::listen(net::parse_addr("127.0.0.1:0").unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    let stop = AtomicBool::new(false);
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    thread::scope(|scope| {
        let stop = &stop;
        let worker = scope.spawn(move || server::run(listener, Arc::new(index), stop).unwrap());
        let guard = StopOnDrop(stop);
        let mut stream = TcpStream::connect(address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream.set_nodelay(true).unwrap();
        test(&mut stream);
        drop(guard);
        worker.join().unwrap();
        assert_eq!(stream.read(&mut [0]).unwrap(), 0);
    });
}

fn check_roundtrip(index: WeightIndex, format: &str) {
    with_server(index, |stream| {
        let (_, hello) = rpc(stream, 1, HAS_BLAKE3, &[0; 4], 1);
        assert_eq!(u32_at(&hello, 4) as usize, hello.len() - 8);
        let manifest: Value = serde_json::from_slice(&hello[8..]).unwrap();
        assert_eq!(manifest["format"], format);
        assert_eq!(manifest["shards"].as_array().unwrap().len(), 2);
        assert_eq!(manifest["layers"][0]["num_experts"], 3);
        assert_eq!(manifest["engram_tables"][0]["layer_id"], 7);

        let experts = [2, 0, 7, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
        let (header, reply) = rpc(stream, 2, HAS_BLAKE3, &experts, 2);
        assert_eq!(header.flags, HAS_BLAKE3);
        assert_eq!(u32_at(&reply, 4), 6);
        assert_eq!(reply.len(), 192 + 6 * 64);
        for (i, expected) in [(0, 5), (1, 15), (2, 25), (3, 1), (4, 11), (5, 21)] {
            let at = 8 + i * 28;
            assert_eq!(u32_at(&reply, at + 4), if i < 3 { 2 } else { 0 });
            assert_eq!(u64_at(&reply, at + 12), (i * 64) as u64);
            let len = if format == "gguf" { 17 } else { 2 };
            assert_eq!(u64_at(&reply, at + 20), len as u64);
            let first = 192 + i * 64;
            if format == "gguf" {
                assert_eq!(&reply[first..first + len], &[(i % 3 + 1) as u8; 17]);
                assert_eq!(reply[at + 9], 7);
            } else {
                assert_eq!(&reply[first..first + len], &[expected, expected + 1]);
                assert_eq!(reply[at + 9], 0);
            }
            assert!(reply[first + len..first + 64].iter().all(|&b| b == 0));
        }

        let mut engram = vec![0, 0, 1, 0, 3, 0, 0, 0];
        for id in [3u64, 1, 3] {
            engram.extend(id.to_le_bytes());
        }
        let (_, rows) = rpc(stream, 3, 0, &engram, 3);
        assert_eq!(u64_at(&rows, 24), 6);
        assert_eq!(&rows[64..70], &[30, 31, 10, 11, 30, 31]);
        let (_, rows) = rpc(stream, 3, DEDUPE, &engram, 4);
        assert_eq!(u64_at(&rows, 24), 4);
        assert_eq!(&rows[64..68], &[30, 31, 10, 11]);

        let key = manifest["tensors"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["key"] == "some.unrelated.weight")
            .unwrap()["key_id"]
            .as_u64()
            .unwrap() as u32;
        let mut scatter = 2u32.to_le_bytes().to_vec();
        for (offset, len) in [(1u64, 2u64), (0, 1)] {
            scatter.extend(key.to_le_bytes());
            scatter.extend(offset.to_le_bytes());
            scatter.extend(len.to_le_bytes());
        }
        let (_, slabs) = rpc(stream, 5, 0, &scatter, 5);
        assert_eq!((u64_at(&slabs, 8), u64_at(&slabs, 16)), (0, 2));
        assert_eq!(&slabs[64..], &[2, 3, 1]);
        let mut with_empty = 1u32.to_le_bytes().to_vec();
        with_empty.extend(key.to_le_bytes());
        with_empty.extend(4u64.to_le_bytes());
        with_empty.extend(0u64.to_le_bytes());
        assert_eq!(rpc(stream, 5, 0, &with_empty, 55).1.len(), 64);

        let prefetch = [0, 0, 2, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(rpc(stream, 4, ACK_REQ, &prefetch, 6).1, [0; 4]);
        let prefetch_header = Header {
            opcode: 4,
            flags: 0,
            req_id: 7,
            payload_len: prefetch.len() as u64,
        };
        protocol::write_frame(stream, prefetch_header, &[&prefetch]).unwrap();
        let (_, stats) = rpc(stream, 255, 0, &[], 8);
        assert_eq!(stats.len(), 44);
        assert_eq!(
            [u64_at(&stats, 12), u64_at(&stats, 20), u64_at(&stats, 28)],
            [1, 2, 2]
        );
        assert_eq!(u64_at(&stats, 4), if format == "gguf" { 115 } else { 25 });

        error(stream, 87, &[], Status::BadRequest);
        error(stream, 1, &[1], Status::BadRequest);
        error(stream, 2, &[99, 0, 7, 0, 0, 0, 0, 0], Status::NotFound);
        error(
            stream,
            2,
            &[2, 0, 7, 0, 1, 0, 0, 0, 3, 0, 0, 0],
            Status::OutOfRange,
        );
        error(stream, 5, &[1, 0, 0, 0], Status::BadRequest);
        let header = Header {
            opcode: 255,
            flags: HAS_BLAKE3,
            req_id: 9,
            payload_len: 0,
        };
        stream.write_all(&header.encode()).unwrap();
        stream.write_all(&[0; 32]).unwrap();
        let mut reply = Vec::new();
        assert!(protocol::read_request(stream, &mut reply).unwrap().1);
        assert_eq!(reply, protocol::status_payload(Status::Checksum));
    });
}

#[test]
fn multi_shard_safetensors_mmap_and_scan() {
    let fixture = Fixture::new();
    safe_fixture(&fixture.0);
    let path = fixture.0.join("model.safetensors.index.json");
    check_roundtrip(WeightIndex::open(&path, true).unwrap(), "safetensors");
    fs::remove_file(path).unwrap();
    assert_eq!(
        WeightIndex::open(&fixture.0, false)
            .unwrap()
            .manifest
            .tensors
            .len(),
        5
    );
    assert_eq!(
        WeightIndex::open(fixture.0.join("a.safetensors"), false)
            .unwrap()
            .manifest
            .tensors
            .len(),
        2
    );
}

#[test]
fn multi_shard_gguf_pread_and_numbered_siblings() {
    let fixture = Fixture::new();
    gg_fixture(&fixture.0);
    check_roundtrip(
        WeightIndex::open(fixture.0.join("model-00002-of-00002.gguf"), false).unwrap(),
        "gguf",
    );
    assert_eq!(
        WeightIndex::open(&fixture.0, true)
            .unwrap()
            .manifest
            .tensors
            .len(),
        5
    );
}

#[test]
fn positional_read_failure_is_reported() {
    let fixture = Fixture::new();
    safe_fixture(&fixture.0);
    let index = WeightIndex::open(&fixture.0, false).unwrap();
    fs::File::options()
        .write(true)
        .open(fixture.0.join("a.safetensors"))
        .unwrap()
        .set_len(0)
        .unwrap();
    with_server(index, |stream| {
        error(stream, 2, &[2, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0], Status::Io);
    });
}

#[test]
fn malformed_checkpoints_rejected() {
    let fixture = Fixture::new();
    safe_fixture(&fixture.0);
    fs::write(
        fixture.0.join("model.safetensors.index.json"),
        r#"{"weight_map":{"bad":"../outside.safetensors"}}"#,
    )
    .unwrap();
    assert!(WeightIndex::open(&fixture.0, true).is_err());
    let path = fixture.0.join("broken.gguf");
    fs::write(&path, b"GGUF\x02\0\0\0").unwrap();
    assert!(WeightIndex::open(path, true).is_err());
}
