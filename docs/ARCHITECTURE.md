# `mlx-tb-moe` Architecture: Rust Thunderbolt 4 Expert & Engram Server + MLX SGLang-Style Paged Experts

> **Experimental / Autonomously Generated:** This architecture blueprint and the accompanying codebase were autonomously designed, implemented, and benchmarked by AI coding agents as an exploratory Apple Silicon systems experiment.

**Target Link:** Dedicated point-to-point Thunderbolt 4 (`bridge0` IPv6 link-local) between a storage/weight-serving Mac (32 GiB RAM + external NVMe) and an inference Mac (64 GiB Unified Memory, Apple MLX Metal).  
**Measured TB4 Link Baseline (`tools/tbxfer`):** **`0.465 ms` RTT**, **`2.103 GB/s` (`16.83 Gbps`) sustained verified wire** (with NEON BLAKE3), **`3.571 GB/s` (`28.57 Gbps`) burst**; **`4.392 GB/s` (`35.13 Gbps`)** on batched `TBMOE v1` expert bursts from server RAM cache.

---

## 1. Target Model Dimensions & Byte Budgets (`DeepSeek-V4.1-Flash-1017-oQ4e-mtp`)

### 1.1 Architecture Parameters (`deepseek_v41`)

| Parameter | Exact Value | Notes |
|---|---:|---|
| `architectures` / `model_type` | `DeepseekV41ForCausalLM` / `deepseek_v41` | 40-layer Causal Encoder-Decoder (20 encoder + 20 decoder) + Vision encoder |
| `num_hidden_layers` | `40` | Layers `0..39`; global KV source layers `[2, 8, 14, 20]`, indexer layers `[2, 8, 14, 20, 24, 28, 32, 36]` |
| `hidden_size` / `moe_intermediate_size` | `5120` / `2304` | `swiglu_limit = 10.0`, `hidden_act = silu`, `hc_mult = 4` (mHC) |
| `vocab_size` / `max_position_embeddings` | `129,280` / `1,048,576` | YaRN factor 16 (base `65,536`) |
| `n_routed_experts` / `n_shared_experts` | `384` / `1` | Per MoE layer (`40 × 384 = 15,360` total routed experts) |
| `num_experts_per_tok` (`top_k`) | `6` | `scoring_func = sqrtsoftplus`, `topk_method = noaux_tc`, `routed_scaling_factor = 1.5` |
| `engram_layer_ids` | `[1, 14]` | 2 sparse $O(1)$ conditional memory tables |
| `engram_num_embeddings` | `[384,006,168, 384,016,682]` | Total `768,022,850` rows (~`196.6B` logical Engram parameters) |
| `engram_max_ngram_size` / `engram_n_heads` / `engram_head_dim` | `4` / `8` / `256` | Lookups per token per table: `3` n-gram orders (`2,3,4`) × `8` heads = **`24` rows/token/table** |
| `num_nextn_predict_layers` (`DSpark` MTP) | `3` | Target layers `[37, 38, 39]`, `dspark_block_size = 5`, `128` routed experts, `top_k = 3` |

### 1.2 Exact Byte Breakdown (`mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp`, `432.04 GB`, `82` Shards)

1. **Dense Backbone + Attention + Shared Experts + `DSpark` MTP (Pinned in Unified RAM):**
   - Total size: **`20.37 GB` (`18.97 GiB`)** — fits comfortably inside a 64 GiB Mac with room left for hot experts and KV cache.
   - Distributed across `49` mixed dense+expert shards (`00003..00082`).
2. **Routed Experts (`40 × 384 = 15,360` experts, `mxfp4`, `group_size=32`, no biases):**
   - `w1` (`U32 [2304, 640]` + `U8 [2304, 160]`): `6,266,880 B`
   - `w3` (`U32 [2304, 640]` + `U8 [2304, 160]`): `6,266,880 B`
   - `w2` (`U32 [5120, 288]` + `U8 [5120, 72]`): `6,266,880 B`
   - **Total per routed expert:** **`18,800,640 B` (`17.93 MiB`)**
   - **All `15,360` routed experts:** **`288.78 GB` (`268.95 GiB`)** across shards `00003..00082` (`80` shards = `309.2 GB` / `288.0 GiB` combined with dense weights).
3. **Engram Tables (`layers [1, 14]`, 4-bit `affine`, `group_size=32`, shards `00001` & `00002`):**
   - `embed.weight` (`128 B/row`) + `embed.scales` (`16 B/row`) + `embed.biases` (`16 B/row`) = **`160 B/row`**.
   - **Per-token lookup (`24` rows):** **`3,840 B` (`3.75 KiB`)** per table — **`~0.173 ms` p50** over Thunderbolt 4, permanently offloading **`122.88 GB`** from the inference Mac!

---

## 2. Three-Tier Paged-Experts & Remote Engram Hierarchy

Inspired by **SGLang's Paged Experts (`--enable-paged-experts`)** virtual-memory architecture, implemented natively for Apple MLX unified memory with a zero-GIL Rust `cdylib` client (`client-rs/`) and multi-shard Rust weight server (`server/`):

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ TIER 0: Inference Mac (64 GiB Unified Memory, MLX Metal @ 400 GB/s)        │
│  ├─ Dense Backbone + Attention + Shared Experts + DSpark MTP (~19.0 GiB)   │
│  ├─ Active KV Cache + Metal Scratch (~3–5 GiB)                             │
│  └─ SGLang-Style Paged-Experts Slot-Bank:                                  │
│       • Fixed pre-allocated [K_slots, ...] tensors per layer (0 allocs)    │
│       • O(1) Page Table in Rust: expert_to_slot[E], slot_to_expert[K]      │
│       • Pluggable eviction: SLRU (winner) / LRU / LFU + active-batch pin   │
│       • Hit path: remap -> native fused mx.gather_qmm (0 mx.eval stalls!)  │
│       • Miss path: zero-GIL scatter recv_into evicted slot -> gather_qmm   │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ miss
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ TIER 1: Inference Mac Local NVMe (6 GB/s Internal SSD)                     │
│  ├─ Mode B: Bounded async Rust NvmeSlabCache (O(1) LRU index, hard cap)    │
│  └─ Mode C: OMLX_TB4_LOCAL_FIRST=1 (shards 00003..00082 native direct DMA) │
│             + 32 GB persistent paged SSD KV prefix cache (6–17 ms restore) │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ miss (or Engram 3.75 KiB @ 0.173 ms)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ TIER 2: Storage Mac Rust `tb-weight-srv` (IPv6 %bridge0 TCP :9555)         │
│  ├─ Multi-shard Safetensors + GGUF v3 index (mmap + pread + rayon pool)    │
│  ├─ 32 GiB Unified RAM OS Page Cache (hot shards & Engram pages warm)      │
│  ├─ External NVMe storage holding full 432 GB checkpoint                   │
│  └─ Serves GET_EXPERTS, GET_ENGRAM (O(1) gather), GET_SLABS, PREFETCH      │
└────────────────────────────────────────────────────────────────────────────┘
```

### Key Virtual-Memory & Performance Design Details
1. **Fixed Pre-Allocated `[K_slots, ...]` Slot-Bank:** Eliminates per-token Metal allocations and heap fragmentation.
2. **Deferred Slot-Reader Synchronization:** Cache hits execute with **zero `mx.eval()` barriers**; GPU flushes occur strictly before overwriting a victim slot that still has an un-evaluated GPU reader, and completed prior-layer readers release automatically after the next layer's routing sync.
3. **Zero-GIL Rust Client (`client-rs/` → `libtbmoe_client.dylib`):** Exposes a small C ABI (`ctypes`) providing a persistent multi-stream TCP pool, dedicated fire-and-forget `PREFETCH` socket, direct `*mut u8` scatter `recv_into`, native Rust `O(1)` SLRU/LRU/LFU page table, native Rust `blake3`, and a 24-thread-safe bounded async `NvmeSlabCache`.
4. **Zero-Mutation `oMLX` Integration (`scripts/launch_omlx_tb4.py`):** Installs scoped in-memory hooks on `omlx`'s `deepseek_v41` loader (`TensorFile`, `ExpertOffloadPlan`, `residency`, `model_discovery`) without modifying installed site-packages. With `OMLX_TB4_LOCAL_FIRST=1`, any shard present on local NVMe delegates directly to native `oMLX` DMA while missing shards (`00001`–`00002` Engram) transparently stream over Thunderbolt 4.

---

## 3. Binary Wire Protocol (`TBMOE v1`)

Zero HTTP, zero JSON on the hot path, zero TLS overhead, and 64-byte payload alignment for direct `recv_into` into unified memory.

### 3.1 Transport & Socket Tuning
- **Endpoint:** IPv6 link-local with interface scope ID (`[fe80::<server-ipv6>%bridge0]:9555`, resolved via `libc::if_nametoindex`) or IPv4 (`127.0.0.1:9555` for loopback).
- **Socket Options:** `TCP_NODELAY = 1`, `SO_SNDBUF`/`SO_RCVBUF` auto-tuned (`16 MiB → 8 MiB → 4 MiB` graceful fallback).
- **Connections:** Pooled persistent TCP streams (`4–8` parallel streams for expert bursts) + dedicated fire-and-forget connection for `PREFETCH`.

### 3.2 Frame Envelope (24-Byte Little-Endian Header)

```text
Offset  Size  Type    Field
0       4     [u8;4]  magic        b"TBMO" (0x4F4D4254 LE)
4       1     u8      version      1
5       1     u8      opcode       Request/Response opcode
6       2     u16     flags        bit0=HAS_BLAKE3 (32B trailer), bit1=ERROR_RESP, bit2=DEDUPE/ACK
8       8     u64     req_id       Monotonic request ID
16      8     u64     payload_len  Payload byte length following header
```

### 3.3 Opcodes

| Opcode | Name | Purpose |
|---:|---|---|
| `0x01` | `HELLO / MANIFEST` | Returns UTF-8 JSON model manifest (`safetensors` or `gguf`, layers, expert slab descriptors, Engram tables, shard headers) |
| `0x02` | `GET_EXPERTS` | Batched multi-expert fetch for `(layer_id, proj_mask, expert_ids[])`, 64B-aligned contiguous slabs |
| `0x03` | `GET_ENGRAM` | Batched $O(1)$ scattered row gather for `(table_id, comp_mask, row_indices[])` (`weight`, `scales`, `biases`) |
| `0x04` | `PREFETCH` | Fire-and-forget `madvise(MADV_WILLNEED)` / page-cache warming on the storage server |
| `0x05` | `GET_SLABS` | Arbitrary `(key_id, byte_offset, nbytes)` slab scatter-gather (drop-in for `oMLX` `ExpertOffloadPlan.read_into` and whole-tensor dense loads) |
| `0xFF` | `PING / STATS` | Live server telemetry (`bytes_served`, `expert_reqs`, `engram_reqs`, `prefetch_reqs`, `avg_pread_us`) |

---

## 4. Repository Layout

```text
mlx-tb-moe/
├── README.md                       # Narrative walkthrough, benchmarks, comparisons & quickstart
├── LICENSE                         # MIT License
├── docs/
│   ├── ARCHITECTURE.md             # This protocol & systems architecture document
│   └── BENCHMARK_RESULTS.md        # Complete experimental results (TB4, 35B, 748B, WebChat)
├── server/                         # Rust `tb-weight-srv` (safetensors + GGUF v3 weight server)
├── client-rs/                      # Rust `cdylib` (`libtbmoe_client`) zero-GIL paged client + NVMe cache
├── tools/tbxfer/                   # Pure Rust parallel BLAKE3-verified TB4 file transfer CLI
├── python/                         # `mlx_tb_moe` Python/MLX package, `omlx_adapter`, & `bench_tb4.py`
├── scripts/
│   └── launch_omlx_tb4.py          # Non-destructive in-memory oMLX 0.8.5 TB4 / Mode C launcher
├── bench/
│   ├── bench_qwen4_paged.py        # 40-layer Qwen4-35B-A3B ablation harness (parity + tok/s)
│   └── run_dsv41_bench.py          # DeepSeek-V4.1-Flash decode, prefill sweep & tool-call suite
└── webchat/                        # Zero-dependency local WebChat with model-swap search & SSD KV cache
```
