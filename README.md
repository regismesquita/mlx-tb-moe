# `mlx-tb-moe` — Running a 748B 4-Bit MoE on a 64 GiB Mac Over Thunderbolt 4

> **Autonomously Generated Experiment:** This entire repository — Rust weight server, zero-GIL Rust FFI client, SGLang-style MLX Paged Experts engine, Thunderbolt 4 file transfer utility, benchmark harnesses, local model-swapping WebChat, and all benchmark analysis — was **autonomously designed, implemented, debugged, and benchmarked by AI agents** as an exploratory systems experiment. It is shared as a reproducible research artifact and engineering story, not production software.

Can a **64 GiB Apple M1 Max laptop** run a **748-billion-parameter 4-bit Mixture-of-Experts model** (`mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp`, **`432.04 GB`** across `82` shards) at usable interactive speeds — **without** dropping to 2-bit quantization and **without** cramming `432 GB` onto the laptop's SSD?

This repo is the story and working Rust + Python/MLX code from trying to answer that question over a single **Thunderbolt 4 cable** between two Macs.

---

## The Short Version (Headline Numbers)

| Experiment (64 GiB M1 Max Inference ↔ 32 GiB M4 Storage over TB4) | Decode `tok/s` | TPOT (`ms/tok`) | Prefill `tok/s` | TTFT | Wire / Cache Highlight |
|---|---:|---:|---:|---:|---|
| **Raw TB4 `TBMOE v1` Wire (`6 × 17.93 MiB` `mxfp4` slabs)** | — | — | — | — | **`4.392 GB/s` (`35.13 Gbps`)**, **`0.173 ms`** Engram p50, **`0.0`** max diff |
| **`Qwen4-35B-A3B` (`40L × 256E`, `12.5%` RAM) — Naive Unpaged TB4** | `3.47` | `288 ms` | `3.1` | `41.5 s` | `0.0%` hit, `0` token mismatches |
| **`Qwen4-35B-A3B` (`12.5%` RAM) — Rust `cdylib` SLRU Paged (TB4)** | **`8.31`** (`2.4×`) | **`120 ms`** | **`13.6`** | **`9.43 s`** | **`79.8%`** RAM hit, `+59.5%` over Python LRU, `0` mismatches |
| **`Qwen4-35B-A3B` (`12.5%` RAM) — Rust 3-Tier (RAM → NVMe → TB4)** | **`14.43`** (`4.16×`) | **`69 ms`** | **`19.1`** | **`6.36 s`** | `100%` warm NVMe hit (`0.00 GB/s` warm TB4), `0` mismatches |
| **`DeepSeek-V4.1-Flash` (`748B` 4-Bit) — Mode A (Pure TB4, `0 GB` local weights)** | `0.34 – 0.47` | `2,128 – 2,941 ms` | `5.2 – 16.8` | `141 – 160 s` | Only `6.5 MB` metadata on laptop; `2.69 TB` streamed over TB4, `0` swap |
| **`DeepSeek-V4.1-Flash` (`748B` 4-Bit) — Mode B (TB4 + `100 GiB` Local Expert Cache)** | `1.10 – 1.67` | `599 – 909 ms` | `6.8 – 19.7` | `108 – 136 s` | **`3.88×`** faster; **`-60.7%`** TB4 traffic (`1.64 TB` absorbed by NVMe cache) |
| **`DeepSeek-V4.1-Flash` (`748B` 4-Bit) — Mode C (Local Experts + Remote TB4 Engram)** | **`2.14 – 3.06`** | **`327 – 467 ms`** | **`34.0 – 83.2`** | **`21.7 – 32.1 s`** | **`6.51×`** faster; all `288 GiB` experts local, **all `123 GB` Engram remote over TB4** (`43.4 MiB` traffic!) |
| **`DeepSeek-V4.1-Flash` (`748B` 4-Bit) — Standalone Pure-MLX v1 (`0` `oMLX` imports)** | `0.20` | `4,904 ms` | `1.5 – 1.6` | `63.7 – 69.8 s` | **`6.25 s`** cold load (`3.04×` faster), **`22/22` (`100%`)** exact parity vs `oMLX`, `55.4%` Rust `SLRU` hit, `3.50 tok/step` `DSpark` |
| **WebChat Multi-Turn Search (`18.8K` ctx, `DSv4.1 ↔ Qwen4` Swap)** | **`2.14 – 2.90`** | **`345 – 467 ms`** | — | `31 – 63 s` | **`24.5 s`** full 64 GiB swap, **`99.53%–99.99%`** SSD KV restore in **`6–17 ms`** |

---

## The Story: Five Acts of an Apple Silicon MoE Experiment

### Act I — The Anatomy of a 748B 4-Bit Model
When we inspected the safetensors headers of `mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp` (`432.04 GB`, `82` shards), a surprising split jumped out:

- **Dense Backbone + Attention (`mxfp8`) + Shared Experts + `DSpark` 3-Layer MTP:** **Only `20.37 GB` (`18.97 GiB`)!** That fits effortlessly inside 64 GiB of unified memory.
- **Routed MoE Experts (`40` layers × `384` experts = `15,360` experts, `mxfp4`):** **`288.78 GB` (`268.95 GiB`)** — **`17.93 MiB`** per expert, `top_k = 6` active per token.
- **Engram Conditional Memory Tables (`layers [1, 14]`, `768M` rows, 4-bit `affine`):** **`122.88 GB`** sitting cleanly in shards `00001` & `00002` — yet each token only reads **`24` rows × `160 B` = `3.75 KiB`** per table!

That byte math immediately suggested a clean split across a Thunderbolt 4 cable: **pin the `19 GiB` dense backbone + a hot SGLang-style Paged-Experts slot-bank in M1 Max unified memory**, stream cold experts on demand, and **leave the entire `122.88 GB` Engram table permanently on the second Mac**.

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Inference Mac (64 GiB Unified Memory, MLX Metal @ 400 GB/s)                │
│  ├─ Dense Backbone + Attention + Shared Experts + DSpark MTP (~19.0 GiB)   │
│  ├─ Paged-Experts Slot-Bank: fixed [K_slots, ...] tensors + O(1) Rust PT   │
│  │    • Hit path: remap expert_id -> slot_id -> native mx.gather_qmm       │
│  │    • Zero per-token Metal allocs, zero mx.eval() stalls on cache hits   │
│  └─ Tier-1 Local NVMe (6 GB/s): bounded async Rust cache (Mode B) or       │
│     direct native oMLX DMA for shards 00003..00082 (Mode C) + 32GB SSD KV  │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Physical Thunderbolt 4 (bridge0, 0.465 ms RTT)
                                    │ TBMOE v1 binary protocol (up to 4.392 GB/s = 35.13 Gbps)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Storage Mac (32 GiB RAM + External NVMe) — Pure Rust `tb-weight-srv`       │
│  ├─ Multi-shard Safetensors + GGUF v3 indexer (mmap + parallel pread)      │
│  ├─ Serves GET_EXPERTS, GET_ENGRAM (0.173 ms p50!), GET_SLABS, PREFETCH    │
│  └─ Permanently hosts 122.88 GB Engram tables (shards 00001 & 00002)       │
└────────────────────────────────────────────────────────────────────────────┘
```

---

### Act II — Building a Zero-Overhead Thunderbolt 4 Wire (`tbxfer` & `TBMOE v1`)
Standard SSH/`rsync`/HTTP adds massive framing, encryption, and copy overhead over a direct Thunderbolt 4 cable. We built two minimal Rust tools speaking raw TCP over macOS's native IPv6 link-local `bridge0` interface (bypassing IPv4 subnet config with zero `sudo`):

1. **`tools/tbxfer`** — A parallel BLAKE3-verified TB4 file transfer tool (`544 KB` ARM64 binary).
   - Measured **`3.571 GB/s` (`28.57 Gbps`) burst**, **`2.103 GB/s` (`16.83 Gbps`) sustained verified wire** (NEON BLAKE3 at `99.7%` of raw wire), and moved `287.92 GiB` (`80` shards) in **`219.1 s`** (`1.796 GB/s` sustained end-to-end, `3.26 GB/s` peak).
2. **`server/` (`tb-weight-srv`) + `client-rs/` (`libtbmoe_client.dylib`)** — Our custom **`TBMOE v1`** binary protocol (`24 B` little-endian header, `64 B` payload alignment, `TCP_NODELAY`, `8–16 MiB` socket buffers, zero HTTP/JSON on the hot path, zero-GIL `recv_into` scatter into unified-memory pointers).
   - Live physical TB4 M4 → M1 Max Metal microbenchmarks (`4` streams):
     - **DeepSeek-V4.1 `mxfp4` slabs (`6 × 17.93 MiB`):** **`4.392 GB/s` (`35.13 Gbps`)** (`25.69 ms/layer`), `82.47 ms` cold → **`1.89 ms` hot (`43.5×`)**, **`0.0` max abs diff**.
     - **DeepSeek-V4.1 Engram (`24 × 160 B` scattered gather):** **`0.173 ms` p50** (`0.252 ms` p99) — `< 0.5 ms/token` total while removing `122.88 GB` from the inference Mac!
     - **Real `Qwen4-35B-A3B` slabs (`8 × 1.69 MiB`):** **`3.371 GB/s` (`26.97 Gbps`)**, `97.56 ms` cold → **`0.66 ms` hot (`147.8×`)**, **`0.0` max abs diff**.

---

### Act III — The 35B Small-Model Lab (`Qwen4-35B-A3B` Live 40-Layer Ablation)
Before touching the `432 GB` giant, we stress-tested our SGLang-style Paged Experts engine on **`Qwen4-35B-A3B`** (`40` layers × `256` tiny `1.69 MiB` experts, `top_k = 8`). Tiny experts are the harshest possible test for RTT latency, Python GIL contention, eviction policy, and Metal sync overhead — and let us assert **`0` greedy token mismatches** against a 100% RAM-resident baseline across every arm.

#### Full 40-Layer Live M1 Max ↔ M4 TB4 Matrix (`128` Prompt / `64` Decode, `temp=0.0`, `0` Mismatches)

| Arm | Eviction Policy | Slots / Layer (`%`) | TTFT (Cold / Warm) | Prefill `tok/s` (C/W) | Decode `tok/s` (C/W) | Warm TPOT (`ms/tok`) | RAM Hit % | Warm TB4 `GB/s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`baseline`** (`100%` RAM) | — | `256` (`100%`) | `11.99s` / **`1.17s`** | `10.7` / **`109.6`** | `39.46` / **`48.74`** | **`20.5 ms`** | — | — |
| **`naive`** (unpaged TB4) | none | `8` (`3.1%`) | `53.43s` / `41.50s` | `2.4` / `3.1` | `3.42` / `3.47` | `288.2 ms` | `0.0%` | `2.85` |
| **`py-lru`** (Python client) | LRU | `32` (`12.5%`) | `18.02s` / `23.03s` | `7.1` / `5.6` | `4.81` / `5.21` | `191.9 ms` | `77.7%` | `1.17` |
| **`rs-lru`** (Rust `cdylib`) | LRU | `32` (`12.5%`) | `17.34s` / `13.86s` | `7.4` / `9.2` | `5.00` / `8.06` | `124.1 ms` | `77.7%` | `2.25` |
| **`rs-lfu`** (Rust `cdylib`) | LFU | `32` (`12.5%`) | `16.74s` / `15.07s` | `7.6` / `8.5` | `5.23` / `5.53` | `180.8 ms` | `78.1%` | `1.32` |
| **`rs-slru`** (Rust `cdylib`, `v1`) | **SLRU** | `32` (`12.5%`) | **`9.81s` / `9.43s`** | **`13.0` / `13.6`** | **`8.35` / `8.31`** | **`120.3 ms`** | **`79.8%`** | **`2.14`** |
| **`rs-slru`** (`v1 → v2` Opt A+B) | **SLRU** | `64` (`25.0%`) | `11.82s` / **`9.24s`** | `10.8` / `13.9` | `9.78` / **`11.98`** (`+104%`) | **`83.5 ms`** | **`90.3%`** | `1.73` |
| **`rs-slru`** (`v1`) | **SLRU** | `128` (`50.0%`) | `16.69s` / `7.76s` | `7.7` / `16.5` | `8.48` / **`16.20`** (`4.7×`) | **`61.7 ms`** | **`98.2%`** | `1.28` |
| **`rs-3tier`** (`v1 → v2 → v2.1`) | **SLRU** | **`32` (`12.5%`)** | `19.74s` / **`6.36s`** | `6.6` / **`20.1`** | `7.38` / **`14.43`** (**`4.16×`**) | **`69.3 ms`** | `79.8%` + `100%` NVMe | **`0.00`** |

**Three lessons from the 35B lab that directly shaped the 748B run:**
1. **Rust `SLRU` beat Python `LRU` decisively at `12.5%` RAM:** `+74%` cold / `+59.5%` warm decode (`8.35 / 8.31` vs `4.81 / 5.21 tok/s`), `2×` faster TTFT, and `+2.11 pp` higher hit rate (`79.8%`).
2. **Deferred GPU reader sync + dedicated prefetch socket doubled `rs-slru 64` (`5.87 → 11.98 tok/s`):** Eliminating unconditional `mx.eval(output)` on cache hits and isolating fire-and-forget `PREFETCH` onto its own TCP socket removed self-inflicted stalls.
3. **3-Tier Hybrid (`RAM → Local 6 GB/s NVMe → TB4`) climbed monotonically (`12.93 → 14.20 → 14.43 tok/s`)** — and pushing RSS past macOS's swap threshold tanked `nonfetch` latency by `2×`, teaching us to keep RAM slot budgets strictly swap-free.

---

### Act IV — Scaling to 748B 4-Bit (`DeepSeek-V4.1-Flash` — Modes A, B & C)
For the `748B` runs, rather than immediately rewriting a 40-file custom model runtime from scratch, we hooked non-destructively into an unmodified installation of **[oMLX 0.8.5](https://github.com/jundot/omlx)** (Apache-2.0), which already ships fused Metal `mxfp4`/`mxfp8` `DeepSeek-V4.1` kernels, native `_ExpertSlots` in-RAM expert caching, `DSpark` 3-layer MTP speculative decoding, and a persistent paged SSD KV cache.

**Exact division of labor on the `748B` runs:**
- **`oMLX 0.8.5` (unmodified runtime):** Runs the `DeepSeek-V4.1` forward pass, `_ExpertSlots` in-RAM slot-bank, `DSpark` MTP, and paged SSD KV cache (plus direct local NVMe reads for the `80` local shards in Mode C).
- **`mlx-tb-moe` (this repo):** Supplies the entire **multi-Mac Thunderbolt 4 storage & caching layer** underneath `oMLX` — our Rust `tb-weight-srv` (`TBMOE v1`), zero-GIL Rust `libtbmoe_client` FFI library, Mode B's bounded async Rust `NvmeSlabCache`, in-memory `scripts/launch_omlx_tb4.py` hooks that make remote shards look like local files to `oMLX` (allowing all `122.88 GB` of Engram tables to live permanently on the second Mac!), `tools/tbxfer`, and `webchat/`. *(By contrast, the 40-layer `Qwen4-35B-A3B` ablation in Act III ran **100% standalone** on our own Rust + MLX SGLang-style Paged Experts engine with **zero `oMLX`**.)*

Because all `49` dense-bearing shards of `DeepSeek-V4.1-Flash-1017-oQ4e-mtp` are mixed dense+expert shards, `oMLX 0.8.5` loads the `20.37 GB` dense backbone through `TensorFile.read(key, rows=None)`. By hooking `oMLX` non-destructively in memory (`scripts/launch_omlx_tb4.py`), we booted the **748B 4-bit model on Attempt #1 with only `6.5 MB` of metadata on the M1 Max SSD** — and then benchmarked three progressively more local storage layouts:

- **Mode A (Pure TB4 — Zero Local Weights):** `0 GB` of `.safetensors` on the laptop (`6.5 MB` metadata only); dense load, all cold experts, and all `122.88 GB` Engram tables stream over TB4 (`19/384` experts/layer hot in RAM).
- **Mode B (TB4 + `100 GiB` Local NVMe Expert Cache):** Still `0` static model shards copied to the laptop; our Rust client caches hot routed experts on demand up to a hard `100 GiB` cap on local NVMe, while cold experts and all `122.88 GB` Engram stay on M4 (`26/384` experts/layer in RAM).
- **Mode C (Local NVMe Experts + Remote TB4 Engram):** All `80` dense + routed-expert shards (`288.0 GiB`) live on the laptop's `6 GB/s` internal NVMe, while **100% of the Engram tables (`2` shards, `122.88 GB`) stay permanently remote on M4 over TB4** (`26/384` experts/layer in RAM + `32 GB` persistent SSD KV cache).

| Metric (`DeepSeek-V4.1-Flash-1017-oQ4e-mtp`, `748B` 4-Bit) | Mode A: Pure TB4 (`0 GB` local weights) | Mode B: TB4 + `100 GiB` Local Expert Cache | **Mode C: Local NVMe Experts + Remote TB4 Engram** | Gain (C vs A) |
|---|---:|---:|---:|---:|
| **Cold Load (`20.37 GB` dense + `DSpark`)** | `58.87 s` | `53.44 s` | **`19.03 s`** (`13.92 s` hot reload) | **`3.09×` faster** |
| **Cold Decode (`Turn 1`, `64` tok) / TPOT** | `0.38 tok/s` (`2,632 ms`) | `1.18 tok/s` (`847 ms`) | **`2.45 tok/s` (`408 ms`)** | **`6.45×`** |
| **Warm Decode (`Turns 2–5` mean) / TPOT** | `0.34 tok/s` (`2,941 ms`) | `1.10 tok/s` (`909 ms`) | **`2.14 tok/s` (`467 ms`)** | **`6.29×`** |
| **Peak Tool-Call Decode / TPOT** | `0.47 tok/s` (`2,128 ms`) | `1.67 tok/s` (`599 ms`) | **`3.06 tok/s` (`327 ms`)** | **`6.51×`** |
| **Prefill `738` tok (`512` sweep) / TTFT** | `5.22 tok/s` / `141.45 s` | `6.83 tok/s` / `108.08 s` | **`34.01 tok/s` / `21.70 s`** (`needle=True`) | **`6.52×`** |
| **Prefill `2,673` tok (`2048` sweep) / TTFT** | `16.75 tok/s` / `159.60 s` | `19.67 tok/s` / `135.90 s` | **`83.21 tok/s` / `32.13 s`** (`needle=True`) | **`4.97×`** |
| **Prefill `5,253` tok (`4096` sweep) / TTFT** | — | — | **`77.90 tok/s` / `67.43 s`** (`needle=True`) | — |
| **TB4 Traffic (12-Prompt Suite)** | `2,693.07 GB` (`2.69 TB`) | `1,057.33 GB` (`-60.7%`) | **`43.42 MiB`** (`0` expert RPCs, `1,617` Engram RPCs!) | **`-99.998%`** |
| **`DSpark` 3-Layer MTP Accept (`tok/cycle`)** | `83.57%` (`3.83`) | `83.37%` (`3.85`, peak `5.00`) | **`82.62%` (`3.77`, peak `5.20` live)** | Lossless |
| **M1 Max Wired RAM / New Swap / Free SSD** | `34.7 GiB` / `0` swap | `39.7 GiB` / `0` swap / `69 GiB` | **`39.7 GiB` / `0` swap / `82 GiB` free** | Swap-free |

**The Big Plot Twist — It Wasn't the TB4 Cable!**
Mode A ran at `0.34–0.47 tok/s` even though our TB4 wire already proved `4.392 GB/s`. Server telemetry immediately explained why:
1. With `32 GiB` RAM on the storage Mac, **~90% of `288 GB` expert reads missed M4's RAM page cache and hit the external SSD**, where `avg_pread` was **`~3.0–3.2 ms`** (~`1.3 GB/s` random-read ceiling vs `~6 GB/s` on M1 Max's soldered internal NVMe).
2. At `19/384` RAM slots (`0.05`), `DSpark`'s 5-token speculative verification touched `~20–24` unique experts/layer — thrashing the hot cache every single cycle!

Moving **only** the `80` dense + routed-expert shards (`287.92 GiB`) onto M1 Max's `6 GB/s` internal NVMe while keeping **100% of the `122.88 GB` Engram tables (`00001..00002`) permanently remote over TB4** (**Mode C**, `OMLX_TB4_LOCAL_FIRST=1`) delivered a **`6.5×` jump to `2.14–3.06 tok/s` decode (`327–467 ms` TPOT) and `83.2 tok/s` prefill** — while Engram consumed just **`43.42 MiB` over TB4 across 12 prompts** (`470,000×` fewer bytes than routed experts!).

#### Controlled Eviction A/B on Mode C: Our `SLRU` vs `oMLX` Decayed-LFU (`26/384` Slots)
Since `SLRU` beat `LRU` decisively on `Qwen4-35B-A3B` at `12.5%` RAM (`32/256` slots), we hooked `OMLX_TB4_EVICTION=slru` (`20%` probation / `80%` protected) into `oMLX`'s `_ExpertSlots` and ran a matched A/B against stock `oMLX` exponentially-decayed LFU at `6.8%` RAM (`26/384` slots):

| Metric (`DeepSeek-V4.1`, Mode C `26/384` Slots, Matched Cache) | `OMLX_TB4_EVICTION=slru` (`20%/80%`) | **Stock `oMLX` Decayed-LFU** | Takeaway |
|---|---:|---:|---|
| Cold / Warm Decode (`64` tok) | `2.38` / `2.10 tok/s` | `2.04` / `2.10 tok/s` | Dead-even warm (`2.10` vs `2.10`) |
| Prefill `512` / `2048` / `4096` (`needle=True`) | `32.80` / `73.86` / `78.26 tok/s` | **`32.82` / `83.30` / `90.20 tok/s`** | **LFU wins (`+12.8%` 2K, `+15.3%` 4K)** |
| Cumulative Slot Hit Rate (`40` layers) | `42.28%` (`2,670 GiB` read) | **`43.39%` (`2,535 GiB` read)** | **LFU wins (`+1.11 pp`, `-135 GiB` NVMe!)** |

**Why LFU won at `6.8%` capacity:** With only `26` slots/layer, a `20%` SLRU probation queue holds just **`5` slots — smaller than `top_k = 6`** — so cold tokens immediately spill into `protected`. `oMLX`'s continuous exponentially-decayed hotness score ranks all `26` slots without a `< top_k` probation cliff!

---

### Act IV-B — Implementing `DeepSeek-V4.1-Flash` + `DSpark` From Scratch (Zero `oMLX` Imports!)
To close the loop and prove our own Rust `SLRU` Paged Experts + Remote Engram engine can run **`DeepSeek-V4.1-Flash` (`748B` 4-bit) completely standalone without `oMLX`**, we wrote a clean, from-scratch pure-MLX implementation in [`python/mlx_tb_moe/models/deepseek_v41/`](python/mlx_tb_moe/models/deepseek_v41/) (13 files, full `mHC` Sinkhorn-Knopp, `CED`/`CSA2` compressor + top-512 indexer + YaRN RoPE, `RemoteEngramTable`, `sqrtsoftplus`/`noaux_tc` MoE wired straight into `libtbmoe_client`'s Rust `SLRU` page table via `os.preadv` or TB4, and 3-layer `DSpark` MTP — inspired by and crediting `DeepSeek-AI` and `jundot/omlx` Apache-2.0):

- **Verified Zero `oMLX` Dependency (`"omlx" not in sys.modules`) & `55/55` Python Tests PASS.**
- **Live M1 Max Greedy Parity vs `oMLX 0.8.5` (on the real `432 GB` 748B checkpoint):**
  - Prompt 1 (`22` tok, non-MTP): **`22 / 22` (`100.0%` exact token match, `0` divergence)**.
  - Prompt 1 (`22` tok, `--enable-mtp` `DSpark`): **`22 / 22` (`100.0%` exact token match vs BOTH `oMLX` AND standalone non-MTP!)**.
  - Prompt 2 (`32` tok, `--enable-mtp` `DSpark`): **`20 / 20` consecutive exact tokens** (diverging only on a `25.7%` BF16 tie at step 21 and immediately reconverging).
- **Live M1 Max Standalone Benchmark (`26` Rust `SLRU` slots, local NVMe experts + remote TB4 Engram):**
  - **Cold Load:** **`6.25 s`** (**`3.04×` faster than `oMLX`'s `19.03 s`!**), `37.15 GiB` MLX active, **`0` new swap**.
  - **Rust `SLRU` Page Table:** **`55.42%` hit rate** (`55,070` hits / `44,290` misses), **`3.33 GB/s` avg (`5.39 GB/s` peak)** NVMe.
  - **Remote TB4 Engram (`TBMOE v1`):** **`0.838 ms` p50**, `3.18 MB` total remote traffic.
  - **`DSpark` 3-Layer MTP:** **`3.50 tok/step`** (`52.94%` accept).
  - **Honest v1 Speed (`0.204 tok/s`, `4,904 ms` TPOT) vs `oMLX` (`2.14–3.06 tok/s`):** Profiling cleanly isolated the `10×` gap to v1's per-layer `preadv → numpy → mx.array → slice_update` host copies (`196.6 s` across `2,952` fetches) + pure-MLX reference attention vs `oMLX`'s direct `memoryview` zero-copy Metal slot views, async `read_ahead`, and fused Metal kernels — leaving a crystal-clear optimization path for v2!

---

### Act V — Making a 2–3 tok/s Giant Actually Usable (WebChat + Model-Swap Search + SSD KV Cache)
At `2–3 tok/s` decode and `30–80 tok/s` prefill, feeding `12,000` raw characters of web search pages directly into a 748B model is painful — and recomputing multi-turn prefills from scratch is worse.

We built a zero-dependency local WebChat (`webchat/`, `35/35` unit tests PASS) with a **64 GiB model-swap + persistent SSD KV cache** state machine:

1. User asks a question → `DeepSeek-V4.1-Flash` (`748B`) emits a `web_search` tool call (reusing `oMLX`'s `--paged-ssd-cache-max-size 32GB` prefix cache).
2. WebChat fetches results (Tavily API or zero-key DuckDuckGo + SSRF-safe page extraction).
3. **Unload `DeepSeek-V4.1` (`1.42 s`)** → **Load fast `35B` summarizer (`8.28 s`)** → compress `~24K` raw chars into a rich cited evidence brief at **`32–47 tok/s`** (`4.6×–9.2×` compression, thinking disabled so it never wastes tokens inside `<think>`) → **Unload `35B` (`0.92 s`)** → **Reload `DeepSeek-V4.1` (`13.9–15.7 s`)**.
4. Append the compressed tool result onto a **byte-identical conversation prefix** (never mutating `tool_choice="none"`, which we caught wiping `96.8%` of cached tokens!) → **`oMLX` restores `99.53%–99.99%` of the prior prompt straight from M1 Max SSD in `6.4–17.2 ms`** (verified up to **`18,869` context tokens across `2` SSD blocks**) → stream the grounded answer over RFC 9112 chunked SSE with `5 s` keepalives and decoupled background jobs (zero `"Load failed"` drops across `29.7`-minute continuous streams!).

---

## Comparison With Other Offloaded MoE Solutions

| Solution | Target Hardware / Runtime | Memory & Paging Strategy | Multi-Machine TB4 Streaming | Remote Engram (`123 GB`) | Eviction Policy | Pros & Honest Tradeoffs |
|---|---|---|---|---|---|---|
| **`mlx-tb-moe` (This Experiment)** | Apple Silicon (`MLX` / `oMLX`) + 2nd Mac over TB4 | SGLang-style fixed `[K_slots, ...]` slot-bank + Rust `O(1)` page table + native fused `mx.gather_qmm` + optional Tier-1 async NVMe + `LOCAL_FIRST` hybrid | **Yes** (`TBMOE v1` raw IPv6 `%bridge0`, `4.39 GB/s` / `35.1 Gbps`, `0.17 ms` Engram) | **Yes** (`122.88 GB` offloaded at `<0.5 ms/tok`) | **SLRU** / LRU / LFU | Runs `748B` 4-bit on `64 GiB` with `0` swap & `DSpark` MTP (`2.1–3.1 tok/s` Mode C, `0.34–1.67` TB4 Modes A/B). Experimental; pure TB4 mode is bottlenecked by external-SSD random `pread` unless backed by fast NVMe/RAM on the server. |
| **SGLang `--enable-paged-experts`** | NVIDIA CUDA data-center GPUs (`Hopper` / `Blackwell`) | Virtual-memory expert slot-bank + page table in HBM backed by PCIe/NVLink host DRAM | No (single-node PCIe/NVLink host RAM) | No | LRU / LFU | The architectural inspiration for our paged slot-bank! Much higher throughput on HBM + PCIe Gen5 / NVLink host RAM, but CUDA-only and requires huge server DRAM (`512 GB–2 TB`). |
| **FlashMoE** | Single Apple Silicon Mac (`MLX` / Metal) | On-demand streaming of cold experts directly from internal NVMe SSD into unified memory | No (single-machine SSD only) | Partial / SSD-local | Demand / hot cache | Zero second-Mac requirement and clean single-box setup; requires the **entire** `432 GB` checkpoint (including `123 GB` Engram) to fit on the Mac's internal SSD, and naive unpaged fetches incur higher allocation/sync churn than a fixed slot-bank. |
| **`llama.cpp` MoE Offload (`-ot`, `--n-cpu-moe`, `mmap`)** | Cross-platform (Apple Silicon, CUDA, Vulkan, CPU) | Static layer/expert split between GPU VRAM and host RAM / OS `mmap` page cache | No (single-machine, though `rpc-server` splits whole layers) | `mmap` local SSD only | OS page cache (LRU) | Rock-solid ecosystem, huge GGUF quant menu (`IQ2/IQ3/Q4_K_XL`), zero custom setup. On a `64 GiB` Mac, `mmap` relies on OS paging rather than a fixed GPU slot-bank with active-batch pinning & `DSpark` MTP, and cannot offload `123 GB` Engram across TB4. |
| **`oMLX` Native SSD Offload** | Single Apple Silicon Mac (`MLX`) | Native `_ExpertSlots` in-place slot DMA + `DiskEngramEmbedding` + `DSpark` MTP + persistent paged SSD KV cache | No (single-machine local SSD only) | Local SSD only | Slot cache | Blazing fast fused `mxfp4`/`mxfp8` Metal kernels and persistent SSD KV cache. `mlx-tb-moe` hooks directly into `oMLX` (`scripts/launch_omlx_tb4.py`) to extend it across Thunderbolt 4 so you don't need all `432 GB` on one Mac. |
| **KTransformers / Fiddler** | Discrete GPU + large x86 Server CPU DRAM (`AMX`/`AVX-512`) | Hot experts on GPU, cold experts computed on CPU in host DRAM | No | N/A | Static / hotness | Great when you have `512 GB+` multi-channel DDR5 server RAM + discrete GPU; doesn't apply to 64 GiB unified-memory Macs where CPU and GPU share the same `64 GiB` pool. |

---

## Quickstart

### Prerequisites
- Two Apple Silicon Macs connected via a direct **Thunderbolt 4** cable (macOS automatically brings up `bridge0` with IPv6 link-local addresses — find each side with `ifconfig bridge0 | grep inet6`), OR a single Mac using `127.0.0.1` for local testing.
- Rust `1.88+` (`cargo`) and Python `3.10+` (`numpy`; `mlx` + `mlx-lm` / `omlx` on the inference Mac).

### 1. Build the Rust Components
```bash
# Weight server (run on the storage Mac)
cd server && cargo test && cargo build --release

# Zero-GIL paged-experts client cdylib (run on the inference Mac)
cd ../client-rs && cargo test && cargo build --release

# Optional: fast BLAKE3-verified TB4 file transfer tool
cd ../tools/tbxfer && cargo test && cargo build --release
```

### 2. Start `tb-weight-srv` on the Storage Mac
```bash
./server/target/release/tb-weight-srv serve \
  --model /path/to/DeepSeek-V4.1-Flash-1017-oQ4e-mtp \
  --bind "[fe80::<server-ipv6>%bridge0]:9555"
```

### 3. Run Wire & Python/MLX Unit Tests
```bash
cd python
python3 -m unittest discover -s tests -v

# Live TB4 wire benchmark from the inference Mac
python3 bench_tb4.py --endpoint "[fe80::<server-ipv6>%bridge0]:9555" --streams 4
```

### 4. Launch `oMLX` Over TB4 (Mode A / Mode B / Mode C)
```bash
# Mode A (Pure TB4 — 0 local .safetensors) or Mode B (set OMLX_TB4_NVME_CACHE_DIR + OMLX_TB4_NVME_MAX_GB=100)
# Mode C (copy shards 00003..00082 locally, leave 00001..00002 Engram remote, set OMLX_TB4_LOCAL_FIRST=1)
OMLX_TB4_LOCAL_FIRST=1 \
OMLX_TB4_CLIENT=rust \
OMLX_TB4_STREAMS=8 \
OMLX_TB4_ADDR="[fe80::<server-ipv6>%bridge0]:9555" \
OMLX_TB4_MODEL_DIR="/path/to/local/DeepSeek-V4.1-Flash-1017-oQ4e-mtp" \
MLX_TB_MOE_PYTHON="$PWD/python" \
python3 scripts/launch_omlx_tb4.py serve \
  --model-dir /path/to/models \
  --paged-ssd-cache-max-size 32GB \
  --host 127.0.0.1 --port 18100
```

### 5. Run Our Standalone Pure-MLX `DeepSeek-V4.1-Flash` Engine (Zero `oMLX`!)
```bash
# Direct CLI generation using our Rust SLRU Paged Experts + Remote TB4 Engram
PYTHONPATH="$PWD/python" python3 -m mlx_tb_moe.models.deepseek_v41.generate \
  --model /path/to/local/DeepSeek-V4.1-Flash-1017-oQ4e-mtp \
  --expert-source local \
  --engram-source tb4 \
  --tb4-addr "[fe80::<server-ipv6>%bridge0]:9555" \
  --slots 26 --policy slru --enable-mtp \
  --prompt "Explain paged experts in two sentences."
```

### 6. Launch the Local WebChat (With Model-Swap Web Search & SSD KV Cache)
```bash
# Optional: export TAVILY_API_KEY=... (falls back automatically to zero-key DuckDuckGo)
WEBCHAT_HOST=0.0.0.0 \
WEBCHAT_PORT=8088 \
OMLX_BASE_URL=http://127.0.0.1:18100 \
WEBCHAT_MAIN_MODEL=DeepSeek-V4.1-Flash-1017-oQ4e-mtp \
WEBCHAT_SUMMARIZER_MODEL=Qwen4-35B-A3B-oQ4e-mtp \
./webchat/run_webchat.sh
```

---

## Deeper Reading
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Exact `DeepSeek-V4.1-Flash` byte budgets, `TBMOE v1` wire framing, SGLang Paged Experts memory model, and `oMLX` hook seams.
- **[docs/DSV41_MODEL_SPEC.md](docs/DSV41_MODEL_SPEC.md)** — Complete mathematical & tensor-key specification for our standalone pure-MLX `DeepSeek-V4.1-Flash` + `DSpark` MTP implementation.
- **[docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md)** — Full tables for `tbxfer`, `TBMOE v1`, 40-layer `Qwen4-35B-A3B` ablations (`v1 → v2 → v2.1`), `DeepSeek-V4.1-Flash` Modes A/B/C, Mode C `SLRU` vs `oMLX` LFU A/B, standalone pure-MLX `DeepSeek-V4.1` parity & benchmarks, the 5-turn `18.8K`-token WebChat SSD KV cache stress test, and the 64 GiB hardware roofline.

## Credits & Attribution
See **[NOTICE](NOTICE)** for full open-source attributions. In particular:
- **[oMLX](https://github.com/jundot/omlx) (Apache-2.0)** provided the unmodified `DeepSeek-V4.1` Metal runtime, `_ExpertSlots` in-RAM slot-bank, `DSpark` MTP, and persistent paged SSD KV cache used in the Mode A/B/C benchmarks, and served as the architectural reference for our standalone pure-MLX implementation in `python/mlx_tb_moe/models/deepseek_v41/` (all files carry explicit SPDX `Apache-2.0` & attribution headers).
- **[SGLang](https://github.com/sgl-project/sglang) (Apache-2.0)** inspired our standalone Rust + MLX Paged Experts virtual-memory slot-bank (`client-rs/` + `python/mlx_tb_moe/`).
- **[DeepSeek-AI](https://huggingface.co/deepseek-ai)** & **[mlx-community](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp)** for the `DeepSeek-V4.1-Flash` architecture and 4-bit MLX checkpoint.
- **[Apple MLX](https://github.com/ml-explore/mlx) (MIT)** for Apple Silicon execution and native `mx.gather_qmm`.

## License
[MIT](LICENSE)
