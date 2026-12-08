# `mlx-tb-moe` Experimental Benchmark Results

> **Experimental / Autonomously Generated:** All code, benchmarks, and measurements in this report were produced autonomously by AI coding agents as an exploratory systems experiment on consumer Apple Silicon hardware.

**Hardware Setup:**
- **Inference Node:** Apple M1 Max MacBook Pro (`64 GiB` unified memory @ `400 GB/s`, `1 TB` internal NVMe @ `~6 GB/s`, MLX Metal)
- **Weight Server Node:** Apple M4 Mac Mini (`32 GiB` unified memory + external NVMe drive)
- **Interconnect:** Direct point-to-point Thunderbolt 4 cable (`bridge0`, raw IPv6 link-local, **`0.465 ms` RTT**)
- **Models Benchmarked:**
  - **Small-Model Lab:** `Qwen4-35B-A3B` 4-bit MLX (`40` layers × `256` routed experts, `top_k=8`, `1.69 MiB`/expert)
  - **Frontier Target:** `mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp` (**`748B` total parameters** — `566.6B` MoE + `196.6B` Engram, **`432.04 GB`** across `82` safetensors shards, `40` layers × `384` routed experts, `top_k=6`, `17.93 MiB`/expert, `3`-layer `DSpark` MTP)

---

## 1. Physical Thunderbolt 4 Link & `TBMOE v1` Wire Microbenchmarks

### 1.1 Raw Bidirectional File Transfer (`tools/tbxfer`, 1 GiB Payload, `0.465 ms` RTT)

| Direction & Mode | Burst Speed | Sustained Wire | End-to-End Wall (incl. Disk Flush) | Integrity |
|---|---:|---:|---:|---|
| Server → Client (`streams=4`, NEON `blake3`) | `3.186 GB/s` (`25.49 Gbps`) | **`2.103 GB/s` (`16.83 Gbps`)** | `1.356 GB/s` (`0.792s`) | `SHA256 MATCH` |
| Server → Client (`streams=8`, `--no-verify`) | **`3.571 GB/s` (`28.57 Gbps`)** | **`2.109 GB/s` (`16.87 Gbps`)** | `1.603 GB/s` (`0.670s`) | Raw line-rate |
| Client → Server (`streams=4`, NEON `blake3`) | `2.935 GB/s` (`23.48 Gbps`) | **`2.064 GB/s` (`16.51 Gbps`)** | `1.025 GB/s` (`1.048s`) | `SHA256 MATCH` |
| Large Checkpoint Transfer (`287.92 GiB`, `80` shards) | **`3.26 GB/s`** | **`1.796 GB/s`** | `219.1s` (`3m 39s`) | BLAKE3 verified |

### 1.2 Live `tb-weight-srv` → M1 Max Metal `mx.gather_qmm` (`4` Streams, Raw `TBMOE v1`)

| Workload (Over Physical TB4 `bridge0`) | Measured Wire Throughput | Layer / Lookup Latency | M1 Max Metal `PagedSwitchGLU` (`mx.gather_qmm`) | Max Abs Diff vs Local |
|---|---:|---:|---|---:|
| **Synthetic `DeepSeek-V4.1` (`6 × 17.93 MiB` `mxfp4`)** | **`4.392 GB/s` (`35.13 Gbps`)** | **`25.686 ms / layer`** | `82.471 ms` cold → **`1.894 ms` hot (`43.5×`)** | **`0.0`** |
| **Synthetic `DeepSeek-V4.1` Engram (`24 × 160 B`)** | — | **`0.173 ms` p50** (`0.252 ms` p99) | $O(1)$ scattered `pread`, `3.75 KiB/tok` | **`0.0`** |
| **Real `Qwen4-35B-A3B` (`8 × 1.69 MiB`, `40L × 256E`)** | **`3.371 GB/s` (`26.97 Gbps`)** | **`4.199 ms / layer`** | `97.555 ms` cold → **`0.660 ms` hot (`147.8×`)** | **`0.0`** |

---

## 2. Full 40-Layer `Qwen4-35B-A3B` Live M1 Max ↔ M4 TB4 Ablation (`v1 → v2 → v2.1`)

All arms ran full 40-layer autoregressive generation (`128` prompt tokens, `64` decode tokens, `temp=0.0`, `4` TB4 streams) on M1 Max against `tb-weight-srv` on M4, asserting **`0` greedy token mismatches** against the 100% RAM-resident `baseline` on every arm.

### 2.1 Iteration 1 (`v1`) Policy & Architecture Matrix

| Arm | Policy | Slots/Layer (`%`) | TTFT (Cold / Warm) | Prefill `tok/s` (C/W) | Decode `tok/s` (C/W) | Warm TPOT (`ms/tok`) | RAM Hit % (C/W) | Warm Wire `GB/s` | Token Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline`** (`100%` RAM) | — | `256` (`100%`) | `11.99s` / **`1.17s`** | `10.7` / **`109.6`** | `39.46` / **`48.74`** | **`20.5 ms`** | — | — | `0` |
| **`naive`** (unpaged TB4) | none | `8` (`3.1%`) | `53.43s` / `41.50s` | `2.4` / `3.1` | `3.42` / `3.47` | `288.2 ms` | `0.0%` / `0.0%` | `2.849` | **`0`** |
| **`py-lru`** (Python client) | LRU | `32` (`12.5%`) | `18.02s` / `23.03s` | `7.1` / `5.6` | `4.81` / `5.21` | `191.9 ms` | `77.7%` / `77.7%` | `1.172` | **`0`** |
| **`py-lru`** (Python client) | LRU | `64` (`25.0%`) | `25.24s` / `21.99s` | `5.1` / `5.8` | `5.63` / `5.80` | `172.4 ms` | `89.1%` / `89.1%` | `0.723` | **`0`** |
| **`py-lru`** (Python client) | LRU | `128` (`50.0%`) | `23.88s` / `3.69s` | `5.4` / `34.7` | `10.98` / `15.32` | `65.3 ms` | `96.9%` / `98.2%` | `1.260` | **`0`** |
| **`rs-lru`** (Rust `cdylib`) | LRU | `32` (`12.5%`) | `17.34s` / `13.86s` | `7.4` / `9.2` | `5.00` / `8.06` | `124.1 ms` | `77.7%` / `77.7%` | `2.247` | **`0`** |
| **`rs-lfu`** (Rust `cdylib`) | LFU | `32` (`12.5%`) | `16.74s` / `15.07s` | `7.6` / `8.5` | `5.23` / `5.53` | `180.8 ms` | `77.6%` / `78.1%` | `1.315` | **`0`** |
| **`rs-slru`** (Rust `cdylib`) | **SLRU** | `32` (`12.5%`) | **`9.81s` / `9.43s`** | **`13.0` / `13.6`** | **`8.35` / `8.31`** | **`120.3 ms`** | **`79.8%` / `79.8%`** | **`2.140`** | **`0`** |
| **`rs-slru`** (Rust `cdylib`) | **SLRU** | `64` (`25.0%`) | `11.82s` / `13.39s` | `10.8` / `9.6` | `6.90` / `5.87` | `170.4 ms` | **`90.3%` / `90.3%`** | `0.703` | **`0`** |
| **`rs-slru`** (Rust `cdylib`) | **SLRU** | `128` (`50.0%`) | `16.69s` / `7.76s` | `7.7` / `16.5` | `8.48` / **`16.20`** | **`61.7 ms`** | `96.9%` / **`98.2%`** | `1.282` | **`0`** |
| **`rs-3tier`** (RAM→NVMe→TB4) | **SLRU** | `32` (`12.5%`) | `19.38s` / **`6.71s`** | `6.6` / **`19.1`** | `7.17` / **`12.93`** | **`77.3 ms`** | `79.8%` + `100%` NVMe | **`0.000`** | **`0`** |

### 2.2 Optimization Progression (`v1 → v2 → v2.1`)

- **`v2`:** Removed unconditional `mx.eval(output)` after `gather_qmm` (deferred per-slot GPU reader tracking), gave `PREFETCH` a dedicated fire-and-forget socket + skipped resident experts & prefill batches, bypassed rayon overhead for small batches (`<=18` slabs), and moved NVMe spill writes onto a background Rust thread.
  - **`rs-slru 64` (`25%` RAM):** Warm decode **doubled (`+104%`: `5.87 → 11.98 tok/s`, TPOT `170.4 → 83.5 ms`)**, warm TTFT **`-31%` (`13.39s → 9.24s`)**, wire **`2.46×` (`0.703 → 1.729 GB/s`)**.
  - **`rs-3tier 32` (`12.5%` RAM):** Warm decode jumped `12.93 → 14.20 tok/s` (TPOT `77.3 → 70.4 ms`).
- **`v2.1`:** Removed `mx.depends(...)` DAG chaining, auto-released prior-layer GPU readers after routing sync, and embedded a 24-thread-safe bounded async `NvmeSlabCache` directly in `libtbmoe_client.dylib` covering both `GET_EXPERTS` and `GET_SLABS`.
  - **`rs-3tier 32` (`12.5%` RAM):** Reached **`14.43 tok/s` (`69.3 ms` TPOT, `4.16×` vs `naive`)**, warm TTFT **`6.36s`**, **`100%` warm NVMe hit (`0.000 GB/s` warm TB4)**, **`0` greedy token mismatches**.

---

## 3. Live `DeepSeek-V4.1-Flash-1017-oQ4e-mtp` (`748B` 4-Bit MLX, `432.04 GB`) on 64 GiB M1 Max

Tested across three progressive storage/streaming tiers using `bench/run_dsv41_bench.py` (Cold Turn 1 + 4 Warm Decode Turns + `512`/`2048`/`4096`-token Prefill Needle Sweep + 5 Tool-Calling & Strict-JSON Probes):
- **Mode A (Pure TB4 — Zero Local Weights):** `0` bytes of `.safetensors` on M1 Max SSD (`6.5 MB` metadata only); `19/384` RAM slots (`0.05`); dense load, routed experts, and all `122.88 GB` Engram tables stream over TB4.
- **Mode B (TB4 + `100 GiB` Local Expert Cache):** `0` static `.safetensors` shards copied to M1 Max; `26/384` RAM slots (`0.068`); bounded `100 GiB` async Rust `NvmeSlabCache` on M1 Max caches hot routed-expert slabs on demand while cold experts and all `122.88 GB` Engram stay on M4.
- **Mode C (Local NVMe Experts + Remote TB4 Engram):** All `80` dense + routed-expert shards (`00003..00082`, `287.92 GiB`) live on M1 Max's `6 GB/s` internal NVMe (`OMLX_TB4_LOCAL_FIRST=1` uses native direct NVMe DMA), while **100% of the Engram tables (`2` shards `00001..00002`, `122.88 GB`) remain permanently remote on M4 over TB4** (`82 GiB` still free on M1 Max SSD, plus `32 GB` persistent SSD KV cache).

### 3.1 Mode A vs Mode B vs Mode C Summary

| Metric (`748B` 4-Bit MLX on 64 GiB M1 Max) | Mode A: Pure TB4 (`0 GB` local weights) | Mode B: TB4 + `100 GiB` Local Expert Cache | **Mode C: Local NVMe Experts + Remote TB4 Engram** | Mode C vs A |
|---|---:|---:|---:|---:|
| **Cold Load (`20.37 GB` dense + `DSpark`)** | `58.87 s` | `53.44 s` | **`19.03 s`** (`13.92 s` hot reload) | **`3.09×` faster** |
| **Cold Decode (`Turn 1`, `64` tok) / TPOT** | `0.38 tok/s` (`2,632 ms`) | `1.18 tok/s` (`847 ms`) | **`2.45 tok/s` (`408 ms`)** | **`6.45×`** |
| **Warm Decode (`Turns 2–5` mean) / TPOT** | `0.34 tok/s` (`2,941 ms`) | `1.10 tok/s` (`909 ms`) | **`2.14 tok/s` (`467 ms`)** | **`6.29×`** |
| **Peak Tool-Call Decode / TPOT** | `0.47 tok/s` (`2,128 ms`) | `1.67 tok/s` (`599 ms`) | **`3.06 tok/s` (`327 ms`)** | **`6.51×`** |
| **Prefill `512` (`738` tok) / TTFT (`needle=True`)** | `5.22 tok/s` / `141.45 s` | `6.83 tok/s` / `108.08 s` | **`34.01 tok/s` / `21.70 s`** | **`6.52×`** |
| **Prefill `2048` (`2,673` tok) / TTFT (`needle=True`)** | `16.75 tok/s` / `159.60 s` | `19.67 tok/s` / `135.90 s` | **`83.21 tok/s` / `32.13 s`** | **`4.97×`** |
| **Prefill `4096` (`5,253` tok) / TTFT (`needle=True`)** | — | — | **`77.90 tok/s` / `67.43 s`** | — |
| **TB4 Traffic (Entire 12-Prompt Suite)** | `2,693.07 GB` (`2.69 TB`) | `1,057.33 GB` (`-60.7%`) | **`43.42 MiB`** (`0` expert RPCs, `1,617` Engram RPCs!) | **`-99.998%`** |
| **`DSpark` 3-Layer MTP Accept (`tok/cycle`)** | `83.57%` (`3.83`) | `83.37%` (`3.85`, peak `5.00`) | **`82.62%` (`3.77`, peak `5.20` live)** | Lossless |
| **Tool & JSON Probes / Repetition Loops** | `4/5` (`3/4` tools) / `0` | `4/5` (`3/4` tools) / `0` | **`4/5` (`3/4` tools) / `0`** | Exact parity |
| **M1 Max Wired RAM / New Swap** | `34.7 GiB` / `0` | `39.7 GiB` / `0` | **`39.7 GiB` / `0`** | Swap-free |

### 3.2 Per-Probe Breakdown (Mode A vs Mode B vs Mode C)

| Probe | Result | Mode A `tok/s` (TPOT) | Mode B `tok/s` (TPOT) | **Mode C `tok/s` (TPOT)** | Speedup (C vs A) |
|---|---|---:|---:|---:|---:|
| `tool_call_read` | **PASS** | `0.47` (`2,128 ms`) | `1.20` (`833 ms`) | **`3.06` (`327 ms`)** | **`6.51×`** |
| `tool_call_patch_multiarg` | Inspect-first* | `0.40` (`2,500 ms`) | `1.13` (`885 ms`) | **`2.56` (`391 ms`)** | **`6.40×`** |
| `tool_call_terminal` | **PASS** | `0.43` (`2,326 ms`) | `1.67` (`599 ms`) | **`2.84` (`352 ms`)** | **`6.60×`** |
| `tool_call_memory_schema` | **PASS** | `0.39` (`2,564 ms`) | `1.49` (`671 ms`) | **`2.55` (`392 ms`)** | **`6.54×`** |
| `strict_json_math` | **PASS** | `0.36` (`2,778 ms`) | `0.98` (`1,020 ms`) | **`2.22` (`450 ms`)** | **`6.17×`** |

*\*Identical cautious behavior (`read_file` before blind `patch`) across all three modes, confirming bit-consistent sampling.*

### 3.3 Mode C Controlled Eviction A/B: `SLRU` vs Stock `oMLX` Decayed-LFU (`26/384` Slots)

| Metric (`DeepSeek-V4.1`, Mode C `26/384` Slots, Clean Matched Cache) | `OMLX_TB4_EVICTION=slru` (`20%/80%`) | **Stock `oMLX` Decayed-LFU** | Verdict |
|---|---:|---:|---|
| Cold / Warm Decode (`64` tok) | `2.38` / `2.10 tok/s` (`1.59` wall) | `2.04` / `2.10 tok/s` (`1.60` wall) | Dead-even warm |
| Prefill `512` / `2048` / `4096` (`needle=True`) | `32.80` / `73.86` / `78.26 tok/s` | **`32.82` / `83.30` / `90.20 tok/s`** | **LFU wins (`+12.8%` 2K, `+15.3%` 4K)** |
| Cumulative Slot Hit Rate (`40` banks) | `42.28%` (`2,669.6 GiB` NVMe read) | **`43.39%` (`2,534.7 GiB` NVMe read)** | **LFU wins (`+1.11 pp`, `-135 GiB` read)** |
| Tool Probes / Peak Probe / MTP | `4/5` / `3.07` (`read`) / `82.62%` | `4/5` / `3.01` (`read`) / `79.61%` | Exact `4/5` parity |

*Root cause:* At `6.8%` capacity (`26` slots), SLRU's `20%` probation segment has `5` slots (`< top_k = 6`), causing cold tokens to overflow into `protected`; continuous exponentially-decayed LFU avoids that probation cliff.

### 3.4 Standalone Pure-MLX `DeepSeek-V4.1-Flash` + `DSpark` MTP (Zero `oMLX` Runtime Imports)

Executed live on M1 Max against the real `432.04 GB` `DeepSeek-V4.1-Flash-1017-oQ4e-mtp` checkpoint via `bench/bench_dsv41_standalone.py` (`--expert-source local --engram-source tb4 --slots 26 --policy slru --enable-mtp`, verified `"omlx" not in sys.modules`):

| Metric (`DeepSeek-V4.1-Flash` `748B` 4-Bit Standalone Pure-MLX v1) | Measured Result | Notes |
|---|---:|---|
| **Greedy Parity vs `oMLX 0.8.5` (`p1`, `22` tok, non-MTP & `--enable-mtp`)** | **`22 / 22` (`100.0%`)** | `0` token divergence (`max_abs_logprob_diff = 0.1083`) |
| **Greedy Parity vs `oMLX 0.8.5` (`p2`, `32` tok, `--enable-mtp`)** | **`20 / 20` prefix match** | Flipped only on a `25.7%` BF16 tie at step 21 and reconverged |
| **Cold Model Load** | **`6.25 s`** | **`3.04×` faster** than `oMLX`'s `19.03 s` (`37.15 GiB` active, `0` swap) |
| **Native Rust `SLRU` Page Table (`26` slots, `os.preadv`)** | **`55.42%` hit rate** | `55,070` hits / `44,290` misses; `3.33 GB/s` avg (`5.39 GB/s` peak) NVMe |
| **Remote TB4 `RemoteEngramTable` (`TBMOE v1`)** | **`0.838 ms` p50** | `7.913 ms` p99; `3.18 MB` total remote bytes |
| **`DSpark` 3-Layer MTP** | **`3.50 tok/step`** | `45/85 = 52.94%` accept, deterministic cold & warm |
| **v1 Throughput (`104`-tok prompt, `64`-tok cold / warm)** | **`0.204` / `0.203 tok/s`** (`4,904 ms` TPOT) | Prefill `1.63` / `1.49 tok/s` (`TTFT 63.7s` / `69.8s`); `196.6 s` in per-layer `preadv → numpy → mx.array → slice_update` copies (clear v2 zero-copy `memoryview` optimization target) |

---

## 4. Live Multi-Turn WebChat Stress Test: Model-Swap Web Search & SSD KV Cache Persistence

Tested live against Mode C (`32 GB` paged SSD KV cache) over a **76-minute, 5-turn heavy-web-search conversation** reaching **`18,869` context tokens** with repeated full 64 GiB model swaps (`748B DeepSeek-V4.1` → unload → load `35B Qwen4` summarizer → compress raw search pages → unload → reload `748B DeepSeek-V4.1`):

| Turn / Pass | Context (`prompt` tok) | SSD KV Restored (`cached / prior`) | SSD Restore Latency | TTFT | Generated (`tok/s` / TPOT) | Summarizer Compression (`fallback=False`) |
|---|---:|---:|---:|---:|---:|---|
| **T1 / P1** (cold) | `429` | `0` (new chat) | — | `33.0 s` | `114` (`2.8` / `357 ms`) | `3,155` + `3,867` chars (`32.7–42.7 tok/s`) |
| **T1 / P2** (post-swap #1) | `2,746` | **`427 / 429` (`99.53%`)** | `10.87 ms` (`1` blk) | `40.8 s` | `154` (`2.4` / `417 ms`) | `3,334` + `3,094` chars (`32.5–39.2 tok/s`) |
| **T1 / P3** (budget=0) | `4,909` | **`2,744 / 2,746` (`99.93%`)** | `11.16 ms` (`1` blk) | `42.6 s` | **`2,373` (`2.26` / `442 ms`)** | `24.3m` continuous chunked SSE stream, `0` drops |
| **T2 / P1** (multi-turn) | `6,458` | **`4,907 / 4,909` (`99.96%`)** | `6.36 ms` (`1` blk) | `31.2 s` | `308` (`2.4` / `417 ms`) | `4` parallel briefs (`4,666–5,991` chars, `39–40 tok/s`) |
| **T2 / P2** (post-swap #3) | `13,796` | **`6,456 / 6,458` (`99.97%`)** | `10.25 ms` (`1` blk) | `89.9 s` | `578` (`2.2` / `455 ms`) | `3` parallel briefs (`5,137–5,445` chars, `38–41 tok/s`) |
| **T2 / P3** (budget=0) | **`18,869`** | **`13,794 / 13,796` (`99.99%`)** | **`17.17 ms` (`2` blks)** | — | — | Interrupted mid-prefill by concurrent VM RAM spike |
| **T5 / P1** (post-spike) | `6,455` | **`4,907 / 4,909` (`99.96%`)** | `12.04 ms` (`1` blk) | `39.3 s` | `267` (`2.2` / `455 ms`) | `5,414` + `5,802` chars (`43.4–46.7 tok/s`) |
| **T5 / P2** (post-swap #5) | **`9,866`** | **`6,453 / 6,455` (`99.97%`)** | **`10.47 ms` (`1` blk)** | `62.7 s` | **`3,099` (`2.14` / `467 ms`)** | `swap_total = 26.66 s` (`reload = 15.71 s`), `29.7m`, `0` drops |

### Key WebChat Findings
- **Full 64 GiB Model-Swap Round-Trip:** **`24.5–26.7 s`** (`1.42s` unload `DSv4.1` + `8.28s` load `35B` + `0.92s` unload `35B` + `13.9–15.7s` hot reload `DSv4.1`).
- **SSD KV Cache Survival:** **`99.53%–99.99%`** of prior prompt restored in **`6.4–17.2 ms`** across every single full model eviction, growing SSD cache cleanly from `1.4 GB → 5.0 GB` (`15.5%` of `32 GB` cap).
- **Search Summarizer Quality:** **`13/13` non-fallback** (`0%` fallback), compressing `287.4K → 62.1K` raw web chars (`4.63×`, mean `4,780` chars/brief) at **`32.5–46.7 tok/s`** with thinking disabled (`chat_template_kwargs: {"enable_thinking": false}`).
- **Streaming Reliability:** `261` SSE keepalive heartbeats, **`0` reconnects / `0` `"Load failed"` drops** across `24.3m` and `29.7m` continuous streams.

---

## 5. Hardware Roofline & Remaining Ceiling on 64 GiB M1 Max

| Configuration | Bottleneck | Measured / Projected Decode `tok/s` (TPOT) |
|---|---|---:|
| **Mode A** (`0.05` RAM + pure TB4 to external SSD) | External SSD random `pread` (`~3.1 ms`, `~1.3 GB/s`) + `19`-slot thrashing | **`0.34 – 0.47 tok/s`** (`2,128 – 2,941 ms`) *(measured)* |
| **Mode B** (`0.068` RAM + `100 GiB` M1 Max NVMe cache + TB4) | Remaining `~39%` cold misses hitting external SSD | **`1.10 – 1.67 tok/s`** (`599 – 909 ms`) *(measured)* |
| **Mode C** (`0.068` = `26/384` RAM + `288 GiB` local M1 NVMe + remote TB4 Engram) | M1 Max `6 GB/s` internal NVMe (`~1.2–1.5s`/MTP cycle) | **`2.14 – 3.06 tok/s`** (`327 – 467 ms`) *(measured)* |
| **Dedicated 64 GiB Ceiling** (`iogpu.wired_limit_mb=55296`, `45–48/384` RAM slots + local NVMe + SLRU + coalesced slabs) | M1 Max `6 GB/s` internal NVMe (`~0.75–0.90s`/MTP cycle) | **`~3.5 – 6.0 tok/s`** (`165 – 285 ms`) *(projected)* |
| **Hypothetical 100%-RAM Ceiling** (`512 GiB` M1 Max, zero I/O) | M1 Max `400 GB/s` unified memory | `~12–14 tok/s` (1 tok/cyc) / `~22–28 tok/s` (w/ `DSpark`) |
