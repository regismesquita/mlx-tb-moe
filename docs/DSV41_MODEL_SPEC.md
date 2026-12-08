# DeepSeek-V4.1-Flash Standalone Pure-MLX Model Specification

**Target Package:** `python/mlx_tb_moe/models/deepseek_v41/` (zero `oMLX` runtime imports)
**Reference Checkpoint:** `mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp` (82 safetensors shards, 1,838 tensors, `432.03 GB`)
**Purpose:** Complete, self-contained mathematical, tensor-key, quantization, caching, and `mlx_tb_moe` integration blueprint for implementing a standalone pure-MLX `DeepSeek-V4.1-Flash` text+MTP engine backed directly by `mlx_tb_moe`'s Rust SLRU `PagedExpertBank` (`libtbmoe_client.dylib`) and `RemoteEngramTable` (`TBMOE v1` over Thunderbolt 4).

---

## Table of Contents

1. [Configuration Schema & Quantization Map (`text_config` + `omlx_deepseek_v41`)](#1-configuration-schema--quantization-map)
2. [Complete Tensor Key Catalog & Shapes](#2-complete-tensor-key-catalog--shapes)
3. [Core Primitives: RMSNorm, Dynamic FP8/FP4 Activation Quantization, Packed KV & RoPE](#3-core-primitives)
4. [Manifold-Constrained Hyper-Connections (`mHC`) & Block Execution Order](#4-manifold-constrained-hyper-connections-mhc--block-execution-order)
5. [CED / CSA2 Sparse Attention, Compressor, Indexer & KV Cache](#5-ced--csa2-sparse-attention-compressor-indexer--kv-cache)
6. [Engram Conditional N-Gram Memory & `RemoteEngramTable` Wiring](#6-engram-conditional-n-gram-memory--remoteengramtable-wiring)
7. [Mixture-of-Experts (MoE) & Rust SLRU `PagedExpertBank` Wiring](#7-mixture-of-experts-moe--rust-slru-pagedexpertbank-wiring)
8. [DSpark 3-Layer Multi-Token Prediction (`mtp.0..2`)](#8-dspark-3-layer-multi-token-prediction-mtp02)
9. [Standalone Module Layout, Loading Plan & Numerical Parity Verification](#9-standalone-module-layout-loading-plan--numerical-parity-verification)
10. [Attribution & Licensing](#10-attribution--licensing)

---

## 1. Configuration Schema & Quantization Map

### 1.1 Exact `config.json` Fields (`DeepSeek-V4.1-Flash-1017-oQ4e-mtp`)

Top-level fields:
- `architectures`: `["DeepseekV41ForCausalLM"]`
- `model_type`: `"deepseek_v41"`
- `dtype`: `"bfloat16"`
- `bos_token_id`: `0`, `eos_token_id`: `1`, `pad_token_id`: `2`, `image_token_id`: `129264`

Exact `text_config` fields (and their canonical internal names):

| `config.json` (`text_config`) Key | Exact Value | Notes / Role |
| --- | --- | --- |
| `vocab_size` | `129280` | Embedding & LM head rows |
| `hidden_size` (`dim`) | `5120` | Model dimension per residual stream |
| `moe_intermediate_size` (`moe_inter_dim`) | `2304` | SwiGLU hidden dim for both routed and shared experts |
| `num_hidden_layers` (`n_layers`) | `40` | Backbone layers `0..39` |
| `num_attention_heads` (`n_heads`) | `64` | Query heads |
| `num_key_value_heads` | `1` | Single shared latent KV head (`K == V`) |
| `head_dim` | `512` | Dimension of each Q head and the single KV latent |
| `qk_rope_head_dim` (`rope_head_dim`) | `64` | RoPE applied to the **last 64 dims** of `head_dim` and `index_head_dim` |
| `q_lora_rank` | `1280` | Query LoRA bottleneck (`dim -> 1280 -> 64 * 512`) |
| `o_lora_rank` | `1024` | Per-group output LoRA rank |
| `o_groups` | `8` | Output heads partitioned into `8` groups of `8` heads (`4096` dims/group) |
| `hidden_act` | `"silu"` | SwiGLU activation |
| `swiglu_limit` | `10.0` | Clamp `gate <= 10.0`, `up in [-10.0, 10.0]` before SiLU product |
| `rms_norm_eps` (`norm_eps`) | `1e-20` | **Critical:** `1e-20`, NOT `1e-6` |
| `tie_word_embeddings` | `false` | Separate `embed.weight` and `head.weight` |
| `max_position_embeddings` | `1048576` | 1M max context |
| `rope_theta` | `10000` | Local RoPE base (layers `0, 1` and DSpark MTP `0..2`) |
| `compress_rope_theta` | `160000` | Compressed/global RoPE base (layers `2..39`) |
| `rope_scaling` | `{rope_type: "yarn", factor: 16, beta_fast: 32, beta_slow: 1, original_max_position_embeddings: 65536}` | Applied **only** when `compressed=True` (`compress_ratios[L] > 0`, i.e., layers `2..39`) |
| `n_routed_experts` | `384` | Backbone routed experts per layer |
| `n_shared_experts` | `1` | Backbone & MTP dense shared expert per layer |
| `num_experts_per_tok` | `6` | Backbone `top_k` routed experts |
| `scoring_func` | `"sqrtsoftplus"` | `sqrt(logaddexp(raw, 0))` with `gate_temp = 1.0` |
| `topk_method` | `"noaux_tc"` | Selection via `scores + bias`, weights taken from unbiased `scores` |
| `norm_topk_prob` | `true` | Normalize selected `top_k` scores by `sum + 1e-20` |
| `routed_scaling_factor` (`route_scale`) | `1.5` | Multiply normalized top-k weights by `1.5` |
| `sliding_window` (`window_size`) | `128` | Local causal SWA window (and DSpark context ring length) |
| `compress_ratios` | `[0, 0, 2×18, 1×20, 0, 0, 0]` (length 43) | Layers `0..1`: `0` (local only); `2..19`: `2` (2:1 gated pool); `20..39`: `1` (1:1); MTP `40..42`: `0` |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | Layers owning `compressor`, `indexer.{wk, k_norm}`, and persistent compressed KV/index caches |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | Layers running the sparse `Indexer` to produce `shared["idx"]` |
| `index_n_heads` | `32` | Indexer query heads |
| `index_head_dim` | `128` | Indexer head dim (`RoPE` on last 64 dims) |
| `index_topk` | `512` | Max compressed KV entries selected per query |
| `candidate_source_layer_id` | `20` | Layer producing pre-filtered block candidates for layers `24, 28, 32, 36` |
| `candidate_topk_blocks` | `2048` | Top blocks retained at layer 20 |
| `candidate_block_size` | `8` | Compressed keys per block (`2048 * 8 = 16,384` candidates) |
| `hc_mult` | `4` | Parallel residual streams in mHC |
| `hc_sinkhorn_iters` | `20` | Sinkhorn-Knopp iterations on `4x4` stream mixing matrix |
| `hc_eps` | `1e-6` | Stability floor added to `pre`, initial `comb`, and Sinkhorn denominators |
| `engram_layer_ids` | `[1, 14]` | Backbone layers containing an `Engram` module |
| `engram_num_embeddings` | `[384006168, 384016682]` | Exact prime-summed row counts for layers 1 and 14 |
| `engram_max_ngram_size` | `4` | N-gram orders `2, 3, 4` (`depth = 3`) |
| `engram_vocab_size` | `16000000` | Starting bucket size for prime search per `(order, head)` |
| `engram_n_heads` | `8` | Hash heads per n-gram order (`3 * 8 = 24` total hashes/layer) |
| `engram_head_dim` | `256` | Embedding dim per hash head (`24 * 256 = 6144` concat dim) |
| `engram_pad_token_id` | `2` | Raw token ID mapped through `token_map` to form `pad_id` |
| `engram_compressed_vocab_size` | `99092` | Exact size of Unicode-normalized tokenizer vocabulary |
| `num_nextn_predict_layers` | `3` | DSpark stages `mtp.0`, `mtp.1`, `mtp.2` |
| `dspark_block_size` | `5` | Parallel draft block width (`1` seed token + `4` noise tokens) |
| `dspark_noise_token_id` | `128799` | Mask/noise token ID filling draft slots `1..4` |
| `dspark_target_layer_ids` | `[37, 38, 39]` | Target backbone layers whose **pre-block** mean-pooled `h` feeds `mtp.0.main_proj` |
| `dspark_markov_rank` | `256` | Low-rank dimension of `MarkovHead` and `ConfidenceHead` input |
| `dspark_n_routed_experts` | `128` | Routed experts per DSpark stage |
| `dspark_num_experts_per_tok` | `3` | Active routed experts per token per DSpark stage |

> **Vision keys (`vision_config`, `vision.*`, `aligner.*`):** Present in the checkpoint for VLM use, and `ffn.gate.bias_vl` is present on every backbone and MTP layer. For standalone text-only serving, ignore all `vision.*` and `aligner.*` weights (and ignore `bias_vl` when `image_mask is None`).

---

### 1.2 Exact `omlx_deepseek_v41` Quantization Map

The checkpoint stores an `omlx_deepseek_v41` metadata object (`version: 1`) listing every quantized `Linear`/`SwitchLinear` module under `quantized_modules`. **All MXFP modules implicitly use `group_size = 32` and have NO `biases` tensor.** All Engram embedding tables use MLX `affine` 4-bit quantization (`group_size = 32`, `scales: BF16`, `biases: BF16`).

| Format | `bits` | `group_size` | `mode` | Stored Tensors & Dtypes | Dynamic FP8 `act_quant` on Input? | Exact Matching Modules |
| --- | :---: | :---: | :---: | --- | :---: | --- |
| **MXFP4** | `4` | `32` | `"mxfp4"` | `weight: U32`, `scales: U8` (E8M0), no biases | **Yes** (FP8 E4M3FN UE8M0 group-32) | `layers.{0..39}.ffn.experts.{w1,w2,w3}`, `mtp.{0..2}.ffn.experts.{w1,w2,w3}` |
| **MXFP8** | `8` | `32` | `"mxfp8"` | `weight: U32`, `scales: U8` (E8M0), no biases | **Yes** (FP8 E4M3FN UE8M0 group-32) | `layers.{0..39}.attn.{wq_a,wq_b,wkv,wo_b}`, `layers.{2,8,14,20,24,28,32,36}.attn.indexer.wq_b`, `layers.{1,14}.engram.wkv`, `layers.{0..39}.ffn.shared_experts.{w1,w2,w3}`, `mtp.{0..2}.attn.{wq_a,wq_b,wkv,wo_b}`, `mtp.{0..2}.ffn.shared_experts.{w1,w2,w3}`, `mtp.0.main_proj` |
| **Affine-4** | `4` | `32` | `"affine"` | `weight: U32`, `scales: BF16`, `biases: BF16` | N/A (row lookup + `mx.dequantize`) | `layers.{1,14}.engram.embed` (`160 B/row` = `128 B` weight + `16 B` scales + `16 B` biases) |
| **BF16** | `16` | — | dense | `weight: BF16` | No (except `wo_a` receives FP8-rounded `out`) | `embed.weight`, `head.weight`, `norm.weight`, all `attn_norm`/`ffn_norm`/`q_norm`/`kv_norm`, `attn.wo_a`, `attn.compressor.{norm,wkv,wgate}`, `attn.indexer.{wk,k_norm,weights_proj}`, `engram.{q_weight,k_weight}`, `ffn.gate.weight`, `mtp.0.main_norm`, `mtp.2.{norm,markov_head.{embed,head},confidence_head.proj}` |
| **FP32** | `32` | — | dense | `F32` tensor | No (kept strictly in FP32) | `attn.attn_sink`, `ffn.gate.{bias,bias_vl}`, `hc_{attn,ffn}_{fn,base,scale}` (backbone & MTP) |

**Exact Packing Formula Check (MLX `quantized_matmul` / `gather_qmm`):**
- `mxfp8`: `weight` last dim = `in_features * 8 / 32 = in_features / 4` (`uint32`), `scales` last dim = `in_features / 32` (`uint8` E8M0).
- `mxfp4`: `weight` last dim = `in_features * 4 / 32 = in_features / 8` (`uint32`), `scales` last dim = `in_features / 32` (`uint8` E8M0).
- `affine` 4-bit: `weight` last dim = `256 * 4 / 32 = 32` (`uint32`), `scales`/`biases` last dim = `256 / 32 = 8` (`bfloat16`).

---

## 2. Complete Tensor Key Catalog & Shapes

Verified directly from all 82 safetensors headers of `DeepSeek-V4.1-Flash-1017-oQ4e-mtp`.

### 2.1 Top-Level Language Model Keys

| Tensor Key | Dtype | Shape | Notes |
| --- | :---: | --- | --- |
| `language_model.embed.weight` | `BF16` | `(129280, 5120)` | Shared by backbone and DSpark MTP |
| `language_model.norm.weight` | `BF16` | `(5120,)` | Final RMSNorm (`eps=1e-20`) |
| `language_model.head.weight` | `BF16` | `(129280, 5120)` | Shared by backbone and DSpark MTP; FP32 matmul |

### 2.2 Per-Layer Backbone Keys (`L in 0..39`)

| Tensor Key Pattern | Layers `L` | Dtype | Exact Shape | Quant Mode |
| --- | --- | :---: | --- | :---: |
| `language_model.layers.{L}.attn_norm.weight` | `0..39` | `BF16` | `(5120,)` | — |
| `language_model.layers.{L}.ffn_norm.weight` | `0..39` | `BF16` | `(5120,)` | — |
| `language_model.layers.{L}.hc_attn_fn` | `0..39` | `F32` | `(24, 20480)` | — |
| `language_model.layers.{L}.hc_attn_base` | `0..39` | `F32` | `(24,)` | — |
| `language_model.layers.{L}.hc_attn_scale` | `0..39` | `F32` | `(3,)` | — |
| `language_model.layers.{L}.hc_ffn_fn` | `0..39` | `F32` | `(24, 20480)` | — |
| `language_model.layers.{L}.hc_ffn_base` | `0..39` | `F32` | `(24,)` | — |
| `language_model.layers.{L}.hc_ffn_scale` | `0..39` | `F32` | `(3,)` | — |
| `language_model.layers.{L}.attn.attn_sink` | `0..39` | `F32` | `(64,)` | — |
| `language_model.layers.{L}.attn.wq_a.{weight,scales}` | `0..39` | `U32`, `U8` | `(1280, 1280)`, `(1280, 160)` | `mxfp8` |
| `language_model.layers.{L}.attn.q_norm.weight` | `0..39` | `BF16` | `(1280,)` | — |
| `language_model.layers.{L}.attn.wq_b.{weight,scales}` | `0..39` | `U32`, `U8` | `(32768, 320)`, `(32768, 40)` | `mxfp8` |
| `language_model.layers.{L}.attn.wkv.{weight,scales}` | `0..39` | `U32`, `U8` | `(512, 1280)`, `(512, 160)` | `mxfp8` |
| `language_model.layers.{L}.attn.kv_norm.weight` | `0..39` | `BF16` | `(512,)` | — |
| `language_model.layers.{L}.attn.wo_a.weight` | `0..39` | `BF16` | `(8192, 4096)` | dense (reshape `(8, 1024, 4096)`) |
| `language_model.layers.{L}.attn.wo_b.{weight,scales}` | `0..39` | `U32`, `U8` | `(5120, 2048)`, `(5120, 256)` | `mxfp8` |
| `language_model.layers.{L}.attn.compressor.wkv.weight` | `2, 8, 14, 20` | `BF16` | `(512, 5120)` | — |
| `language_model.layers.{L}.attn.compressor.wgate.weight` | `2, 8, 14` | `BF16` | `(512, 5120)` | only when `ratio > 1` |
| `language_model.layers.{L}.attn.compressor.norm.weight` | `2, 8, 14, 20` | `BF16` | `(512,)` | — |
| `language_model.layers.{L}.attn.indexer.wq_b.{weight,scales}` | `2, 8, 14, 20, 24, 28, 32, 36` | `U32`, `U8` | `(4096, 320)`, `(4096, 40)` | `mxfp8` |
| `language_model.layers.{L}.attn.indexer.weights_proj.weight` | `2, 8, 14, 20, 24, 28, 32, 36` | `BF16` | `(32, 5120)` | — |
| `language_model.layers.{L}.attn.indexer.wk.weight` | `2, 8, 14, 20` | `BF16` | `(128, 512)` | — |
| `language_model.layers.{L}.attn.indexer.k_norm.weight` | `2, 8, 14, 20` | `BF16` | `(128,)` | — |
| `language_model.layers.{L}.engram.embed.{weight,scales,biases}` | `1, 14` | `U32`, `BF16`, `BF16` | `(N_L, 32)`, `(N_L, 8)`, `(N_L, 8)` | `affine` 4-bit (`122.88 GB` total, **offloaded via TB4**) |
| `language_model.layers.{L}.engram.wkv.{weight,scales}` | `1, 14` | `U32`, `U8` | `(25600, 1536)`, `(25600, 192)` | `mxfp8` |
| `language_model.layers.{L}.engram.{q_weight,k_weight}` | `1, 14` | `BF16` | `(4, 5120)` | — |
| `language_model.layers.{L}.ffn.gate.weight` | `0..39` | `BF16` | `(384, 5120)` | — |
| `language_model.layers.{L}.ffn.gate.{bias,bias_vl}` | `0..39` | `F32` | `(384,)` | — |
| `language_model.layers.{L}.ffn.shared_experts.w1.{weight,scales}` | `0..39` | `U32`, `U8` | `(2304, 1280)`, `(2304, 160)` | `mxfp8` |
| `language_model.layers.{L}.ffn.shared_experts.w3.{weight,scales}` | `0..39` | `U32`, `U8` | `(2304, 1280)`, `(2304, 160)` | `mxfp8` |
| `language_model.layers.{L}.ffn.shared_experts.w2.{weight,scales}` | `0..39` | `U32`, `U8` | `(5120, 576)`, `(5120, 72)` | `mxfp8` |
| `language_model.layers.{L}.ffn.experts.w1.{weight,scales}` | `0..39` | `U32`, `U8` | `(384, 2304, 640)`, `(384, 2304, 160)` | `mxfp4` (**offloaded via TB4 SLRU**) |
| `language_model.layers.{L}.ffn.experts.w3.{weight,scales}` | `0..39` | `U32`, `U8` | `(384, 2304, 640)`, `(384, 2304, 160)` | `mxfp4` (**offloaded via TB4 SLRU**) |
| `language_model.layers.{L}.ffn.experts.w2.{weight,scales}` | `0..39` | `U32`, `U8` | `(384, 5120, 288)`, `(384, 5120, 72)` | `mxfp4` (**offloaded via TB4 SLRU**) |

**Memory Footprints (Exact Byte Counts):**
- **Engram tables (`layers.{1,14}.engram.embed.*`, shards `00001` & `00002`):** `122.88 GB` (`160 B/row`). Never loaded locally; queried row-by-row over TB4 via `RemoteEngramTable`.
- **Routed Experts (`layers.{0..39}.ffn.experts.*`):** `18,800,640 B = 17.93 MiB` per expert (`w1`: `6,266,880 B`, `w3`: `6,266,880 B`, `w2`: `6,266,880 B`). Across `40 * 384 = 15,360` experts = `268.94 GiB`. Served into fixed VRAM slot budget `K` per layer via `RustPagedExpertBank` (`SLRU`).
- **Always-Resident Backbone Non-Expert Weights (embed + head + norms + mHC + attn + compressor + indexer + engram.{wkv,q,k} + gate + shared_experts):** `~15.6 GiB` total! Fits effortlessly on a 64 GB Mac alongside a 20–35 GiB SLRU expert cache (`K = 32..56` slots/layer).

### 2.3 DSpark MTP Keys (`S in 0, 1, 2`)

| Tensor Key Pattern | Stages `S` | Dtype | Exact Shape | Quant Mode |
| --- | --- | :---: | --- | :---: |
| `language_model.mtp.0.main_proj.{weight,scales}` | `0` only | `U32`, `U8` | `(5120, 3840)`, `(5120, 480)` | `mxfp8` (`15360 -> 5120`) |
| `language_model.mtp.0.main_norm.weight` | `0` only | `BF16` | `(5120,)` | — |
| `language_model.mtp.{S}.{attn_norm,ffn_norm}.weight` | `0, 1, 2` | `BF16` | `(5120,)` | — |
| `language_model.mtp.{S}.hc_{attn,ffn}_{fn,base,scale}` | `0, 1, 2` | `F32` | `(24, 20480)`, `(24,)`, `(3,)` | — |
| `language_model.mtp.{S}.attn.{attn_sink,wq_a,q_norm,wq_b,wkv,kv_norm,wo_a,wo_b}` | `0, 1, 2` | same as backbone | same as backbone (no compressor/indexer) | `wq_a,wq_b,wkv,wo_b`: `mxfp8` |
| `language_model.mtp.{S}.ffn.gate.{weight,bias,bias_vl}` | `0, 1, 2` | `BF16`, `F32`, `F32` | `(128, 5120)`, `(128,)`, `(128,)` | — |
| `language_model.mtp.{S}.ffn.shared_experts.{w1,w3,w2}` | `0, 1, 2` | `U32`, `U8` | same as backbone shared experts | `mxfp8` |
| `language_model.mtp.{S}.ffn.experts.w1.{weight,scales}` | `0, 1, 2` | `U32`, `U8` | `(128, 2304, 640)`, `(128, 2304, 160)` | `mxfp4` |
| `language_model.mtp.{S}.ffn.experts.w3.{weight,scales}` | `0, 1, 2` | `U32`, `U8` | `(128, 2304, 640)`, `(128, 2304, 160)` | `mxfp4` |
| `language_model.mtp.{S}.ffn.experts.w2.{weight,scales}` | `0, 1, 2` | `U32`, `U8` | `(128, 5120, 288)`, `(128, 5120, 72)` | `mxfp4` |
| `language_model.mtp.2.norm.weight` | `2` only | `BF16` | `(5120,)` | — |
| `language_model.mtp.2.markov_head.{embed,head}.weight` | `2` only | `BF16` | `(129280, 256)` | — |
| `language_model.mtp.2.confidence_head.proj.weight` | `2` only | `BF16` | `(1, 5376)` | `5376 = 5120 + 256` |

*(All 3 DSpark stages together occupy `~7.5 GiB`: `6.72 GiB` in `3 * 128` MXFP4 experts + `~0.8 GiB` dense/MXFP8.)*

---

## 3. Core Primitives

### 3.1 RMSNorm

All RMSNorms accumulate variance in `float32` and cast back to the input activation dtype (`bfloat16`), with `eps = 1e-20`:

$$\text{RMSNorm}(x; w, \varepsilon) = \text{cast}_{\text{dtype}(x)}\!\left(\frac{x_{\text{f32}}}{\sqrt{\frac{1}{D}\sum_{d=0}^{D-1} x_{\text{f32},d}^2 + \varepsilon}} \cdot w\right)$$

### 3.2 Dynamic FP8 / FP4 Activation Quantization (`act_quant`) & Packed KV Format

DeepSeek-V4.1-Flash performs **dynamic per-group activation quantization** (round-trip to FP8/FP4 grid) at specific points in the graph. Matching these round-trips is essential for tight numerical parity against the reference checkpoint.

Let $x$ have last dimension $D$ divisible by `group_size` $G$, reshaped into groups $g \in \mathbb{R}^{G}$ in `float32`.

| Mode | `(bits, G, e4m3_scale)` | Max Value $L$ | `amax` Floor $m$ | Scale Rule | Element Grid | Used Where |
| --- | :---: | :---: | :---: | --- | --- | --- |
| **FP8 UE8M0** | `(8, 32, False)` | `448.0` | `1e-4` | $s = 2^{\lceil \log_2(\text{amax} \cdot (1/448)) \rceil}$ (exact IEEE-754 exponent + 1 if mantissa $\neq 0$) | E4M3FN round-to-nearest-even (subnormal step $2^{-9}$) | Input to every MXFP8/MXFP4 projection; `o` after inverse RoPE before `wo_a`; SwiGLU hidden before `w2`; Local window KV (`cache[1]`, `528 B/row`); DSpark ring KV |
| **FP4 E4M3-scale** | `(4, 16, True)` | `6.0` | $6 \cdot 2^{-9}$ | $s = \text{round\_fp8}(\text{amax} / 6.0)$ (exact FP32 division, then E4M3FN) | E2M1 levels $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ (ties to even code) | Compressed global KV (`cache[2]`, `288 B/row`) |
| **FP4 UE8M0** | `(4, 32, False)` | `6.0` | $6 \cdot 2^{-126}$ | $s = 2^{\lceil \log_2(\text{amax} \cdot (1/6)) \rceil}$ | E2M1 levels $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ (ties to even code) | Indexer queries `q_idx` and packed Indexer keys `k_idx` (`cache[3]`, `68 B/row`) |

**Exact E2M1 Rounding Thresholds (ties to even code):**
For $a = |\text{clip}(v / s, -6, 6)|$:
- `code = 1 (0.5)` if $a > 0.25$
- `code = 2 (1.0)` if $a \ge 0.75$
- `code = 3 (1.5)` if $a > 1.25$
- `code = 4 (2.0)` if $a \ge 1.75$
- `code = 5 (3.0)` if $a > 2.50$
- `code = 6 (4.0)` if $a \ge 3.50$
- `code = 7 (6.0)` if $a > 5.00$
Sign bit is bit 3 (`0x8` if `scaled < 0`).

**Exact `round_fp8` (E4M3FN round-to-nearest-even):**
```python
a = mx.minimum(mx.abs(x.astype(mx.float32)), 448.0)
exp = ((a.view(mx.uint32) >> 23) & 0xFF).astype(mx.int32) - 127
step = ((mx.maximum(exp - 3, -9) + 127).astype(mx.uint32) << 23).view(mx.float32)
q = mx.sign(x) * mx.minimum(mx.round(a / step) * step, 448.0)
```

**Exact Packed KV Row Layout (`uint8`):**
Each row of width $D$ is stored as `[value_bytes | scale_bytes]`:
- `bits = 8, G = 32`: `D` bytes of `mx.to_fp8(q)` followed by `D // 32` bytes of `uint8(exponent + 127)` (`512 + 16 = 528 B` for `D=512`).
- `bits = 4, G = 16, e4m3_scale = True`: `D // 2` nibble-packed bytes (`low_nibble = code[2k]`, `high_nibble = code[2k+1]`) followed by `D // 16` bytes of `mx.to_fp8(scale)` (`256 + 32 = 288 B` for `D=512`).
- `bits = 4, G = 32, e4m3_scale = False`: `D // 2` nibble-packed bytes followed by `D // 32` bytes of `uint8(exponent + 127)` (`64 + 4 = 68 B` for `D=128`).

### 3.3 Rotary Position Embeddings (`RoPE` + YaRN + Inverse RoPE)

- **Applied to the LAST `d = qk_rope_head_dim = 64` channels** of the tensor; the leading `D - 64` channels are untouched!
- **Adjacent-pair (interleaved) layout:** reshape the last `64` dims as `(..., 32, 2)` into `(a, b)`.
- **Forward rotation** (in FP32, cast back to input dtype):
  $$a' = a\cos\theta - b\sin\theta, \qquad b' = a\sin\theta + b\cos\theta$$
- **Inverse rotation** (`inverse=True`, used on attention output before `wo_a`): negate $\sin\theta$ (complex conjugate).
- **Two RoPE variants selected by `compressed: bool`:**
  - `compressed = False` (used in layers `0, 1` where `compress_ratios[L] == 0`, and in all 3 DSpark MTP stages):
    `base = rope_theta = 10000.0`, no YaRN (`original_seq_len = 0`).
  - `compressed = True` (used in **layers `2..39`** for **BOTH** local SWA `q`/`kv` **AND** compressed `latent`/`indexer` `q`/`k`!):
    `base = compress_rope_theta = 160000.0`, YaRN with `original_seq_len = 65536`, `factor = 16`, `beta_fast = 32`, `beta_slow = 1`:
    ```python
    exps = np.arange(0, 64, 2, dtype=np.float32) / np.float32(64)
    freqs = (np.float32(1.0) / np.power(np.float64(base), exps.astype(np.float64)).astype(np.float32)).astype(np.float32)
    if original_seq_len > 0:  # compressed=True only
        corr = lambda rot: 64 * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr(beta_fast)), 0)
        high = min(math.ceil(corr(beta_slow)), 63)
        ramp = np.clip((np.arange(32, dtype=np.float32) - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = np.float32(1.0) - ramp
        freqs = (freqs / np.float32(factor)) * (1.0 - smooth) + freqs * smooth
    angles = (pos.astype(np.float32)[:, None] * freqs[None, :]).astype(np.float32).astype(np.float64)
    cos, sin = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
    ```

> **CRITICAL IMPLEMENTATION PITFALL:** In layers `2..39`, `bool(compress_ratios[L])` is `True`, so local window `q`, local window `kv`, and inverse-RoPE on attention output ALL use `compressed=True` (`theta=160000` + YaRN), NOT `theta=10000`!

---

## 4. Manifold-Constrained Hyper-Connections (`mHC`) & Block Execution Order

DeepSeek-V4.1-Flash carries `hc_mult = 4` parallel residual streams: `h` has shape `[B, S, 4, 5120]` (`bfloat16`), and the incoming stream combination weight `pre` has shape `[B, S, 4]` (`float32`).

### 4.1 Initialization (Before Layer 0 — and Before DSpark Stage 0)
```python
h = mx.repeat(embed(input_ids)[..., None, :], 4, axis=-2)             # [B, S, 4, 5120], bf16
pre = mx.broadcast_to((mx.arange(4) == 0).astype(mx.float32), h.shape[:-1])  # [1, 0, 0, 0], fp32
```

### 4.2 Computing Mixing Weights (`hc_mixes`)

Given `h [B, S, 4, 5120]`, `fn [24, 20480] (F32)`, `scale [3] (F32)`, `base [24] (F32)`:
```python
flat = h.reshape(*h.shape[:-2], -1).astype(mx.float32)                # [B, S, 20480]
mixes = (flat @ fn.T) * mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + norm_eps)
pre  = mx.sigmoid(mixes[..., :4] * scale[0] + base[:4]) + hc_eps      # [B, S, 4], fp32
post = 2.0 * mx.sigmoid(mixes[..., 4:8] * scale[1] + base[4:8])       # [B, S, 4], fp32
comb = (mixes[..., 8:] * scale[2] + base[8:]).reshape(*h.shape[:-2], 4, 4)
comb = mx.softmax(comb, axis=-1) + hc_eps                             # [B, S, 4, 4], fp32
comb = sinkhorn(comb, hc_eps, iters=20)
```

**Exact Sinkhorn-Knopp Loop Order (`iters = 20`, `hc_eps = 1e-6`):**
Because `mx.softmax(comb, axis=-1)` already row-normalizes iteration `0`, **iteration `0` starts with column normalization (`axis=-2`)**, followed by `iters - 1 = 19` alternating `(row, col)` normalizations:
```python
def sinkhorn(comb, eps=1e-6, iters=20):
    comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    return comb
```

### 4.3 Stream Collapse (`hc_pre`) & Doubly-Stochastic Update (`hc_post`)
```python
def hc_pre(h, pre):
    # Collapse 4 streams -> 1 stream [B, S, 5120], rounded to h.dtype BEFORE RMSNorm!
    return mx.sum(h.astype(mx.float32) * pre[..., None], axis=-2).astype(h.dtype)

def hc_post(sublayer_out, h, post, comb):
    # Mix 4 residual streams with comb[i, j] (note index order: sum over i!) + post * out
    mixed = mx.einsum("bsij,bsid->bsjd", comb, h.astype(mx.float32))
    return (post[..., None] * sublayer_out.astype(mx.float32)[..., None, :] + mixed).astype(sublayer_out.dtype)
```

### 4.4 Exact Cross-Sublayer Pipelining in `Block.__call__` and `LanguageModel`

> **CRITICAL SUBTLETY:** `hc_attn` computes `ap` (the **FFN**'s `pre` weight!) from `h` *before* attention updates `h`, while `hc_ffn` computes `fp` (the **next layer's Attention** `pre` weight!) from `h` *before* FFN updates `h`!

Exact per-layer execution order for `L = 0..39`:
1. **Engram (if `L in (1, 14)`):** `h = layer.engram(h, hashes[:, :, engram_idx], image_mask)` (modifies `h` in-place across all 4 streams; does NOT touch `pre`).
2. **DSpark Target Capture (if `capture` and `L in (37, 38, 39)`):** `captured[L] = mx.mean(h, axis=2)` — captured **BEFORE** `layer(...)` executes!
3. **Attention Sublayer:**
   - `ap, ao, ac = hc_mixes(h, hc_attn_fn, hc_attn_scale, hc_attn_base)`
   - `x = attn_norm(hc_pre(h, pre))` (note: uses incoming `pre`, NOT `ap`!)
   - `attn_out = attn(x, cache[L], shared, start)`
   - `h = hc_post(attn_out, h, ao, ac)`
4. **MoE FFN Sublayer:**
   - `fp, fo, fc = hc_mixes(h, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)`
   - `x_ffn = ffn_norm(hc_pre(h, ap))` (uses `ap` from step 3!)
   - `ffn_out = ffn(x_ffn, image_mask)`
   - `h = hc_post(ffn_out, h, fo, fc)`
5. Return `(h, fp)` -> `fp` becomes `pre` for layer `L + 1`.
6. **After Layer 39 (Output Head):**
   - `x_final = model.norm(hc_pre(h, pre))` (`[B, S, 5120]`, `bf16`)
   - `logits = x_final.astype(mx.float32) @ model.head.weight.astype(mx.float32).T` (`[B, S, 129280]`, `float32`).

---

## 5. CED / CSA2 Sparse Attention, Compressor, Indexer & KV Cache

### 5.1 Layer Sharing Topology (`compress_ratios`, `kv_source_layers`, `index_source_layers`)

| Layer Range | `compress_ratio` | Local SWA (`W=128`) | Compressed KV Source (`shared["kv"]`) | Index Keys Source (`shared["index_k"]`) | Indexer Selection (`shared["idx"]`) | Candidate Pre-Filter (`shared["candidates"]`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0..1` | `0` | Yes (`theta=10k`) | None | None | None | None |
| `2..7` | `2` | Yes (`theta=160k` YaRN) | Layer `2` (`Compressor(r=2)`) | Layer `2` | Layer `2` (full scan, top-512) | None |
| `8..13` | `2` | Yes (`theta=160k` YaRN) | Layer `8` (`Compressor(r=2)`) | Layer `8` | Layer `8` (full scan, top-512) | None |
| `14..19` | `2` | Yes (`theta=160k` YaRN) | Layer `14` (`Compressor(r=2)`) | Layer `14` | Layer `14` (full scan, top-512) | None |
| `20..23` | `1` | Yes (`theta=160k` YaRN) | Layer `20` (`Compressor(r=1)`) | Layer `20` | Layer `20` (full scan, top-512) | **Layer `20` produces top-2048 blocks of 8** |
| `24..27` | `1` | Yes (`theta=160k` YaRN) | Layer `20` (reused) | Layer `20` (reused) | Layer `24` (candidate-only, top-512) | Reuses Layer `20` candidates |
| `28..31` | `1` | Yes (`theta=160k` YaRN) | Layer `20` (reused) | Layer `20` (reused) | Layer `28` (candidate-only, top-512) | Reuses Layer `20` candidates |
| `32..35` | `1` | Yes (`theta=160k` YaRN) | Layer `20` (reused) | Layer `20` (reused) | Layer `32` (candidate-only, top-512) | Reuses Layer `20` candidates |
| `36..39` | `1` | Yes (`theta=160k` YaRN) | Layer `20` (reused) | Layer `20` (reused) | Layer `36` (candidate-only, top-512) | Reuses Layer `20` candidates |

*Note:* Every layer `0..39` has its own local SWA KV cache (`cache[L][1]`, up to `128` packed FP8 rows). Only the 4 `kv_source_layers` (`2, 8, 14, 20`) allocate persistent compressed KV (`cache[L][2]`) and compressed Index keys (`cache[L][3]`), and only layers `2, 8, 14` (`ratio = 2`) use the 1-token partial compressor remainder buffers (`cache[L][4..5]`).

### 5.2 Per-Layer Cache Slots (`DeepseekV41Cache`, 7 Slots)

| Slot | Meaning | Dtype / Format | Shape (for 1 request, seq length `T`) | Populated On |
| :---: | --- | --- | --- | --- |
| `0` | Token offset `start` | `int32` | `(1,)` | All 40 layers |
| `1` | Local SWA KV window | `uint8` packed FP8 (`G=32, UE8M0`) | `(1, min(T, 128), 528)` | All 40 layers |
| `2` | Compressed global KV | `uint8` packed FP4 (`G=16, E4M3 scale`) | `(1, T // ratio, 288)` | `kv_source_layers = [2, 8, 14, 20]` |
| `3` | Compressed Indexer keys | `uint8` packed FP4 (`G=32, UE8M0`) | `(1, T // ratio, 68)` | `kv_source_layers = [2, 8, 14, 20]` |
| `4` | Compressor partial `kv` remainder | `float32` | `(1, T % 2, 512)` | `layers [2, 8, 14]` (`ratio = 2`) |
| `5` | Compressor partial `gate` remainder | `float32` | `(1, T % 2, 512)` | `layers [2, 8, 14]` (`ratio = 2`) |
| `6` | Engram compressed-token history | `int64` | `(1, 3)` (last `max_ngram - 1 = 3` compressed IDs, `-1` padded) | Layer `0` only |

### 5.3 Exact Attention Forward Pass (`Attention.__call__`)

Given `x [1, L, 5120]` (`bf16`), current offset `start`, layer index `layer`, `ratio = compress_ratios[layer]`, `is_comp = bool(ratio)`, `positions = range(start, start + L)`:

1. **Query & Local KV Projections (MXFP8 with FP8 `act_quant` on `x`):**
   - `x_q8 = quantize_activation(x)`
   - `qr = q_norm(wq_a(x_q8))` (`[1, L, 1280]`)
   - `q = rope(wq_b(quantize_activation(qr)).reshape(1, L, 64, 512), positions, c, compressed=is_comp)`
   - `kv_new = pack_activation(rope(kv_norm(wkv(x_q8)), positions, c, compressed=is_comp), bits=8, group_size=32, e4m3_scale=False)` (`[1, L, 528]`, `uint8`)

2. **Local Sliding Window Update (`W = 128`):**
   - `old = cache[1]`, `old_len = min(start, 128, 0 if old is None else old.shape[1])`
   - `kv_win = concat([old[:, :old_len], kv_new], axis=1)` if `old_len > 0` else `kv_new`
   - `cache[1] = kv_win[:, -128:]`
   - For query `t in 0..L-1` (absolute pos `p = start + t`), its local window key indices into `kv_win` are all valid positions `k in [max(0, p - 127), p]`, shifted by `-(start - old_len)` (invalid slots set to `-1`).

3. **Compressor (`layer in [2, 8, 14, 20]`):**
   - If `ratio == 1` (layer `20`): `latent = compressor.norm(compressor.wkv(x))` (`[1, L, 512]`, `bf16`).
   - If `ratio == 2` (layers `2, 8, 14`):
     - `kv_c = compressor.wkv(x.astype(mx.float32))`, `gate_c = compressor.wgate(x.astype(mx.float32))` (note: BF16 weights promoted with FP32 `x`!).
     - If `rem = start % 2` is nonzero: prepend `cache[4][:, :rem]` and `cache[5][:, :rem]`.
     - `cutoff = (kv_c.shape[1] // 2) * 2`; save remainders `cache[4] = kv_c[:, cutoff:]`, `cache[5] = gate_c[:, cutoff:]`.
     - If `cutoff == 0`: `latent = None`. Else reshape `[:cutoff]` to `(1, cutoff // 2, 2, 512)`, compute `pooled = sum(kv_pair * softmax(gate_pair, axis=2), axis=2)`, then `latent = compressor.norm(pooled.astype(x.dtype))`.

4. **Indexer (`layer in [2, 8, 14, 20, 24, 28, 32, 36]`):**
   - **Update Index Keys** (if `layer in [2, 8, 14, 20]` and `latent is not None`):
     - `comp_pos = range((start // ratio) * ratio, ((start + L) // ratio) * ratio, ratio)`
     - `k_idx_new = pack_activation(rope(k_norm(wk(latent)), comp_pos, c, compressed=True), bits=4, group_size=32, e4m3_scale=False)`
     - Append to `cache[3][:, :start // ratio]` -> store in `cache[3]` and `shared["index_k"]`.
   - **Index Queries & Head Weights:**
     - `q_idx = quantize_activation(rope(indexer.wq_b(quantize_activation(qr)).reshape(1, L, 32, 128), positions, c, compressed=True), bits=4, group_size=32, e4m3_scale=False)`
     - `w_idx = (indexer.weights_proj(x) * (128**-0.5 * 32**-0.5)).astype(x.dtype).astype(mx.float32)` (`[1, L, 32]`)
   - **Exact Indexer Scoring Equation:**
     For query `t` at absolute position `p = start + t` and compressed key index `j`:
     - **Causal visibility:** `0 <= j < (p + 1) // ratio` (all other `j` receive score `-inf`).
     - Unpack `k_idx[j]` from packed FP4 UE8M0 (`[128]`, `bf16`), then:
       $$\text{score}(t, j) = \text{bf16}\!\left(\sum_{h=0}^{31} \text{bf16}\!\left(\max\big(\text{bf16}(\langle q_{\text{idx}}[t, h], k_{\text{idx}}[j]\rangle),\, 0\big) \cdot w_{\text{idx}}[t, h]\right)\right)$$
   - **Top-K & Candidate Block Selection (`index_topk = 512`):**
     - If `layer <= 20` (`2, 8, 14, 20`): score all causally visible keys `j in [0, (p+1)//ratio)`, pick top `min(512, num_keys)` indices sorted in **chronological (ascending) order** (`-1` where score is `-inf`).
     - Additionally at `layer == 20` (`candidate_source_layer`):
       - Pad `scores` to a multiple of `block_size = 8` with `-inf`, reshape to `(..., num_blocks, 8)`, take `max` along last axis -> `block_scores`.
       - **Force last causally visible block:** let `visible = (p + 1) // 1`; where `visible > 0`, set `block_scores[..., (visible - 1) // 8] = +inf`.
       - Select top `min(2048, num_blocks)` block IDs sorted ascending (`-1` where `-inf`) -> `shared["candidates"]`.
     - If `layer > 20` (`24, 28, 32, 36`):
       - Expand `shared["candidates"]` (`[1, L, <=2048]`) into key indices `block * 8 + arange(8)` (`-1` stays `-1`), score ONLY those candidate keys, take top-512 sorted chronologically (`-1` where `-inf`) -> `shared["idx"]`.

5. **Compressed Global KV Update (`layer in [2, 8, 14, 20]` and `latent is not None`):**
   - `comp_kv_new = pack_activation(rope(latent, comp_pos, c, compressed=True), bits=4, group_size=16, e4m3_scale=True)`
   - Append to `cache[2][:, :start // ratio]` -> store in `cache[2]` and `shared["kv"]`.

6. **Joint Sparse Attention with Learnable `attn_sink`:**
   - Unpack selected local window rows from `kv_win` (`wi`, up to `128` rows, FP8 UE8M0) and, if `ratio > 0`, selected compressed rows from `shared["kv"]` (`ci = shared["idx"]`, up to `512` rows, FP4 E4M3-scale). Concatenate them into `selected_kv [1, L, K_tot, 512]` (note: `K_tot <= 640`, and **key == value**!).
   - Compute FP32 scores:
     $$S_{t, h, k} = \frac{1}{\sqrt{512}} \langle q_{t, h}, \text{selected\_kv}_{t, k} \rangle_{\text{f32}}$$
     Mask invalid (`index < 0`) slots to `-inf`.
   - Concatenate `attn_sink [64] (F32)` as one virtual extra key logit per head (`[1, L, 64, K_tot + 1]`), compute `softmax` in FP32, **drop the sink weight** (`weights = probs[..., :-1]`), and compute:
     $$o_{t, h} = \text{cast}_{\text{bf16}}\!\left(\sum_{k=0}^{K_{\text{tot}}-1} \text{weights}_{t, h, k} \cdot \text{selected\_kv}_{t, k}\right)$$

7. **Inverse RoPE + FP8 `act_quant` + Grouped LoRA Output Projection (`wo_a`, `wo_b`):**
   - `o = rope(o, positions, c, compressed=is_comp, inverse=True)`
   - `o = quantize_activation(o)` *(critical 1017 reference detail: FP8 E4M3FN UE8M0 round-trip BEFORE `wo_a`!)*
   - Reshape `o` to `[1, L, 8, 4096]` (`o_groups = 8`, `8 * 512 = 4096` per group).
   - Reshape `wo_a.weight` `(8192, 4096)` to `(8, 1024, 4096)`.
   - `mid = mx.einsum("bsgd,grd->bsgr", o, wo_a_w).reshape(1, L, 8192)` (`bf16`)
   - `out = wo_b(quantize_activation(mid))` (`[1, L, 5120]`, `mxfp8`).

> **Note on CED Prefill Skip (`ced_prefill`):** Because layers `20..39` share compressed KV exclusively from layer `20` and only keep a `128`-token local window, multi-chunk prefill can optionally skip running layers `21..39` on non-final chunks (caching layer `20`'s trailing 128-token state). For v1 standalone parity and simplicity, running full standard prefill through all 40 layers produces **identical** caches and logits with zero replay complexity.

---

## 6. Engram Conditional N-Gram Memory & `RemoteEngramTable` Wiring

Engram runs immediately **before** the Attention/MoE block on `engram_layer_ids = [1, 14]`.

### 6.1 Compressed Vocabulary Map (`build_compressed_token_map`)

Must be computed once from the checkpoint's HuggingFace Rust tokenizer (`tokenizer.backend_tokenizer`) so `len(key_to_new) == engram_compressed_vocab_size == 99092`:

```python
from tokenizers import Regex, normalizers

sentinel = "\ue000"
normalizer = normalizers.Sequence([
    normalizers.NFKC(),
    normalizers.NFD(),
    normalizers.StripAccents(),
    normalizers.Lowercase(),
    normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
    normalizers.Replace(Regex(r"^ $"), sentinel),
    normalizers.Strip(),
    normalizers.Replace(sentinel, " "),
])
backend = tokenizer.backend_tokenizer
key_to_new, lookup = {}, [0] * len(tokenizer)
for tid in range(len(tokenizer)):
    text = backend.decode([tid], skip_special_tokens=False)
    key = backend.id_to_token(tid) if "\ufffd" in text else (normalizer.normalize_str(text) or text)
    if key not in key_to_new:
        key_to_new[key] = len(key_to_new)
    lookup[tid] = key_to_new[key]
assert len(key_to_new) == 99092
```

### 6.2 N-Gram Hashing (`mlx_tb_moe.engram.NgramHash`)

Already implemented and verified in [`python/mlx_tb_moe/engram.py`](../python/mlx_tb_moe/engram.py)!
- Primes: strictly increasing distinct primes starting at `>= 16,000,000` across `2 layers * 3 orders * 8 heads = 48` primes. Sum of first 24 primes = `384,006,168` (layer 1); sum of next 24 primes = `384,016,682` (layer 14).
- Multipliers: for each `layer_id in (1, 14)`, `rng = np.random.default_rng(10007 * layer_id)`, `bound = (np.iinfo(np.int64).max // 99092) // 2`, `4` odd int64 multipliers `rng.integers(0, bound, 4, dtype=np.int64) * 2 + 1`.
- Rolling XOR over lookback shifts `0..3` (with `history` = previous 3 compressed token IDs from `cache[0][6]`, `-1` initially; any `-1` / image token blocks further lookback and fills with `pad_id = token_map[2]`), modulo `primes` + cumulative `offsets`.
- Produces `hashes` of shape `[B, S, 2, 24]` (`int64`) and updated `next_history` of shape `[B, 3]` (`int64`, saved back to `cache[0][6]`).

### 6.3 Remote TB4 Lookup & Gated Residual Injection

Wire directly to `mlx_tb_moe.RemoteEngramTable(client, table_id=0|1, mode="affine", bits=4, group_size=32, use_mlx=True)` (with optional `prefetch_rows` submitted asynchronously at layer `0` for layer `1`, and at layer `2` for layer `14` to hide the `~0.1 ms` TB4 RTT!):

```python
# rows_flat: [B, S, 24, 256] -> [B, S, 6144] (bfloat16, dequantized from affine-4 over TB4)
rows = remote_engram_table.lookup(hashes[:, :, table_idx]).reshape(B, S, 6144)
# wkv is MXFP8 (6144 -> 25600 = 5120 * 5) with FP8 act_quant on rows
kv = self.wkv(quantize_activation(rows))
key, value = mx.split(kv, [4 * 5120], axis=-1)
key = key.astype(mx.float32).reshape(B, S, 4, 5120)
x = h.astype(mx.float32)

inv = mx.rsqrt(mx.mean(x * x, axis=-1) + 1e-20) * mx.rsqrt(mx.mean(key * key, axis=-1) + 1e-20)
w = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)  # [4, 5120]
dot = mx.sum(x * w * key, axis=-1) * inv * (5120 ** -0.5)                # [B, S, 4]
gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001, mx.float32)), gate) # copysign(+sqrt, 0)
if image_mask is not None:
    gate = mx.where(image_mask[..., None], 0.0, gate)
h = (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(h.dtype)
```

---

## 7. Mixture-of-Experts (MoE) & Rust SLRU `PagedExpertBank` Wiring

### 7.1 Router (`Gate`)

Given `x [B, S, 5120]` (`bf16`):
```python
raw = (x.astype(mx.float32) @ self.weight.astype(mx.float32).T)  # gate_temp = 1.0
scores = mx.sqrt(mx.logaddexp(raw, 0.0))                        # "sqrtsoftplus"
bias = self.bias                                                # F32 (384,) [or (128,) in MTP]
if image_mask is not None and hasattr(self, "bias_vl"):
    bias = mx.where(image_mask[..., None], self.bias_vl, bias)
idx = mx.argsort(-(scores + bias), axis=-1)[..., :top_k]        # top_k = 6 (backbone) or 3 (MTP)
weights = mx.take_along_axis(scores, idx, axis=-1)              # UNBIASED scores!
if norm_topk_prob and top_k > 1:
    weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
weights = weights * 1.5                                         # routed_scaling_factor = 1.5
```

### 7.2 Shared Expert (`mxfp8`) & Routed Experts (`mxfp4`) Math

Both shared and routed experts share the exact same clamped SwiGLU + FP8 activation quantization arithmetic:
1. Quantize `x` once per layer: `x_q8 = quantize_activation(x)` (`FP8 E4M3FN UE8M0`).
2. **Shared Expert (`mxfp8`):**
   - `gate = shared_w1(x_q8)`, `up = shared_w3(x_q8)`
   - In FP32: `gate = mx.minimum(gate.astype(mx.float32), 10.0)`, `up = mx.clip(up.astype(mx.float32), -10.0, 10.0)`
   - `hidden = quantize_activation((nn.silu(gate) * up).astype(x.dtype))`
   - `shared_out = shared_w2(hidden)` (`[B, S, 5120]`, `bf16`)
3. **Routed Experts (`384` `mxfp4` experts, `top_k = 6`):**
   - For each `(token, k)` routed to expert `e = idx[..., k]` with weight `w = weights[..., k]`:
     - `gate = w1[e](x_q8)`, `up = w3[e](x_q8)`
     - In FP32: `gate = mx.minimum(gate.astype(mx.float32), 10.0)`, `up = mx.clip(up.astype(mx.float32), -10.0, 10.0)`
     - **Important ordering:** `w` is multiplied **BEFORE** casting to `bf16` and applying FP8 `act_quant` prior to `w2`:
       `hidden = quantize_activation(((nn.silu(gate) * up) * w[..., None]).astype(x.dtype))`
     - `routed_k = w2[e](hidden)`
4. **Combine in FP32:**
   ```python
   out = (routed.astype(mx.float32).sum(axis=-2) + shared_out.astype(mx.float32)).astype(x.dtype)
   ```

### 7.3 Direct Integration with `mlx_tb_moe` Rust SLRU `PagedExpertBank`

Zero `oMLX` adapters or patches are required! Wire backbone `layers[L].ffn.experts` directly to `RustPagedExpertBank` (via `RustTbWeightClient` / `libtbmoe_client.dylib` with `eviction="slru"` and `spill_dir` optional) and `PagedSwitchGLU` (`python/mlx_tb_moe/switch_glu.py`):

- **Projection indices in `PagedExpertBank`:** `proj=0` -> `w1` (gate), `proj=1` -> `w3` (up), `proj=2` -> `w2` (down); `comp_kind=0` -> `weight (U32)`, `comp_kind=1` -> `scales (U8 E8M0)`.
- **Exact parity hook for `PagedSwitchGLU`:**
  In `PagedSwitchGLU.__call__`, pass `x_q8` (already `quantize_activation(x)`-rounded!) and supply a custom `activation` callback or a tiny subclass `DeepSeekV41PagedExperts(PagedSwitchGLU)` that:
  1. Accepts `(x_q8, idx, weights)`
  2. Pins `idx` via `with self._bank.pinned(self._layer, ids_np) as slot_ids:`
  3. Runs `mx.gather_qmm` on `slot_ids` for `proj=0 (w1)` and `proj=1 (w3)` (`mode="mxfp4", bits=4, group_size=32, transpose=True`)
  4. Computes `hidden = quantize_activation(((nn.silu(mx.minimum(gate.f32, 10.0)) * mx.clip(up.f32, -10.0, 10.0)) * weights[..., None, None]).astype(x.dtype))`
  5. Runs `mx.gather_qmm` on `slot_ids` for `proj=2 (w2)` and registers `output` in `self._slot_readers[slot]` so Rust SLRU never overwrites an in-flight Metal buffer!
  6. Note for prefill (`S >= 32`): sort flattened `idx` before `gather_qmm` (`sorted_indices=True`) and unpermute-reduce, chunking if unique experts exceed `bank.slots_per_layer` (`K`)! (If a prefill chunk activates `> K` unique experts in one layer, `Pinned` must chunk the tokens along `S` so each sub-batch fits within `K` slots.)

---

## 8. DSpark 3-Layer Multi-Token Prediction (`mtp.0..2`)

DSpark predicts a `block_size = 5` draft token block in parallel from the backbone's final 3 layers' hidden states, then applies a fast left-to-right `MarkovHead` bias + `ConfidenceHead`.

### 8.1 Target-Layer Capture & Context Ring (`DSparkContextCache`)

1. During the target backbone forward pass (`return_dspark_hidden=True`), capture `captured[i] = mx.mean(h, axis=2)` (`[1, S, 5120]`, `bf16`) **immediately before** backbone layers `37, 38, 39` execute.
2. Concatenate along the last axis: `main_hidden = mx.concatenate([captured[37], captured[38], captured[39]], axis=-1)` (`[1, S, 15360]`).
3. Project once through `mtp.0`:
   `main_x = mtp[0].main_norm(mtp[0].main_proj(quantize_activation(main_hidden)))` (`[1, S, 5120]`, `bf16`).
4. For each stage `s in (0, 1, 2)`, append `main_x` to stage `s`'s `DSparkContextCache(max_size=128)`:
   - `kv = quantize_activation(rope(stage.attn.kv_norm(stage.attn.wkv(quantize_activation(main_x))), range(start, start + S), c, compressed=False))` (`[1, S, 512]`, `bf16`, FP8-rounded!).
   - Store in a **physical ring buffer** of length `max_size = 128` where absolute position `p` occupies slot `p % 128`. Only **committed** target tokens are ever appended; draft KV never enters the ring, so rejection never requires rolling back `DSparkContextCache`!

### 8.2 Parallel Draft Forward (`proposal_hidden` + `DSparkAttention`)

Given the latest committed token `last_tok [1, 1]` and `width = dspark_block_size = 5`:
1. Build draft token IDs: `ids = [last_tok, 128799, 128799, 128799, 128799]` (`[1, 5]`).
2. Initialize mHC: `h = repeat(model.embed(ids)[..., None, :], 4, -2)`, `pre = [1, 0, 0, 0]`.
3. Run stages `s = 0, 1, 2` (`DSparkBlock`, identical mHC + MoE structure to backbone `Block`, except `n_routed_experts = 128`, `top_k = 3`, no Engram, and `DSparkAttention`):
   - **Positions:** `positions = range(ring.offset, ring.offset + 5)`.
   - **Queries:** `q = rope(wq_b(q_norm(wq_a(x_q8))).reshape(1, 5, 64, 512), positions, c, compressed=False)` (uses `theta = 10000`, NO YaRN).
   - **Draft KV:** `draft_kv = quantize_activation(rope(kv_norm(wkv(x_q8)), positions, c, compressed=False))` (`[1, 5, 512]`).
   - **Bidirectional Attention over `[ring.keys, draft_kv]`:**
     - `kv = concat([ring.keys[:, 0], draft_kv], axis=1)` (`[1, N_ring + 5, 512]`, **NO causal mask** between the 5 draft positions — all 5 draft tokens attend bidirectionally to the entire ring + all 5 draft positions!).
     - Run FP32 SDPA with `scale = 512**-0.5` and `sinks = stage.attn.attn_sink.astype(mx.float32)` (`K == V == kv`).
   - **Inverse RoPE + FP8 `act_quant` + `wo_a`/`wo_b`:**
     - `o = rope(o, positions, c, compressed=False, inverse=True)`
     - `grouped = quantize_activation(o.reshape(1, 5, 8, 4096))`
     - `out = wo_b(quantize_activation(einsum("bsgd,grd->bsgr", grouped, wo_a.weight.reshape(8, 1024, 4096)).flatten(-2)))`
4. Finalize draft hidden & base logits:
   - `h_draft = hc_pre(h, pre)` (`[1, 5, 5120]`)
   - `base_logits = project_logits(mtp[2].norm(h_draft), model.head.weight)` (`[1, 5, 129280]`, `float32`).

### 8.3 Sequential `MarkovHead` Bias & `ConfidenceHead`

```python
proposed = [last_tok[:, 0]]
step_logits, markov_embs = [], []
for i in range(5):
    emb = mtp[2].markov_head.embed(proposed[-1])                         # [1, 256], bf16
    bias = emb.astype(mx.float32) @ mtp[2].markov_head.head.weight.astype(mx.float32).T
    logits_i = base_logits[:, i] + bias                                  # [1, 129280], fp32
    tok = mx.argmax(logits_i, axis=-1) if temp == 0 else mx.random.categorical(logits_i / temp)
    proposed.append(tok.astype(last_tok.dtype))
    step_logits.append(logits_i)
    markov_embs.append(emb)

# Confidence score per drafted token [1, 5]:
joined = mx.concatenate([h_draft, mx.stack(markov_embs, axis=1)], axis=-1).astype(mx.float32)
confidence = (joined @ mtp[2].confidence_head.proj.weight.astype(mx.float32).T).squeeze(-1)
```

### 8.4 Verification & Cache Rollback Contract

1. Feed `proposed[:, :K_verify]` (up to 6 tokens: `[last_tok, d_1..d_5]`) into the target backbone model in one forward pass with `return_dspark_hidden=True`.
2. Accept the longest matching prefix of `a` draft tokens (`0 <= a <= 5`) plus 1 bonus/corrected token from the target logits (`a + 1` committed tokens total).
3. Roll back every layer's `DeepseekV41Cache` by `rejected = (K_verify - 1) - a` tokens:
   - Slot `0`: subtract `rejected`.
   - Slot `1` (local SWA window): restore from pre-verify snapshot sliced to `start_after_accept` (keep `window` snapshot before verify!).
   - Slots `2, 3` (compressed KV & index keys on `kv_source_layers`): trim to `start_after_accept // ratio`.
   - Slots `4, 5` (compressor remainders on `ratio == 2` layers): restore from pre-verify snapshot sliced to `start_after_accept % 2`.
   - Slot `6` (Engram history): restore to the last 3 compressed token IDs ending at `start_after_accept - 1`.
4. Append only the `a + 1` **accepted** slices of `main_hidden` to `DSparkContextCache`.

---

## 9. Standalone Module Layout, Loading Plan & Numerical Parity Verification

### 9.1 Recommended Pure-MLX Package Layout

Create under `python/mlx_tb_moe/models/deepseek_v41/`:

| File | Responsibility |
| --- | --- |
| `__init__.py` | Exports `DeepSeekV41Config`, `DeepSeekV41Model`, `DeepSeekV41Cache`, `load_deepseek_v41` |
| `config.py` | Dataclass parsing `config.json` (`text_config` + `omlx_deepseek_v41` quantization map) |
| `quant.py` | Pure-MLX `RMSNorm`, `quantize_activation`, `pack_activation`, `unpack_activation`, `MXLinear` (`mxfp8`/`mxfp4` `mx.quantized_matmul` with `act_quant`) |
| `rope.py` | `rope()` (local `10k` + compressed YaRN `160k` + `inverse=True`, LRU-cached FP32 tables) |
| `mhc.py` | `hc_mixes`, `sinkhorn`, `hc_pre`, `hc_post` |
| `attention.py` | `Compressor`, `Indexer`, `CSA2Attention`, `DeepSeekV41Cache` (7-slot + MTP rollback snapshot) |
| `engram.py` | `build_compressed_token_map`, `EngramLayer` wired directly to `mlx_tb_moe.engram.{NgramHash, RemoteEngramTable}` |
| `moe.py` | `Gate` (`sqrtsoftplus`/`noaux_tc`), `SharedExpert` (`mxfp8`), `PagedRoutedExperts` wired directly to `mlx_tb_moe.{RustPagedExpertBank, PagedExpertBank}` (with fallback local `MXSwitchLinear` for MTP or local testing) |
| `dspark.py` | `DSparkContextCache`, `DSparkAttention`, `DSparkBlock`, `MarkovHead`, `ConfidenceHead`, `draft_block`, `verify_and_rollback` |
| `model.py` | `Block`, `DeepSeekV41Model`, safetensors loader (skips `vision.*`, `aligner.*`, `layers.*.engram.embed.*`, and `layers.*.ffn.experts.*` when offloaded to TB4!) |
| `generate.py` | Clean text generation + optional DSpark speculative decode loop + minimal OpenAI-compatible CLI/server hook |

### 9.2 Verification & Parity Gate (Required Before Calling Complete)

1. **Zero-`oMLX` Import Audit:** `python -c "import sys, mlx_tb_moe.models.deepseek_v41; assert 'omlx' not in sys.modules"` MUST pass.
2. **Unit Tests (Synthetic Small Config, CPU/Metal, `< 5s`):**
   - `RMSNorm` (`1e-20`), `act_quant` (FP8 UE8M0 / FP4 E4M3 / FP4 UE8M0 round-trip + pack/unpack exactness), `RoPE` (forward + inverse identity within `< 1e-4`), `Sinkhorn` (doubly stochastic rows/cols sum to `1.0` within `< 1e-5`), `Compressor` (`r=2` streaming 1-token-at-a-time == batch prefill!), `Indexer` (layer 20 candidate blocks + layer 24 candidate selection + causal visibility `(p+1)//r`), `Engram` (`build_compressed_token_map` == `99092` on real tokenizer + `NgramHash` parity), `MoE` (`PagedRoutedExperts` vs dequantized dense reference max-abs-diff `< 1e-2`), `DSpark` (`DSparkContextCache` ring wraparound at `offset > 128` + rollback exactness).
3. **Full 40-Layer Real-Checkpoint Logits Parity vs M1 Max `oMLX` Reference:**
   - Run a fixed 32-token prompt + 8 greedy decode steps on `DeepSeek-V4.1-Flash-1017-oQ4e-mtp` (wired to live M4 `tb-weight-srv` over TB4).
   - Compare top-1 greedy tokens (`8/8` exact match target) and final-layer logits (`max_abs_diff < 5e-2` in BF16 / cosine similarity `> 0.9999`) against the live M1 Max `oMLX` baseline on the identical prompt.
4. **End-to-End Throughput Benchmark (M1 Max 64 GB + M4 TB4):**
   - Report cold-miss vs warm-SLRU decode `tok/s`, prefill `tok/s`, resident VRAM, and TB4 bytes transferred (with and without DSpark MTP).

---

## 10. Attribution & Licensing

This specification and the standalone pure-MLX implementation built from it are an **original, clean-room MLX implementation** inside `mlx-tb-moe` that explicitly credits and respects the licenses of both upstream open-source projects from which architectural details and numerical conventions were studied:

| Component / Detail | Upstream Origin | License | Specific Attribution |
| --- | --- | :---: | --- |
| **DeepSeek-V4.1-Flash Architecture & Checkpoint** (`mHC` Sinkhorn-Knopp 4-stream residuals, CSA2/CED compressed sparse attention + learned `attn_sink` + grouped LoRA `wo_a`/`wo_b`, `Compressor`, `Indexer` + layer-20 candidate blocks, `Engram` Unicode-normalized N-gram conditional memory, `sqrtsoftplus`/`noaux_tc` MoE + clamped SwiGLU, `DSpark` 3-stage parallel MTP + `MarkovHead` + `ConfidenceHead`, dynamic FP8/FP4 `act_quant` formulas, YaRN RoPE) | **DeepSeek-AI** (`DeepSeek-V4.1-Flash` official model & `inference/{model.py,kernel.py}`) | **MIT** | Architecture, tensor schema, mathematical equations, and released `1017` checkpoint weights. |
| **MLX Checkpoint Quantization Layout & Reference Conventions** (`omlx_deepseek_v41` metadata format for mixed `mxfp8`/`mxfp4`/`affine` weights, packed FP8/FP4 KV cache byte layouts, 7-slot cache layout with compressor remainder buffers, DSpark physical ring-buffer context semantics, Apple Silicon MLX FP32 accumulation & rounding boundaries) | **jundot/omlx** (`omlx 0.8.5`, `https://github.com/jundot/omlx`, `patches/deepseek_v41/` & `patches/mlx_lm_mtp/deepseek_v4_dspark.py`, plus `mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp`) | **Apache-2.0** (package) / **MIT** (`patches/deepseek_v41/*`) | Inspected read-only for quantization manifest format, packed KV layout compatibility, and numerical parity verification; zero `oMLX` code is imported at runtime. |
| **Apple Silicon MLX Primitives** (`mx.quantized_matmul`, `mx.gather_qmm`, `mx.fast.scaled_dot_product_attention`, `mx.to_fp8`/`mx.from_fp8`) | **Apple MLX** (`https://github.com/ml-explore/mlx`) | **MIT** | Core tensor & quantized GEMM runtime. |
| **Thunderbolt 4 Paged Expert & Remote Engram Engine** (`TBMOE v1` wire protocol, Rust `SLRU` `PagedExpertBank`, `libtbmoe_client.dylib`, `RemoteEngramTable`) | **This repository (`mlx-tb-moe`)** | Project License | Original native distributed MoE/Engram offloading layer. |

*Any source files authored in `python/mlx_tb_moe/models/deepseek_v41/` should carry SPDX license headers and brief module docstrings crediting DeepSeek-AI (MIT) and jundot/omlx (Apache-2.0 / MIT) where quantization or cache conventions originate from those projects.*
