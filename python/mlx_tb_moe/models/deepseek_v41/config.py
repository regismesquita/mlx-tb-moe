# SPDX-License-Identifier: Apache-2.0
"""Read standalone DeepSeek-V4.1-Flash checkpoint configuration.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from dataclasses import dataclass, field, fields
import json
from pathlib import Path


@dataclass
class DeepSeekV41Config:
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    norm_eps: float = 1e-20
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000
    compress_rope_theta: float = 160000
    rope_scaling: dict = field(default_factory=lambda: {
        "rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
        "original_max_position_embeddings": 65536,
    })
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    top_k: int = 6
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    window_size: int = 128
    compress_ratios: list[int] = field(default_factory=lambda: [0]*2 + [2]*18 + [1]*20 + [0]*3)
    kv_source_layer_ids: list[int] = field(default_factory=lambda: [2, 8, 14, 20])
    index_source_layer_ids: list[int] = field(default_factory=lambda: [2, 8, 14, 20, 24, 28, 32, 36])
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: list[int] = field(default_factory=lambda: [1, 14])
    engram_num_embeddings: list[int] = field(default_factory=lambda: [384006168, 384016682])
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: list[int] = field(default_factory=lambda: [37, 38, 39])
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3
    bos_token_id: int = 0
    eos_token_id: int | list[int] = 1
    pad_token_id: int = 2
    image_token_id: int = 129264
    quantized_modules: dict = field(default_factory=dict)

    @property
    def rope_head_dim(self):
        return self.qk_rope_head_dim

    @property
    def route_scale(self):
        return self.routed_scaling_factor

    def module_quant(self, key):
        key = key.removesuffix(".weight").removesuffix(".scales").removesuffix(".biases")
        short = key.removeprefix("language_model.")
        spec = self.quantized_modules.get(f"language_model.{short}", self.quantized_modules.get(short))
        return {"group_size": 32, **spec} if spec is not None else None

    def compress_ratio(self, layer_idx):
        return self.compress_ratios[layer_idx]

    def is_kv_source(self, layer_idx):
        return layer_idx in self.kv_source_layer_ids

    def is_index_source(self, layer_idx):
        return layer_idx in self.index_source_layer_ids

    def is_engram_layer(self, layer_idx):
        return layer_idx in self.engram_layer_ids

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        return cls.from_dict(json.loads((path / "config.json" if path.is_dir() else path).read_text()))

    @classmethod
    def from_dict(cls, data):
        aliases = {
            "hidden_size": "dim", "moe_intermediate_size": "moe_inter_dim",
            "num_hidden_layers": "n_layers", "num_attention_heads": "n_heads",
            "rms_norm_eps": "norm_eps", "num_experts_per_tok": "top_k",
            "sliding_window": "window_size", "rope_head_dim": "qk_rope_head_dim",
            "route_scale": "routed_scaling_factor",
        }
        names = {item.name for item in fields(cls)}
        values = {aliases.get(k, k): v for k, v in data.get("text_config", data).items()
                  if aliases.get(k, k) in names}
        for key in ("bos_token_id", "eos_token_id", "pad_token_id", "image_token_id"):
            if key in data:
                values[key] = data[key]
        metadata = data.get("omlx_deepseek_v41", {})
        if metadata:
            if metadata.get("version", 1) != 1:
                raise ValueError("unsupported DeepSeek-V4.1 quantization metadata version")
            values["quantized_modules"] = metadata["quantized_modules"]
        return cls(**values)
