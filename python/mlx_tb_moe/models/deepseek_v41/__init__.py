# SPDX-License-Identifier: Apache-2.0
"""Run DeepSeek-V4.1-Flash and DSpark from the standalone package.

DeepSeek-AI published the architecture and reference equations (MIT).
jundot/omlx published the omlx_deepseek_v41 checkpoint quantization layout
and MLX cache conventions (https://github.com/jundot/omlx, Apache-2.0 / MIT).
"""

from .attention import DeepSeekV41Cache
from .config import DeepSeekV41Config
from .dspark import DSparkContextCache
from .engram import build_compressed_token_map
from .loader import load_deepseek_v41
from .model import DeepSeekV41Model
from .moe import LocalSlruExpertBank

__all__ = [
    "DeepSeekV41Config", "DeepSeekV41Model", "DeepSeekV41Cache", "DSparkContextCache",
    "LocalSlruExpertBank", "load_deepseek_v41", "generate_stream", "generate_text",
    "build_compressed_token_map",
]


def __getattr__(name):
    # Keep the CLI module unloaded until called, including when invoked with -m.
    if name in ("generate_stream", "generate_text"):
        from . import generate
        return getattr(generate, name)
    raise AttributeError(name)
