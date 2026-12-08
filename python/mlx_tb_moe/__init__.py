"""TBMOE paged experts and remote Engram for MLX."""

from .cache import ExpertSlotCache, PagedExpertBank
from .client import TbWeightClient
from .engram import NgramHash, RemoteEngramTable
from .omlx_adapter import (
    RemoteExpertOffloadPlan,
    RemoteSlab,
    RemoteTensorFile,
    all_expert_shards_local,
    local_first_enabled,
    open_tb_client,
)
from .rust_client import RustPagedExpertBank, RustTbWeightClient
from .switch_glu import OnDemandSwitchGLU, PagedSwitchGLU

__all__ = [
    "ExpertSlotCache", "NgramHash", "OnDemandSwitchGLU", "PagedExpertBank",
    "PagedSwitchGLU", "RemoteEngramTable", "RemoteExpertOffloadPlan", "RemoteSlab",
    "RemoteTensorFile", "RustPagedExpertBank", "RustTbWeightClient", "TbWeightClient",
    "all_expert_shards_local", "local_first_enabled", "open_tb_client",
]
