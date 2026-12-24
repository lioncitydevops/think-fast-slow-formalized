from typing import Optional, Union
from .qwen_client import QwenClient
from .tiered_client import TieredSystem2Client
from .nemotron_client import (
    NemotronTieredSystem2Client,
    NemotronSafetyVerifier,
    get_nemotron_catalog,
)
from .parser import extract_answer
from ..config import config

System2Client = Union[NemotronTieredSystem2Client, TieredSystem2Client, QwenClient]


def get_system2_client(
    provider: Optional[str] = None,
    use_mock: bool = False,
    **kwargs,
) -> System2Client:
    """
    Factory function returning the configured System 2 reasoning engine.
    Providers:
    - 'nemotron': Tiered NVIDIA Nemotron Suite (Nano 30B-A3B -> Super 120B-A12B -> Ultra 550B-A55B)
    - 'tiered': Tiered Local Qwen3-8B + Frontier 32B
    - 'qwen': Local Qwen3-8B
    """
    chosen = (provider or config.system2_provider or "nemotron").lower()
    if chosen in ("nemotron", "nemotron_tiered"):
        return NemotronTieredSystem2Client(use_mock=use_mock, **kwargs)
    elif chosen == "tiered":
        return TieredSystem2Client(use_mock=use_mock, **kwargs)
    else:
        return QwenClient(use_mock=use_mock, **kwargs)


__all__ = [
    "NemotronTieredSystem2Client",
    "NemotronSafetyVerifier",
    "get_nemotron_catalog",
    "QwenClient",
    "TieredSystem2Client",
    "get_system2_client",
    "System2Client",
    "extract_answer",
]
