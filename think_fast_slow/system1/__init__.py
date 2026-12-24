from typing import Optional, Union
from .jev_client import JevClient
from .laya_client import LayaClient
from .ensemble_client import EnsembleSystem1Client
from .nemotron_client import NemotronDecisionClient, NemotronEnsembleSystem1Client
from ..config import config

System1Client = Union[
    NemotronDecisionClient,
    NemotronEnsembleSystem1Client,
    JevClient,
    LayaClient,
    EnsembleSystem1Client,
]


def get_system1_client(
    provider: Optional[str] = None,
    use_mock: bool = False,
    fallback_to_mock: bool = False,
    **kwargs,
) -> System1Client:
    """
    Factory function returning the configured System 1 client.
    Providers:
    - 'nemotron': NVIDIA Nemotron 3.5 Decision 8B / Local Nemotron-3-Nano-30B-A3B (non-thinking)
    - 'nemotron_ensemble': Dual System 1 blending NVIDIA Nemotron + Laya AI (0-token conflict gate)
    - 'jev': TypeSafe Jev (Cloud Decision Engine)
    - 'laya': Laya AI (Open-Source / Wire-Compatible Decision Engine)
    - 'ensemble': Blended Jev + Laya ensemble
    """
    chosen_provider = (provider or config.system1_provider or "nemotron").lower()

    if chosen_provider in ("nemotron", "nemotron_decision", "nemotron_nano"):
        return NemotronDecisionClient(use_mock=use_mock, fallback_to_mock=fallback_to_mock, **kwargs)
    elif chosen_provider in ("nemotron_ensemble", "nemotron_laya"):
        return NemotronEnsembleSystem1Client(use_mock=use_mock, **kwargs)
    elif chosen_provider == "laya":
        return LayaClient(use_mock=use_mock, fallback_to_mock=fallback_to_mock, **kwargs)
    elif chosen_provider in ("ensemble", "blend", "both"):
        return EnsembleSystem1Client(use_mock=use_mock, **kwargs)
    else:
        return JevClient(use_mock=use_mock, fallback_to_mock=fallback_to_mock, **kwargs)


__all__ = [
    "NemotronDecisionClient",
    "NemotronEnsembleSystem1Client",
    "JevClient",
    "LayaClient",
    "EnsembleSystem1Client",
    "get_system1_client",
    "System1Client",
]
