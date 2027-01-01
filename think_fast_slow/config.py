import os
from pathlib import Path
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv
    BASE_DIR = Path(__file__).resolve().parent.parent
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass


def _default_local_nemotron_gguf() -> str:
    """Auto-discover local NVIDIA Nemotron GGUF if installed on this machine."""
    env_val = os.getenv("NEMOTRON_LOCAL_GGUF_PATH", "")
    if env_val:
        return env_val
    candidates = [
        Path.home()
        / ".lmstudio"
        / "models"
        / "lmstudio-community"
        / "NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF"
        / "NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf",
        Path(r"C:\Users\LENOVO\.lmstudio\models\lmstudio-community\NVIDIA-Nemotron-3-Nano-30B-A3B-GGUF\NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])


@dataclass
class DualProcessConfig:
    # ------------------------------------------------------------------
    # NVIDIA Nemotron Multi-Model Suite (https://developer.nvidia.com/topics/ai/nemotron)
    # ------------------------------------------------------------------
    nvidia_api_key: str = field(
        default_factory=lambda: os.getenv("NVIDIA_API_KEY", os.getenv("NGC_API_KEY", ""))
    )
    nvidia_api_base: str = field(
        default_factory=lambda: os.getenv("NVIDIA_API_BASE", "https://integrate.api.nvidia.com/v1")
    )
    # Local OpenAI-compatible server hosting Nemotron-3-Nano GGUF (LM Studio :1234 or llama-server :8088)
    nemotron_local_api_base: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_LOCAL_API_BASE", "http://127.0.0.1:1234/v1")
    )
    nemotron_local_api_key: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_LOCAL_API_KEY", "lm-studio")
    )
    nemotron_local_gguf_path: str = field(default_factory=_default_local_nemotron_gguf)

    # Specialized Nemotron model roles across System 1 & Tiered System 2 (verified live on NVIDIA NIM)
    nemotron_decision_model: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_DECISION_MODEL", "nvidia/nemotron-3.5-decision-8b")
    )
    nemotron_nano_model: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_NANO_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
    )
    nemotron_super_model: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_SUPER_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    )
    nemotron_ultra_model: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_ULTRA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
    )
    nemotron_safety_model: str = field(
        default_factory=lambda: os.getenv("NEMOTRON_SAFETY_MODEL", "nvidia/llama-3.1-nemotron-safety-guard-8b-v3")
    )

    # ------------------------------------------------------------------
    # LangGraph Orchestration & Checkpointing
    # ------------------------------------------------------------------
    langgraph_checkpointer: str = field(
        default_factory=lambda: os.getenv("LANGGRAPH_CHECKPOINTER", "memory")
    )  # "memory" or "sqlite"
    langgraph_sqlite_path: str = field(
        default_factory=lambda: os.getenv(
            "LANGGRAPH_SQLITE_PATH",
            str(Path(__file__).resolve().parent.parent / ".langgraph_checkpoints.sqlite"),
        )
    )

    # ------------------------------------------------------------------
    # Langfuse Observability, Tracing & Evaluation
    # ------------------------------------------------------------------
    langfuse_public_key: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", "")
    )
    langfuse_secret_key: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", "")
    )
    langfuse_base_url: str = field(
        default_factory=lambda: os.getenv(
            "LANGFUSE_BASE_URL",
            os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )
    )
    langfuse_enabled: bool = field(
        default_factory=lambda: os.getenv("LANGFUSE_ENABLED", "true").lower() in ("true", "1", "yes")
    )
    langfuse_environment: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_ENVIRONMENT", "development")
    )
    langfuse_release: str = field(
        default_factory=lambda: os.getenv("LANGFUSE_RELEASE", "2.0.0-langgraph-nemotron")
    )

    # ------------------------------------------------------------------
    # System 1 Legacy & Ensemble Providers: TypeSafe Jev & Laya AI
    # ------------------------------------------------------------------
    typesafe_api_key: str = field(
        default_factory=lambda: os.getenv("TYPESAFE_API_KEY", "")
    )
    typesafe_base_url: str = field(
        default_factory=lambda: os.getenv("TYPESAFE_BASE_URL", "https://api.typesafe.ai/v1")
    )
    typesafe_default_model: str = field(
        default_factory=lambda: os.getenv("TYPESAFE_DEFAULT_MODEL", "jev-latest")
    )

    laya_base_url: str = field(
        default_factory=lambda: os.getenv("LAYA_BASE_URL", "http://127.0.0.1:8001/v1")
    )
    laya_default_model: str = field(
        default_factory=lambda: os.getenv("LAYA_DEFAULT_MODEL", "convaiinnovations/laya")
    )
    laya_device: str = field(
        default_factory=lambda: os.getenv("LAYA_DEVICE", "auto")
    )
    laya_prefer_local: bool = field(
        default_factory=lambda: os.getenv("LAYA_PREFER_LOCAL", "true").lower() in ("true", "1", "yes")
    )

    # Active System 1 Provider: "nemotron", "nemotron_ensemble", "jev", "laya", or "ensemble"
    system1_provider: str = field(
        default_factory=lambda: os.getenv("SYSTEM1_PROVIDER", "nemotron")
    )
    # Active System 2 Provider: "nemotron" (tiered Nano/Super/Ultra), "tiered", or "qwen"
    system2_provider: str = field(
        default_factory=lambda: os.getenv("SYSTEM2_PROVIDER", "nemotron")
    )

    # ------------------------------------------------------------------
    # System 2 Legacy Local Qwen3-8B
    # ------------------------------------------------------------------
    qwen_api_base: str = field(
        default_factory=lambda: os.getenv("QWEN_API_BASE", "http://127.0.0.1:8088/v1")
    )
    qwen_api_key: str = field(
        default_factory=lambda: os.getenv("QWEN_API_KEY", "none")
    )
    qwen_model: str = field(
        default_factory=lambda: os.getenv("QWEN_MODEL", "qwen3-8b")
    )

    # Local Engine Binary & Model Paths
    llama_server_path: str = field(
        default_factory=lambda: os.getenv(
            "LLAMA_SERVER_PATH",
            r"C:\Users\LENOVO\.docker\bin\inference\llama-server.exe",
        )
    )
    qwen_gguf_path: str = field(
        default_factory=lambda: os.getenv(
            "QWEN_GGUF_PATH",
            r"C:\Users\LENOVO\LLM_ThumbDrive_exfat_backup\models\Qwen3-8B-Q4_K_M.gguf",
        )
    )
    llamafile_path: str = field(
        default_factory=lambda: os.getenv(
            "LLAMAFILE_PATH",
            r"C:\Users\LENOVO\LLM_ThumbDrive_exfat_backup\llamafile.exe",
        )
    )

    # Effort Allocation Hyperparameters (Paper Section 5.4 & Table 3/6)
    r: float = field(
        default_factory=lambda: float(os.getenv("DEFAULT_R", "0.1"))
    )
    gamma: float = field(
        default_factory=lambda: float(os.getenv("DEFAULT_GAMMA", "2.0"))
    )
    lambda_beta: float = field(
        default_factory=lambda: float(os.getenv("DEFAULT_LAMBDA_BETA", "0.01"))
    )
    beta: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_BETA", "1024"))
    )
    epsilon: float = field(
        default_factory=lambda: float(os.getenv("DEFAULT_EPSILON", "0.35"))
    )

    # Calibration & Conformal Defaults
    alpha: float = 0.05
    delta: float = 0.05

    @property
    def cost_lambda(self) -> float:
        return self.lambda_beta / self.beta

    @property
    def has_langfuse_credentials(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key and self.langfuse_enabled)

    @property
    def has_nvidia_api_key(self) -> bool:
        return bool(self.nvidia_api_key and len(self.nvidia_api_key) > 8)

    @property
    def has_local_nemotron_gguf(self) -> bool:
        return Path(self.nemotron_local_gguf_path).exists()


config = DualProcessConfig()
