"""
Thinking, Fast and Slow, Formalized (v2.0 — LangGraph × Langfuse × NVIDIA Nemotron)
Dual-process cognitive architecture based on Zhang & Lee (ASSE 2026),
orchestrated via LangGraph StateGraph, traced & scored via Langfuse, and
powered by the NVIDIA Nemotron Multi-Model Suite (Decision 8B, Local Nano 30B-A3B,
Super 120B-A12B, Ultra 550B-A55B, Safety 4B) alongside Laya AI and TypeSafe Jev.
"""

from .graph import DualProcessGraph, DualProcessState
from .observability import LangfuseManager, get_langfuse_manager
from .patterns import (
    DualProcessController,
    create_p1_cascade,
    create_p2_budgeted,
    create_p3_probe,
    create_p4_verifier,
    create_p5_reconcile,
    create_p6_s1_conflict_tiered,
    create_p7_nemotron_langgraph,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "DualProcessGraph",
    "DualProcessState",
    "DualProcessController",
    "LangfuseManager",
    "get_langfuse_manager",
    "create_p1_cascade",
    "create_p2_budgeted",
    "create_p3_probe",
    "create_p4_verifier",
    "create_p5_reconcile",
    "create_p6_s1_conflict_tiered",
    "create_p7_nemotron_langgraph",
]
