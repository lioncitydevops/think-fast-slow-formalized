from typing import Any, Optional

from ..metacognition.effort_allocation import NonparametricBudgetTable
from ..observability.langfuse_manager import LangfuseManager
from ..system1 import (
    EnsembleSystem1Client,
    JevClient,
    LayaClient,
    NemotronDecisionClient,
    NemotronEnsembleSystem1Client,
)
from ..system2 import (
    NemotronSafetyVerifier,
    NemotronTieredSystem2Client,
    QwenClient,
    TieredSystem2Client,
)
from .controller import DualProcessController


def _resolve_system1(system1: Optional[Any], jev: Optional[Any]) -> Any:
    return system1 if system1 is not None else jev


def create_p1_cascade(
    jev: Optional[Any] = None,
    qwen: Optional[Any] = None,
    tau: float = 0.90,
    fixed_budget: int = 1024,
    system1: Optional[Any] = None,
    system2: Optional[Any] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 1 (P1 Cascade): Default-interventionist.
    Deliberates at a fixed budget when c < tau via LangGraph StateGraph.
    """
    s1 = _resolve_system1(system1, jev)
    return DualProcessController(
        system1_client=s1,
        system2_client=system2 or qwen,
        tau=tau,
        probe=False,
        reconcile=False,
        verify=False,
        pattern_name="P1_Cascade",
        langfuse_manager=langfuse_manager,
    )


def create_p2_budgeted(
    jev: Optional[Any] = None,
    qwen: Optional[Any] = None,
    tau: float = 0.90,
    budget_table: Optional[NonparametricBudgetTable] = None,
    system1: Optional[Any] = None,
    system2: Optional[Any] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 2 (P2 Budgeted Deliberation):
    Deliberates with a task-conditioned budget estimated nonparametrically.
    """
    s1 = _resolve_system1(system1, jev)
    return DualProcessController(
        system1_client=s1,
        system2_client=system2 or qwen,
        tau=tau,
        budget_table=budget_table,
        probe=False,
        reconcile=False,
        verify=False,
        pattern_name="P2_Budgeted",
        langfuse_manager=langfuse_manager,
    )


def create_p3_probe(
    jev: Optional[Any] = None,
    qwen: Optional[Any] = None,
    tau: float = 0.90,
    system1: Optional[Any] = None,
    system2: Optional[Any] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 3 (P3 Disagreement Probe): Parallel-competitive.
    Runs System 2 in non-thinking mode (B=0) alongside System 1, and thinks
    only on disagreement or when c < tau.
    """
    s1 = _resolve_system1(system1, jev)
    return DualProcessController(
        system1_client=s1,
        system2_client=system2 or qwen,
        tau=tau,
        probe=True,
        reconcile=False,
        verify=False,
        pattern_name="P3_Probe",
        langfuse_manager=langfuse_manager,
    )


def create_p4_verifier(
    jev: Optional[Any] = None,
    qwen: Optional[Any] = None,
    tau: float = 0.90,
    system1: Optional[Any] = None,
    system2: Optional[Any] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 4 (P4 System 1 / Nemotron Safety as Verifier):
    When System 2 overturns System 1, the Verifier node audits whether the
    reasoning trace factually supports the override, reverting hallucinations.
    """
    s1 = _resolve_system1(system1, jev)
    return DualProcessController(
        system1_client=s1,
        system2_client=system2 or qwen,
        tau=tau,
        probe=False,
        reconcile=False,
        verify=True,
        pattern_name="P4_Verifier",
        langfuse_manager=langfuse_manager,
    )


def create_p5_reconcile(
    jev: Optional[Any] = None,
    qwen: Optional[Any] = None,
    tau: float = 0.90,
    system1: Optional[Any] = None,
    system2: Optional[Any] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 5 (P5 Blind-then-Reconcile):
    System 2 reasons blind, then sees (a1, c) in a short second turn
    and may revise only on finding a concrete error.
    """
    s1 = _resolve_system1(system1, jev)
    return DualProcessController(
        system1_client=s1,
        system2_client=system2 or qwen,
        tau=tau,
        probe=False,
        reconcile=True,
        verify=False,
        pattern_name="P5_Reconcile",
        langfuse_manager=langfuse_manager,
    )


def create_p6_s1_conflict_tiered(
    system1: Optional[Any] = None,
    qwen: Optional[Any] = None,
    tau: float = 0.88,
    verify: bool = True,
    use_mock: bool = False,
    system2: Optional[Any] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 6 (Optimal Dual-S1 Conflict Gate + Tiered System 2):
    Uses 0-token Dual-S1 disagreement as a sub-second conflict trigger,
    routes deliberations across Tiered System 2, and runs P4 Verifier.
    """
    s1 = system1 or EnsembleSystem1Client(use_mock=use_mock)
    s2 = system2 or qwen or TieredSystem2Client(use_mock=use_mock)
    return DualProcessController(
        system1_client=s1,
        system2_client=s2,
        tau=tau,
        probe=False,
        s1_conflict_gate=True,
        reconcile=False,
        verify=verify,
        pattern_name="P6_Conflict_Tiered",
        langfuse_manager=langfuse_manager,
    )


def create_p7_nemotron_langgraph(
    system1: Optional[Any] = None,
    system2: Optional[Any] = None,
    tau: float = 0.88,
    verify: bool = True,
    reconcile: bool = False,
    use_mock: bool = False,
    checkpointer_type: Optional[str] = None,
    langfuse_manager: Optional[LangfuseManager] = None,
) -> DualProcessController:
    """
    Pattern 7 (Flagship NVIDIA Nemotron Multi-Model + LangGraph + Langfuse Suite):
    1. System 1: Dual Ensemble of NVIDIA Nemotron (3.5 Decision 8B / Local Nano 30B-A3B
       non-thinking) + Laya AI open-weights local model.
    2. Conflict Gate: 0-token Nemotron-vs-Laya consensus gate.
    3. Tiered System 2: NVIDIA Nemotron Cascade governed by EVC B*(c, task):
       - Tier 1 (0 < B <= 1200): Local Nemotron-3-Nano-30B-A3B (thinking=True)
       - Tier 2 (1200 < B <= 3600): Nemotron-3-Super-120B-A12B (LatentMoE)
       - Tier 3 (B > 3600 or CRT Lure): Nemotron-3-Ultra-550B-A55B (Frontier)
    4. Guardrail Verifier (P4): NVIDIA Nemotron Content Safety Reasoning 4B.
    5. Observability: Full LangGraph StateGraph checkpointing + Langfuse OTEL spans & scores.
    """
    s1 = system1 or NemotronEnsembleSystem1Client(use_mock=use_mock)
    s2 = system2 or NemotronTieredSystem2Client(use_mock=use_mock)
    verifier = NemotronSafetyVerifier(fallback_s1=s1, use_mock=use_mock)
    return DualProcessController(
        system1_client=s1,
        system2_client=s2,
        tau=tau,
        probe=False,
        s1_conflict_gate=True,
        reconcile=reconcile,
        verify=verify,
        pattern_name="P7_Nemotron_LangGraph",
        checkpointer_type=checkpointer_type,
        langfuse_manager=langfuse_manager,
        safety_verifier=verifier,
    )


__all__ = [
    "DualProcessController",
    "create_p1_cascade",
    "create_p2_budgeted",
    "create_p3_probe",
    "create_p4_verifier",
    "create_p5_reconcile",
    "create_p6_s1_conflict_tiered",
    "create_p7_nemotron_langgraph",
]
