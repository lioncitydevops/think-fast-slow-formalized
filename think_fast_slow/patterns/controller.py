"""
Dual-Process Cognitive Controller (v2.0) — Powered by LangGraph StateGraph & Langfuse.

Formalizes Algorithm 1 from Zhang & Lee (ASSE 2026), Section 6, Table 7, and Figure 3
as a compiled LangGraph stateful cognitive workflow with full Langfuse tracing,
quantitative scoring, and NVIDIA Nemotron multi-model routing.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, Optional, Union

from ..core.types import ControllerResult, Query
from ..graph.workflow import DualProcessGraph
from ..metacognition.effort_allocation import NonparametricBudgetTable
from ..metacognition.fallbacks import ConformalPredictor
from ..observability.langfuse_manager import LangfuseManager, get_langfuse_manager
from ..system1.ensemble_client import EnsembleSystem1Client
from ..system1.jev_client import JevClient
from ..system1.laya_client import LayaClient
from ..system1.nemotron_client import (
    NemotronDecisionClient,
    NemotronEnsembleSystem1Client,
)
from ..system2.nemotron_client import (
    NemotronSafetyVerifier,
    NemotronTieredSystem2Client,
)
from ..system2.qwen_client import QwenClient
from ..system2.tiered_client import TieredSystem2Client


class DualProcessController:
    """
    Algorithm 1: Dual-process controller (one query), rebuilt on LangGraph + Langfuse.
    Every `.execute(query)` runs through the compiled 9-node LangGraph `StateGraph`
    with checkpointing (`MemorySaver` / `SqliteSaver`) and nested Langfuse spans/scores.
    """

    def __init__(
        self,
        system1_client: Optional[
            Union[
                NemotronDecisionClient,
                NemotronEnsembleSystem1Client,
                JevClient,
                LayaClient,
                EnsembleSystem1Client,
                Any,
            ]
        ] = None,
        qwen_client: Optional[
            Union[NemotronTieredSystem2Client, TieredSystem2Client, QwenClient, Any]
        ] = None,
        tau: float = 0.90,
        budget_table: Optional[NonparametricBudgetTable] = None,
        give_up_tolerance: float = 0.35,
        B_conf: int = 2048,
        B_a: int = 1024,
        kappa: float = 0.75,
        audit_share: float = 0.05,
        loss_matrix: Optional[Dict[str, Dict[str, float]]] = None,
        conformal_predictor: Optional[ConformalPredictor] = None,
        probe: bool = False,
        reconcile: bool = False,
        verify: bool = False,
        s1_conflict_gate: bool = False,
        jev_client: Optional[Any] = None,
        system2_client: Optional[Any] = None,
        pattern_name: str = "DualProcess",
        checkpointer_type: Optional[str] = None,
        sqlite_path: Optional[str] = None,
        langfuse_manager: Optional[LangfuseManager] = None,
        safety_verifier: Optional[NemotronSafetyVerifier] = None,
    ):
        self.system1 = system1_client or jev_client or NemotronDecisionClient()
        self.jev = self.system1  # Backward compatibility alias
        self.system2 = system2_client or qwen_client or NemotronTieredSystem2Client()
        self.qwen = self.system2  # Backward compatibility alias

        self.tau = tau
        self.budget_table = budget_table
        self.give_up_tolerance = give_up_tolerance
        self.B_conf = B_conf
        self.B_a = B_a
        self.kappa = kappa
        self.audit_share = audit_share
        self.loss_matrix = loss_matrix
        self.conformal = conformal_predictor or ConformalPredictor()
        self.probe = probe
        self.reconcile = reconcile
        self.verify = verify
        self.s1_conflict_gate = s1_conflict_gate
        self.pattern_name = pattern_name
        self.langfuse = langfuse_manager or get_langfuse_manager()

        self.graph = DualProcessGraph(
            system1_client=self.system1,
            system2_client=self.system2,
            tau=self.tau,
            budget_table=self.budget_table,
            give_up_tolerance=self.give_up_tolerance,
            B_conf=self.B_conf,
            B_a=self.B_a,
            kappa=self.kappa,
            audit_share=self.audit_share,
            loss_matrix=self.loss_matrix,
            conformal_predictor=self.conformal,
            probe=self.probe,
            reconcile=self.reconcile,
            verify=self.verify,
            s1_conflict_gate=self.s1_conflict_gate,
            pattern_name=self.pattern_name,
            checkpointer_type=checkpointer_type,
            sqlite_path=sqlite_path,
            langfuse_manager=self.langfuse,
            safety_verifier=safety_verifier,
        )

    def execute(
        self,
        query: Query,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> ControllerResult:
        """Execute Algorithm 1 via the compiled LangGraph StateGraph with Langfuse tracing."""
        return self.graph.invoke(query, thread_id=thread_id, session_id=session_id)

    def stream(
        self,
        query: Query,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream live node-by-node LangGraph execution events."""
        return self.graph.stream(query, thread_id=thread_id, session_id=session_id)

    def get_mermaid(self) -> str:
        """Return compiled LangGraph Mermaid diagram."""
        return self.graph.get_mermaid()

    def get_topology(self) -> Dict[str, Any]:
        """Return full LangGraph topology JSON + Mermaid."""
        return self.graph.get_topology()

    def get_checkpoint_state(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """Inspect persisted LangGraph checkpoint state for a thread."""
        return self.graph.get_checkpoint_state(thread_id)
