"""
Compiled LangGraph StateGraph Orchestrator for Think Fast, Slow (v2.0).

Graph Topology (faithful to Algorithm 1 & Figure 3 of Zhang & Lee, ASSE 2026):

    START
      │
      ▼
  system1_decide          (Nemotron Decision / Nano / Laya / Jev / Ensemble)
      │
      ▼
  conflict_gate           (0-token Dual-S1 Conflict Gate or B=0 Nano Probe)
      │
      ▼
  metacognitive_router    (EVC B*(c, task) + GiveUp(c, B) check)
      ├── "act"        ──▶ act_release ──────────────────────────┐
      ├── "give_up"    ──▶ give_up_fallback ─────────────────────┤
      └── "deliberate" ──▶ system2_deliberate (Nemotron Tiered)  │
                              ├── "reconcile" ──▶ system2_reconcile
                              │                     ├── "verify" ──▶ system1_verify ─┐
                              │                     └── "finalize" ──────────────────┤
                              ├── "verify"    ──▶ system1_verify ────────────────────┤
                              └── "finalize"  ───────────────────────────────────────┤
                                                                                     ▼
                                                                             finalize_decision
                                                                                     │
                                                                                    END
"""

from __future__ import annotations

import sqlite3
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ..config import config as app_config
from ..core.types import (
    ControllerResult,
    DecisionBand,
    Query,
    QwenResponse,
    System1Response,
)
from ..metacognition.effort_allocation import NonparametricBudgetTable
from ..metacognition.fallbacks import ConformalPredictor
from ..observability.langfuse_manager import LangfuseManager, get_langfuse_manager
from ..system2.nemotron_client import NemotronSafetyVerifier
from .nodes import build_cognitive_nodes
from .state import DualProcessState

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except Exception:  # pragma: no cover
    SqliteSaver = None


GRAPH_NODES_META: List[Dict[str, str]] = [
    {"id": "system1_decide", "label": "System 1 · Fast Decision", "category": "system1"},
    {"id": "conflict_gate", "label": "Conflict Gate / B=0 Probe", "category": "guardrail"},
    {"id": "metacognitive_router", "label": "Metacognitive EVC Router", "category": "metacognition"},
    {"id": "act_release", "label": "Act Release (Least Effort)", "category": "act"},
    {"id": "give_up_fallback", "label": "Give-Up Bayes & Conformal", "category": "fallback"},
    {"id": "system2_deliberate", "label": "System 2 · Nemotron Tiered", "category": "system2"},
    {"id": "system2_reconcile", "label": "P5 Blind-then-Reconcile", "category": "system2"},
    {"id": "system1_verify", "label": "P4 Safety / S1 Verifier", "category": "guardrail"},
    {"id": "finalize_decision", "label": "Finalize & Langfuse Score", "category": "observability"},
]

GRAPH_EDGES_META: List[Dict[str, str]] = [
    {"source": "__start__", "target": "system1_decide", "condition": "entry"},
    {"source": "system1_decide", "target": "conflict_gate", "condition": "always"},
    {"source": "conflict_gate", "target": "metacognitive_router", "condition": "always"},
    {"source": "metacognitive_router", "target": "act_release", "condition": "act (c >= tau)"},
    {"source": "metacognitive_router", "target": "give_up_fallback", "condition": "give_up (err > eps_g)"},
    {"source": "metacognitive_router", "target": "system2_deliberate", "condition": "deliberate (B* > 0)"},
    {"source": "act_release", "target": "finalize_decision", "condition": "always"},
    {"source": "give_up_fallback", "target": "finalize_decision", "condition": "always"},
    {"source": "system2_deliberate", "target": "system2_reconcile", "condition": "reconcile (P5)"},
    {"source": "system2_deliberate", "target": "system1_verify", "condition": "verify (P4, b != a1)"},
    {"source": "system2_deliberate", "target": "finalize_decision", "condition": "finalize"},
    {"source": "system2_reconcile", "target": "system1_verify", "condition": "verify (P4, b != a1)"},
    {"source": "system2_reconcile", "target": "finalize_decision", "condition": "finalize"},
    {"source": "system1_verify", "target": "finalize_decision", "condition": "always"},
    {"source": "finalize_decision", "target": "__end__", "condition": "exit"},
]


class DualProcessGraph:
    """
    First-class LangGraph StateGraph + Langfuse Orchestrator for the Dual-Process System.
    """

    def __init__(
        self,
        *,
        system1_client: Any,
        system2_client: Any,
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
        pattern_name: str = "custom",
        checkpointer_type: Optional[str] = None,
        sqlite_path: Optional[str] = None,
        langfuse_manager: Optional[LangfuseManager] = None,
        safety_verifier: Optional[NemotronSafetyVerifier] = None,
    ):
        self.system1_client = system1_client
        self.system2_client = system2_client
        self.pattern_name = pattern_name
        self.langfuse = langfuse_manager or get_langfuse_manager()
        self._sqlite_conn: Optional[sqlite3.Connection] = None

        cp_type = (checkpointer_type or app_config.langgraph_checkpointer or "memory").lower()
        self.checkpointer_type = cp_type
        if cp_type == "sqlite" and SqliteSaver is not None:
            db_path = sqlite_path or app_config.langgraph_sqlite_path
            self._sqlite_conn = sqlite3.connect(db_path, check_same_thread=False)
            self.checkpointer = SqliteSaver(self._sqlite_conn)
        else:
            self.checkpointer = MemorySaver()

        nodes = build_cognitive_nodes(
            system1_client=system1_client,
            system2_client=system2_client,
            tau=tau,
            budget_table=budget_table,
            give_up_tolerance=give_up_tolerance,
            B_conf=B_conf,
            B_a=B_a,
            kappa=kappa,
            audit_share=audit_share,
            loss_matrix=loss_matrix,
            conformal_predictor=conformal_predictor,
            probe=probe,
            reconcile=reconcile,
            verify=verify,
            s1_conflict_gate=s1_conflict_gate,
            safety_verifier=safety_verifier,
        )

        builder = StateGraph(DualProcessState)
        for node_name in (
            "system1_decide",
            "conflict_gate",
            "metacognitive_router",
            "act_release",
            "give_up_fallback",
            "system2_deliberate",
            "system2_reconcile",
            "system1_verify",
            "finalize_decision",
        ):
            builder.add_node(node_name, nodes[node_name])

        builder.add_edge(START, "system1_decide")
        builder.add_edge("system1_decide", "conflict_gate")
        builder.add_edge("conflict_gate", "metacognitive_router")

        builder.add_conditional_edges(
            "metacognitive_router",
            nodes["_route_after_metacognition"],
            {
                "act": "act_release",
                "give_up": "give_up_fallback",
                "deliberate": "system2_deliberate",
            },
        )
        builder.add_edge("act_release", "finalize_decision")
        builder.add_edge("give_up_fallback", "finalize_decision")

        builder.add_conditional_edges(
            "system2_deliberate",
            nodes["_route_after_deliberate"],
            {
                "reconcile": "system2_reconcile",
                "verify": "system1_verify",
                "finalize": "finalize_decision",
            },
        )
        builder.add_conditional_edges(
            "system2_reconcile",
            nodes["_route_after_reconcile"],
            {
                "verify": "system1_verify",
                "finalize": "finalize_decision",
            },
        )
        builder.add_edge("system1_verify", "finalize_decision")
        builder.add_edge("finalize_decision", END)

        self.compiled = builder.compile(checkpointer=self.checkpointer)

    def _build_initial_state(self, query: Query) -> DualProcessState:
        return DualProcessState(
            query_id=query.id,
            text=query.text,
            question=query.question,
            options=list(query.options),
            gold_answer=query.gold_answer,
            task=query.task or "general",
            query_metadata=dict(query.metadata or {}),
            pattern_name=self.pattern_name,
            started_perf=time.perf_counter(),
            tokens_spent=0,
            graph_path=[],
            step_events=[],
        )

    def _state_to_result(
        self,
        final_state: Dict[str, Any],
        trace_id: str,
        trace_url: Optional[str],
        thread_id: str,
    ) -> ControllerResult:
        s1 = System1Response(
            action=final_state["s1_action"],
            confidence=float(final_state["s1_confidence"]),
            probabilities=dict(final_state["s1_probabilities"]),
            latency=float(final_state.get("s1_latency", 0.0)),
            task_label=final_state.get("s1_task_label"),
            provider=final_state.get("s1_provider", "nemotron"),
            model=final_state.get("s1_model"),
            raw=final_state.get("s1_raw"),
        )

        s2: Optional[QwenResponse] = None
        if final_state.get("s2_action") is not None:
            s2 = QwenResponse(
                action=final_state["s2_action"],
                reasoning_trace=final_state.get("s2_reasoning_trace") or "",
                budget_requested=int(final_state.get("s2_budget_requested", 0)),
                tokens_used=int(final_state.get("s2_tokens_used", 0)),
                latency=float(final_state.get("s2_latency", 0.0)),
                mode=final_state.get("s2_mode") or "blind",
                raw_content=final_state.get("s2_raw_content"),
                model=final_state.get("s2_model"),
                provider=final_state.get("s2_provider") or "nemotron",
            )
        elif final_state.get("probe_ran"):
            s2 = QwenResponse(
                action=final_state["probe_action"],
                reasoning_trace=final_state.get("probe_reasoning") or "",
                budget_requested=0,
                tokens_used=int(final_state.get("probe_tokens", 0)),
                latency=float(final_state.get("probe_latency", 0.0)),
                mode=final_state.get("probe_mode") or "probe",
                model=final_state.get("probe_model"),
                provider="nemotron",
            )

        return ControllerResult(
            query_id=final_state["query_id"],
            action=final_state["final_action"],
            band=DecisionBand(final_state["decision_band"]),
            mode=final_state["execution_mode"],
            tokens_spent=int(final_state.get("tokens_spent", 0)),
            total_latency=float(final_state.get("total_latency", 0.0)),
            system1=s1,
            jev=s1,
            qwen=s2,
            conformal_set=final_state.get("conformal_set"),
            is_correct=final_state.get("is_correct"),
            notes=dict(final_state.get("notes") or {}),
            trace_id=trace_id,
            trace_url=trace_url,
            thread_id=thread_id,
            graph_path=list(final_state.get("graph_path", [])),
            model_used=final_state.get("model_used"),
        )

    def invoke(
        self,
        query: Query,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> ControllerResult:
        """Execute the compiled LangGraph StateGraph wrapped in a Langfuse trace."""
        tid = thread_id or f"thread-{query.id}-{uuid.uuid4().hex[:6]}"
        init_state = self._build_initial_state(query)

        with self.langfuse.trace_run(
            name=f"langgraph:{self.pattern_name}",
            session_id=session_id or tid,
            tags=[
                "langgraph",
                f"pattern:{self.pattern_name}",
                f"task:{query.task or 'general'}",
            ],
            input_data={
                "query_id": query.id,
                "question": query.question,
                "options": query.options,
                "task": query.task,
            },
            metadata={
                "thread_id": tid,
                "checkpointer": self.checkpointer_type,
                "pattern": self.pattern_name,
            },
        ) as trace_session:
            run_config: Dict[str, Any] = {
                "configurable": {
                    "thread_id": tid,
                    "trace_session": trace_session,
                }
            }
            cb_handler = self.langfuse.get_langchain_handler(trace_id=trace_session.trace_id)
            if cb_handler is not None:
                run_config["callbacks"] = [cb_handler]

            final_state = self.compiled.invoke(init_state, config=run_config)
            return self._state_to_result(
                final_state=final_state,
                trace_id=trace_session.trace_id,
                trace_url=trace_session.trace_url,
                thread_id=tid,
            )

    def stream(
        self,
        query: Query,
        thread_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream real-time node-by-node state updates from the compiled LangGraph StateGraph."""
        tid = thread_id or f"thread-{query.id}-{uuid.uuid4().hex[:6]}"
        init_state = self._build_initial_state(query)

        with self.langfuse.trace_run(
            name=f"langgraph_stream:{self.pattern_name}",
            session_id=session_id or tid,
            tags=["langgraph", "stream", f"pattern:{self.pattern_name}"],
            input_data={"query_id": query.id, "question": query.question, "options": query.options},
            metadata={"thread_id": tid, "pattern": self.pattern_name},
        ) as trace_session:
            run_config: Dict[str, Any] = {
                "configurable": {
                    "thread_id": tid,
                    "trace_session": trace_session,
                }
            }
            cb_handler = self.langfuse.get_langchain_handler(trace_id=trace_session.trace_id)
            if cb_handler is not None:
                run_config["callbacks"] = [cb_handler]

            merged: Dict[str, Any] = dict(init_state)
            for chunk in self.compiled.stream(init_state, config=run_config, stream_mode="updates"):
                for node_name, update in chunk.items():
                    if isinstance(update, dict):
                        # Accumulate list reducers cleanly
                        for k, v in update.items():
                            if k in ("graph_path", "step_events") and isinstance(v, list):
                                merged[k] = list(merged.get(k, [])) + v
                            else:
                                merged[k] = v
                    yield {
                        "event": "node_complete",
                        "node": node_name,
                        "trace_id": trace_session.trace_id,
                        "thread_id": tid,
                        "update": {
                            k: v for k, v in (update.items() if isinstance(update, dict) else [])
                            if k not in ("step_events",)
                        },
                    }

            result = self._state_to_result(
                final_state=merged,
                trace_id=trace_session.trace_id,
                trace_url=trace_session.trace_url,
                thread_id=tid,
            )
            yield {
                "event": "final_result",
                "trace_id": trace_session.trace_id,
                "trace_url": trace_session.trace_url,
                "thread_id": tid,
                "result": result,
            }

    def get_checkpoint_state(self, thread_id: str) -> Optional[Dict[str, Any]]:
        """Inspect persisted LangGraph checkpoint state for a given thread_id."""
        try:
            snapshot = self.compiled.get_state({"configurable": {"thread_id": thread_id}})
            return dict(snapshot.values) if snapshot and snapshot.values else None
        except Exception:
            return None

    def get_mermaid(self) -> str:
        """Export the live compiled LangGraph Mermaid diagram."""
        return self.compiled.get_graph().draw_mermaid()

    def get_topology(self) -> Dict[str, Any]:
        """Return structured graph topology + live Mermaid source for UI visualization."""
        return {
            "framework": "LangGraph StateGraph",
            "checkpointer": self.checkpointer_type,
            "pattern": self.pattern_name,
            "nodes": GRAPH_NODES_META,
            "edges": GRAPH_EDGES_META,
            "mermaid": self.get_mermaid(),
        }

    def close(self) -> None:
        if self._sqlite_conn is not None:
            try:
                self._sqlite_conn.close()
            except Exception:
                pass
            self._sqlite_conn = None

