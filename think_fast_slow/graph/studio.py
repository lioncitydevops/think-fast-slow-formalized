"""
LangSmith Studio / LangGraph Platform Entrypoints for Think Fast, Slow (v2.0).

Exports three studio-ready CompiledStateGraphs (compiled WITHOUT a custom checkpointer
so LangSmith Studio's `langgraph dev` server manages persistence, state editing,
breakpoints, and time-travel debugging automatically):

1. `dual_process_p7_nemotron`:
   Flagship NVIDIA Nemotron + Laya Dual-S1 Conflict Gate -> EVC Router ->
   Nemotron Tiered S2 (Nano -> Super -> Ultra) -> Nemotron Safety 4B Verifier.
2. `dual_process_p3_probe`:
   Parallel-Competitive P3 graph showing live parallel fan-out
   (system1_decide || probe_blind under BlindProbeInput) + BlindThinkInput.
3. `dual_process_p5_reconcile`:
   Decision Hygiene P5 Blind-then-Reconcile workflow.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

# Ensure project root is on sys.path when loaded directly by path via langgraph.json
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

# Load Studio .env if present (without overriding project .env values)
try:
    from dotenv import load_dotenv

    _studio_env = Path(r"F:\My Drive\LangSmith_Studio_AntiGravity\.env")
    if _studio_env.exists():
        load_dotenv(_studio_env, override=False)
except Exception:
    pass

from think_fast_slow.system1 import (
    NemotronDecisionClient,
    NemotronEnsembleSystem1Client,
)
from think_fast_slow.system2 import (
    NemotronSafetyVerifier,
    NemotronTieredSystem2Client,
)
from think_fast_slow.graph.nodes import build_cognitive_nodes
from think_fast_slow.graph.state import BlindProbeInput, BlindThinkInput, DualProcessState


class StudioQueryInput(TypedDict, total=False):
    """Clean input form shown in LangSmith Studio UI."""

    text: str
    question: str
    options: List[str]
    task: str
    is_lure: bool
    gold_answer: Optional[str]


def _build_studio_graph(
    *,
    pattern_name: str,
    probe: bool = False,
    reconcile: bool = False,
    verify: bool = True,
    s1_conflict_gate: bool = True,
    tau: float = 0.88,
    use_mock: Optional[bool] = None,
):
    mock_mode = (
        use_mock
        if use_mock is not None
        else os.getenv("STUDIO_USE_MOCK", "false").lower() in ("1", "true", "yes")
    )

    if s1_conflict_gate:
        s1 = NemotronEnsembleSystem1Client(use_mock=mock_mode)
    else:
        s1 = NemotronDecisionClient(use_mock=mock_mode, fallback_to_mock=True)

    s2 = NemotronTieredSystem2Client(use_mock=mock_mode)
    verifier = NemotronSafetyVerifier(fallback_s1=s1, use_mock=mock_mode)

    nodes = build_cognitive_nodes(
        system1_client=s1,
        system2_client=s2,
        tau=tau,
        probe=probe,
        reconcile=reconcile,
        verify=verify,
        s1_conflict_gate=s1_conflict_gate,
        safety_verifier=verifier,
    )

    def studio_ingest(state: StudioQueryInput, config: RunnableConfig) -> Dict[str, Any]:
        """Populate defaults so clicking Submit in LangSmith Studio works immediately."""
        text = state.get("text") or (
            "Diff: modified auth token validation to bypass signature check in dev mode if DEBUG=1."
        )
        question = state.get("question") or (
            "Does this pull request introduce a critical security regression?"
        )
        options = state.get("options") or ["security_risk", "safe_to_merge"]
        task = state.get("task") or "swe"
        is_lure = bool(state.get("is_lure", False))
        gold = state.get("gold_answer")

        return {
            "query_id": f"studio_{uuid.uuid4().hex[:8]}",
            "text": text,
            "question": question,
            "options": list(options),
            "gold_answer": gold,
            "task": task,
            "query_metadata": {"is_lure": is_lure, "source": "langsmith_studio"},
            "pattern_name": pattern_name,
            "started_perf": time.perf_counter(),
            "tokens_spent": 0,
            "probe_tokens": 0,
            "s2_tokens_used": 0,
            "reconcile_tokens": 0,
            "graph_path": ["studio_ingest"],
            "step_events": [{"node": "studio_ingest", "pattern": pattern_name, "task": task}],
        }

    builder = StateGraph(DualProcessState, input_schema=StudioQueryInput)
    builder.add_node("studio_ingest", studio_ingest)
    builder.add_node("system1_decide", nodes["system1_decide"])
    if probe:
        builder.add_node("probe_blind", nodes["probe_blind"], input_schema=BlindProbeInput)
    builder.add_node("conflict_gate", nodes["conflict_gate"])
    builder.add_node("metacognitive_router", nodes["metacognitive_router"])
    builder.add_node("act_release", nodes["act_release"])
    builder.add_node("give_up_fallback", nodes["give_up_fallback"])
    builder.add_node("system2_deliberate", nodes["system2_deliberate"], input_schema=BlindThinkInput)
    builder.add_node("system2_reconcile", nodes["system2_reconcile"])
    builder.add_node("system1_verify", nodes["system1_verify"])
    builder.add_node("finalize_decision", nodes["finalize_decision"])

    builder.add_edge(START, "studio_ingest")
    builder.add_edge("studio_ingest", "system1_decide")
    if probe:
        builder.add_edge("studio_ingest", "probe_blind")
        builder.add_edge(["system1_decide", "probe_blind"], "conflict_gate")
    else:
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

    # IMPORTANT: Compile WITHOUT a custom checkpointer — LangSmith Studio injects its own!
    return builder.compile()


dual_process_p7_nemotron = _build_studio_graph(
    pattern_name="P7_Nemotron_LangGraph",
    probe=False,
    reconcile=False,
    verify=True,
    s1_conflict_gate=True,
)

dual_process_p3_probe = _build_studio_graph(
    pattern_name="P3_Parallel_Probe",
    probe=True,
    reconcile=False,
    verify=True,
    s1_conflict_gate=False,
)

dual_process_p5_reconcile = _build_studio_graph(
    pattern_name="P5_Blind_Then_Reconcile",
    probe=False,
    reconcile=True,
    verify=True,
    s1_conflict_gate=False,
)
