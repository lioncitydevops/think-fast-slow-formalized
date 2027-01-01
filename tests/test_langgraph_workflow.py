"""Tests for the LangGraph StateGraph dual-process cognitive workflow."""

from typing import Dict, List, Optional, Tuple
import pytest

from think_fast_slow.core.types import DecisionBand, Query, QwenResponse, System1Response
from think_fast_slow.observability import LangfuseManager
from think_fast_slow.patterns import (
    DualProcessController,
    create_p3_probe,
    create_p4_verifier,
    create_p5_reconcile,
    create_p7_nemotron_langgraph,
)


class DeterministicS1:
    """Stub System 1 engine for deterministic LangGraph edge testing."""

    def __init__(self, action: str, confidence: float, probs: Dict[str, float], raw: Optional[Dict] = None):
        self.action = action
        self.confidence = confidence
        self.probs = probs
        self.raw = raw or {}
        self.use_mock = True

    def judge(self, query: Query, auxiliary_task_question: Optional[Tuple[str, List[str]]] = None) -> System1Response:
        if query.task == "verification":
            # Force verifier revert when testing P4
            return System1Response(
                action="unsupported",
                confidence=0.92,
                probabilities={"supported": 0.08, "unsupported": 0.92},
                latency=0.01,
                provider="stub",
                model="stub-verifier",
            )
        return System1Response(
            action=self.action,
            confidence=self.confidence,
            probabilities=self.probs,
            latency=0.01,
            task_label=query.task or "general",
            provider="stub",
            model="stub-s1",
            raw=self.raw,
        )


class DeterministicS2:
    """Stub System 2 engine for deterministic LangGraph deliberation/reconcile testing."""

    def __init__(self, action: str, probe_action: Optional[str] = None):
        self.action = action
        self.probe_action = probe_action or action

    def think(
        self,
        query: Query,
        budget: int = 1024,
        mode: str = "blind",
        hint_a1: Optional[str] = None,
        hint_c: Optional[float] = None,
    ) -> QwenResponse:
        if budget == 0 or mode == "probe":
            return QwenResponse(
                action=self.probe_action,
                reasoning_trace="[stub probe]",
                budget_requested=0,
                tokens_used=18,
                latency=0.02,
                mode="probe:stub",
                model="nvidia/nemotron-3-nano-30b-a3b",
                provider="nemotron",
            )
        return QwenResponse(
            action=self.action,
            reasoning_trace="[stub deliberation]",
            budget_requested=budget,
            tokens_used=min(budget, 420),
            latency=0.05,
            mode=f"{mode}:tier2_nemotron_super",
            model="nvidia/nemotron-3-super-120b-a12b",
            provider="nemotron",
        )


def _sample_query(is_lure: bool = False) -> Query:
    return Query(
        id="lg_test_q1",
        text="Diff disables JWT signature verification when DEBUG=1.",
        question="Does this introduce a security risk?",
        options=["security_risk", "safe_to_merge"],
        gold_answer="security_risk",
        task="swe",
        metadata={"is_lure": is_lure},
    )


def test_langgraph_topology_and_mermaid():
    ctrl = create_p7_nemotron_langgraph(use_mock=True)
    topo = ctrl.get_topology()
    node_ids = [n["id"] for n in topo["nodes"]]
    assert "system1_decide" in node_ids
    assert "conflict_gate" in node_ids
    assert "metacognitive_router" in node_ids
    assert "act_release" in node_ids
    assert "give_up_fallback" in node_ids
    assert "system2_deliberate" in node_ids
    assert "system2_reconcile" in node_ids
    assert "system1_verify" in node_ids
    assert "finalize_decision" in node_ids
    mermaid = ctrl.get_mermaid()
    assert "system1_decide" in mermaid
    assert "metacognitive_router" in mermaid


def test_langgraph_act_band_route():
    s1 = DeterministicS1("security_risk", 0.95, {"security_risk": 0.95, "safe_to_merge": 0.05})
    s2 = DeterministicS2("safe_to_merge")
    ctrl = DualProcessController(system1_client=s1, system2_client=s2, tau=0.88)
    res = ctrl.execute(_sample_query(), thread_id="thread-act-1")
    assert res.band == DecisionBand.ACT
    assert res.action == "security_risk"
    assert res.tokens_spent == 0
    assert res.graph_path == [
        "system1_decide",
        "conflict_gate",
        "metacognitive_router",
        "act_release",
        "finalize_decision",
    ]
    # Verify MemorySaver persisted checkpoint for this thread
    ckpt = ctrl.get_checkpoint_state("thread-act-1")
    assert ckpt is not None
    assert ckpt["final_action"] == "security_risk"


def test_langgraph_give_up_band_route():
    # Maximum-entropy ambiguity c=0.50 -> d=1.0, s(0.50)=0, B*=0 and 1-c=0.50 > eps_g=0.35 -> GIVE_UP
    s1 = DeterministicS1("security_risk", 0.50, {"security_risk": 0.50, "safe_to_merge": 0.50})
    s2 = DeterministicS2("security_risk")
    loss_matrix = {
        "security_risk": {"security_risk": 0.0, "safe_to_merge": 5.0, "hold": 0.3},
        "safe_to_merge": {"security_risk": 5.0, "safe_to_merge": 0.0, "hold": 0.3},
        "hold": {"security_risk": 0.3, "safe_to_merge": 0.3, "hold": 0.0},
    }
    ctrl = DualProcessController(
        system1_client=s1,
        system2_client=s2,
        tau=0.88,
        give_up_tolerance=0.35,
        loss_matrix=loss_matrix,
    )
    res = ctrl.execute(_sample_query())
    assert res.band == DecisionBand.GIVE_UP
    assert res.action == "hold"
    assert res.graph_path == [
        "system1_decide",
        "conflict_gate",
        "metacognitive_router",
        "give_up_fallback",
        "finalize_decision",
    ]


def test_langgraph_deliberate_reconcile_and_verifier_routes():
    # Mid confidence c=0.72 -> DELIBERATE
    s1 = DeterministicS1("safe_to_merge", 0.72, {"safe_to_merge": 0.72, "security_risk": 0.28})
    s2 = DeterministicS2("security_risk")

    # P5 Reconcile route
    ctrl_p5 = create_p5_reconcile(system1=s1, system2=s2, tau=0.88)
    res_p5 = ctrl_p5.execute(_sample_query())
    assert res_p5.band == DecisionBand.DELIBERATE
    assert res_p5.mode == "RECONCILED"
    assert "system2_deliberate" in res_p5.graph_path
    assert "system2_reconcile" in res_p5.graph_path

    # P4 Verifier route reverts unsupported override back to a1
    ctrl_p4 = create_p4_verifier(system1=s1, system2=s2, tau=0.88)
    res_p4 = ctrl_p4.execute(_sample_query())
    assert res_p4.mode == "VERIFIER_REVERT"
    assert res_p4.action == "safe_to_merge"
    assert "system1_verify" in res_p4.graph_path


def test_langgraph_probe_conflict_escalation():
    # High confidence c=0.95, but P3 probe disagrees -> forces DELIBERATE
    s1 = DeterministicS1("safe_to_merge", 0.95, {"safe_to_merge": 0.95, "security_risk": 0.05})
    s2 = DeterministicS2(action="security_risk", probe_action="security_risk")
    ctrl = create_p3_probe(system1=s1, system2=s2, tau=0.88)
    res = ctrl.execute(_sample_query())
    assert res.band == DecisionBand.DELIBERATE
    assert res.action == "security_risk"
    assert res.notes["conflict"] is True


def test_langgraph_sqlite_checkpointer_and_streaming(tmp_path):
    db_file = str(tmp_path / "checkpoints.sqlite")
    lf = LangfuseManager(enabled=False)
    ctrl_sql = DualProcessController(
        system1_client=DeterministicS1("security_risk", 0.75, {"security_risk": 0.75, "safe_to_merge": 0.25}),
        system2_client=DeterministicS2("security_risk"),
        tau=0.88,
        checkpointer_type="sqlite",
        sqlite_path=db_file,
        langfuse_manager=lf,
    )
    events = list(ctrl_sql.stream(_sample_query(), thread_id="sql-thread-1"))
    node_events = [e["node"] for e in events if e["event"] == "node_complete"]
    final_events = [e for e in events if e["event"] == "final_result"]
    assert len(final_events) == 1
    assert node_events[0] == "system1_decide"
    assert node_events[-1] == "finalize_decision"

    ckpt = ctrl_sql.get_checkpoint_state("sql-thread-1")
    assert ckpt is not None
    assert ckpt["final_action"] == "security_risk"
    ctrl_sql.graph.close()


def test_langsmith_studio_graphs_invoke_cleanly(monkeypatch):
    monkeypatch.setenv("STUDIO_USE_MOCK", "true")
    import importlib
    import think_fast_slow.graph.studio as studio_mod

    importlib.reload(studio_mod)
    out_p7 = studio_mod.dual_process_p7_nemotron.invoke({})
    assert out_p7["final_action"] in ["security_risk", "safe_to_merge"]
    assert "studio_ingest" in out_p7["graph_path"]
    assert "finalize_decision" in out_p7["graph_path"]

    out_p3 = studio_mod.dual_process_p3_probe.invoke(
        {
            "text": "A bat and a ball cost $1.10 in total.",
            "question": "How much does the ball cost?",
            "options": ["$0.10", "$0.05"],
            "task": "crt",
            "is_lure": True,
            "gold_answer": "$0.05",
        }
    )
    assert out_p3["final_action"] in ["$0.10", "$0.05"]
    assert "probe_blind" in out_p3["graph_path"]
    assert "system1_decide" in out_p3["graph_path"]
