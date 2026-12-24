"""Tests for Langfuse observability, tracing, scoring, and prompt management."""

from think_fast_slow.core.types import Query
from think_fast_slow.evaluation.harness import EvaluationHarness
from think_fast_slow.observability import DEFAULT_PROMPTS, LangfuseManager
from think_fast_slow.patterns import create_p7_nemotron_langgraph


def test_langfuse_local_trace_spans_and_scores():
    lf = LangfuseManager(public_key="", secret_key="", enabled=True)
    assert lf.is_live_configured is False

    with lf.trace_run(
        name="unit_test_trace",
        session_id="sess-01",
        tags=["unit", "langgraph"],
        input_data={"q": "test"},
    ) as session:
        with session.span("system1_decide", as_type="generation", model="nvidia/nemotron-3.5-decision-8b") as s:
            s["output"] = {"action": "Yes", "confidence": 0.91}
        session.score("s1_confidence", 0.91, "NUMERIC")
        session.score("decision_band", "ACT", "CATEGORICAL")
        session.set_output({"action": "Yes"}, graph_path=["system1_decide", "finalize_decision"])
        tid = session.trace_id

    rec = lf.get_trace(tid)
    assert rec is not None
    assert rec["name"] == "unit_test_trace"
    assert len(rec["spans"]) == 1
    assert rec["spans"][0]["model"] == "nvidia/nemotron-3.5-decision-8b"
    assert rec["scores"]["s1_confidence"]["value"] == 0.91
    assert rec["scores"]["decision_band"]["value"] == "ACT"
    assert rec["graph_path"] == ["system1_decide", "finalize_decision"]


def test_langfuse_prompt_registry_fallback():
    lf = LangfuseManager(public_key="", secret_key="", enabled=False)
    for key in DEFAULT_PROMPTS:
        raw = lf.get_prompt(key)
        assert isinstance(raw, str) and len(raw) > 20

    rendered = lf.get_prompt(
        "s2-blind-deliberate",
        variables={"model": "nvidia/nemotron-3-super-120b-a12b", "budget": 2048, "options": "'Yes', 'No'"},
    )
    assert "nvidia/nemotron-3-super-120b-a12b" in rendered
    assert "'Yes', 'No'" in rendered
    # Sec. 8.3 (23 Dec 2026): B is used only as the token cap and never shown in the prompt
    assert "2048" not in rendered


def test_controller_emits_langfuse_trace_and_scores():
    lf = LangfuseManager(public_key="", secret_key="", enabled=True)
    ctrl = create_p7_nemotron_langgraph(use_mock=True, langfuse_manager=lf)
    q = Query(
        id="lf_ctrl_q",
        text="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        question="How much does the ball cost?",
        options=["$0.10", "$0.05"],
        gold_answer="$0.05",
        task="crt",
        metadata={"is_lure": True},
    )
    res = ctrl.execute(q)
    assert res.trace_id is not None
    assert res.trace_url is not None
    assert len(res.graph_path) >= 4

    trace = lf.get_trace(res.trace_id)
    assert trace is not None
    assert "s1_confidence" in trace["scores"]
    assert "evc_budget" in trace["scores"]
    assert "tokens_spent" in trace["scores"]
    assert "decision_band" in trace["scores"]
    assert "is_correct" in trace["scores"]
    assert len(trace["spans"]) >= 3


def test_evaluation_harness_logs_langfuse_suite_trace():
    harness = EvaluationHarness(use_mock=True, system1_provider="nemotron", system2_provider="nemotron")
    res = harness.run_full_suite(max_samples_per_task=15)
    assert "langfuse_trace_id" in res
    assert res["escalation_identity"]["identity_holds"] is True
    assert res["paired_decomposition"]["identity_holds"] is True
    assert all(not h["falsified"] for h in res["hypotheses"])

