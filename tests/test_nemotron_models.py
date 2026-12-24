"""Tests for the NVIDIA Nemotron Multi-Model Suite & FastAPI endpoints."""

from fastapi.testclient import TestClient

from think_fast_slow.core.types import DecisionBand, Query
from think_fast_slow.patterns import create_p7_nemotron_langgraph
from think_fast_slow.system1 import (
    NemotronDecisionClient,
    NemotronEnsembleSystem1Client,
    get_system1_client,
)
from think_fast_slow.system1.nemotron_client import _parse_decision_json
from think_fast_slow.system2 import (
    NemotronSafetyVerifier,
    NemotronTieredSystem2Client,
    get_nemotron_catalog,
    get_system2_client,
)
from think_fast_slow.web.server import app


def test_nemotron_decision_json_parser():
    raw = '<think>quick check</think>```json\n{"choice": "security_risk", "confidence": 0.91, "probabilities": {"security_risk": 0.91, "safe_to_merge": 0.09}}\n```'
    act, conf, probs = _parse_decision_json(raw, ["security_risk", "safe_to_merge"])
    assert act == "security_risk"
    assert abs(conf - 0.91) < 1e-4
    assert abs(sum(probs.values()) - 1.0) < 1e-3


def test_nemotron_system1_and_ensemble_clients():
    s1 = get_system1_client(provider="nemotron", use_mock=True)
    assert isinstance(s1, NemotronDecisionClient)

    q = Query(
        id="nem_s1_1",
        text="Water freezes at 0 degrees Celsius at 1 atm.",
        question="Is this statement factually accurate?",
        options=["Yes", "No"],
        gold_answer="Yes",
    )
    r = s1.judge(q, auxiliary_task_question=("Domain?", ["science", "finance"]))
    assert r.action in ["Yes", "No"]
    assert r.provider == "nemotron"
    assert 0.5 <= r.confidence <= 1.0
    assert r.task_label == "science"

    ens = get_system1_client(provider="nemotron_ensemble", use_mock=True)
    assert isinstance(ens, NemotronEnsembleSystem1Client)
    r_ens = ens.judge(q)
    assert r_ens.provider == "nemotron_ensemble"
    assert "agreement" in (r_ens.raw or {})
    assert abs(sum(r_ens.probabilities.values()) - 1.0) < 0.02


def test_nemotron_tiered_system2_routing():
    s2 = get_system2_client(provider="nemotron", use_mock=True)
    assert isinstance(s2, NemotronTieredSystem2Client)

    q_std = Query(
        id="nem_s2_std",
        text="Standard routing query.",
        question="Select answer:",
        options=["A", "B"],
        gold_answer="A",
    )
    # Tier 0: Probe (B=0) -> Nemotron-3-Nano non-thinking
    r0 = s2.think(q_std, budget=0, mode="probe")
    assert "tier0_nemotron_nano_probe" in r0.mode
    assert "nano" in (r0.model or "").lower()

    # Tier 1: Light deliberation (B=512) -> Nemotron-3-Nano thinking
    r1 = s2.think(q_std, budget=512, mode="blind")
    assert "tier1_nemotron_nano" in r1.mode
    assert "nano" in (r1.model or "").lower()

    # Tier 2: Deep deliberation (B=2048) -> Nemotron-3-Super 120B-A12B
    r2 = s2.think(q_std, budget=2048, mode="blind")
    assert "tier2_nemotron_super" in r2.mode
    assert "super" in (r2.model or "").lower()

    # Tier 3: Very large budget (B=4096) -> Nemotron-3-Ultra 550B-A55B
    r3 = s2.think(q_std, budget=4096, mode="blind")
    assert "tier3_nemotron_ultra" in r3.mode
    assert "ultra" in (r3.model or "").lower()

    # Tier 3: CRT cognitive lure automatically escalated to Nemotron-3-Ultra even at small budget
    q_lure = Query(
        id="crt_lure_nem",
        text="If 5 machines take 5 minutes to make 5 widgets, how long for 100 machines to make 100 widgets?",
        question="Duration?",
        options=["100 minutes", "5 minutes"],
        gold_answer="5 minutes",
        metadata={"is_lure": True},
    )
    r_lure = s2.think(q_lure, budget=512, mode="blind")
    assert "tier3_nemotron_ultra" in r_lure.mode
    assert "ultra" in (r_lure.model or "").lower()


def test_nemotron_catalog_and_safety_verifier():
    catalog = get_nemotron_catalog()
    assert catalog["source_url"] == "https://developer.nvidia.com/topics/ai/nemotron"
    assert len(catalog["models"]) == 5
    model_ids = [m["model_id"] for m in catalog["models"]]
    assert any("decision" in m for m in model_ids)
    assert any("nano" in m for m in model_ids)
    assert any("super" in m for m in model_ids)
    assert any("ultra" in m for m in model_ids)
    assert any("safety" in m for m in model_ids)

    verifier = NemotronSafetyVerifier(fallback_s1=NemotronDecisionClient(use_mock=True), use_mock=True)
    q = Query(id="v1", text="Context", question="Safe?", options=["safe", "unsafe"], gold_answer="unsafe")
    verdict = verifier.verify_override(q, a1="safe", b="unsafe", reasoning_trace="Checked auth bypass.")
    assert verdict["verdict"] in ("supported", "unsupported")
    assert 0.0 <= verdict["unsupported_prob"] <= 1.0


def test_p7_nemotron_langgraph_lure_end_to_end():
    ctrl = create_p7_nemotron_langgraph(use_mock=True, tau=0.88)
    q_lure = Query(
        id="p7_lure",
        text="A lily pad doubles in size every day. It covers the lake in 48 days.",
        question="On what day does it cover half the lake?",
        options=["24 days", "47 days"],
        gold_answer="47 days",
        metadata={"is_lure": True},
    )
    res = ctrl.execute(q_lure)
    assert res.band == DecisionBand.DELIBERATE
    assert res.action in ["24 days", "47 days"]
    assert res.qwen is not None
    assert "tier3_nemotron_ultra" in res.qwen.mode
    assert "system2_deliberate" in res.graph_path


def test_fastapi_langgraph_langfuse_nemotron_endpoints():
    client = TestClient(app)

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    data = r_status.json()
    assert "langgraph" in data
    assert "langfuse" in data
    assert "nemotron" in data

    r_graph = client.get("/api/graph")
    assert r_graph.status_code == 200
    assert len(r_graph.json()["nodes"]) == 10
    assert "system1_decide" in r_graph.json()["mermaid"]
    assert "probe_blind" in r_graph.json()["mermaid"]

    r_cat = client.get("/api/nemotron/catalog")
    assert r_cat.status_code == 200
    assert len(r_cat.json()["models"]) == 5

    r_query = client.post(
        "/api/query",
        json={
            "text": "Diff bypasses auth token check when DEBUG=1.",
            "question": "Is there a security risk?",
            "options": ["security_risk", "safe_to_merge"],
            "pattern": "P7",
            "system1_provider": "nemotron_ensemble",
            "system2_provider": "nemotron",
            "tau": 0.88,
            "use_mock": True,
        },
    )
    assert r_query.status_code == 200
    q_data = r_query.json()
    assert q_data["action"] in ["security_risk", "safe_to_merge"]
    assert len(q_data["langgraph"]["graph_path"]) >= 4
    trace_id = q_data["langfuse"]["trace_id"]
    assert trace_id

    r_traces = client.get("/api/traces")
    assert r_traces.status_code == 200
    assert any(t["trace_id"] == trace_id for t in r_traces.json()["traces"])

    r_stream = client.post(
        "/api/query/stream",
        json={
            "text": "Routine check",
            "question": "Approve?",
            "options": ["approve", "reject"],
            "pattern": "P7",
            "use_mock": True,
        },
    )
    assert r_stream.status_code == 200
    assert "final_result" in r_stream.text

