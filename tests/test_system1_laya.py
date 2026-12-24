import pytest
import numpy as np
from think_fast_slow.core.types import Query, DecisionBand, System1Response
from think_fast_slow.system1.laya_client import LayaClient
from think_fast_slow.system2.qwen_client import QwenClient
from think_fast_slow.patterns.controller import DualProcessController
from think_fast_slow.patterns import create_p1_cascade, create_p3_probe

def test_laya_request_payload_format():
    """1. Test that Laya question payload conforms to Laya specification."""
    client = LayaClient(use_mock=True)
    query = Query(
        id="q_laya_choice",
        text="Applicant has 3 years of software development experience.",
        question="Select job tier:",
        options=["senior", "mid", "junior"],
    )
    payload = client._build_questions_payload(query)
    assert "decision" in payload
    assert payload["decision"]["type"] == "choice"
    assert payload["decision"]["instructions"] == "Select job tier:"
    assert set(payload["decision"]["criteria"].keys()) == {"senior", "mid", "junior"}

def test_laya_auxiliary_task_question():
    """2. Test auxiliary task classification bundled in same question dictionary."""
    client = LayaClient(use_mock=True)
    query = Query(
        id="q_aux",
        text="Customer request to reset corporate multi-factor authentication.",
        question="Select priority:",
        options=["High", "Medium", "Low"],
    )
    aux_q = ("Classify ticket category:", ["security", "billing", "hr"])
    resp = client.judge(query, auxiliary_task_question=aux_q)
    assert resp.action in ["High", "Medium", "Low"]
    assert resp.provider == "laya"
    assert resp.task_label in ["security", "billing", "hr", "general"]

def test_laya_mock_confidence_calibration():
    """3. Statistical calibration check P(a1 = y | c) = c for Laya emulator."""
    client = LayaClient(use_mock=True)
    n_samples = 200
    queries = [
        Query(
            id=f"laya_cal_{i}",
            text=f"Calibration passage {i}",
            question="Select truth value:",
            options=["True", "False"],
            gold_answer="True",
        )
        for i in range(n_samples)
    ]
    responses = [client.judge(q) for q in queries]
    confs = [r.confidence for r in responses]
    accs = [r.action == q.gold_answer for r, q in zip(responses, queries)]

    high_idx = [i for i, c in enumerate(confs) if c >= 0.80]
    high_acc = np.mean([accs[i] for i in high_idx])
    high_conf = np.mean([confs[i] for i in high_idx])
    assert abs(high_acc - high_conf) < 0.15

def test_laya_mock_wysiati_lure_vulnerability():
    """4. Test that CRT lure queries elicit intuitive wrong answers with high confidence."""
    client = LayaClient(use_mock=True)
    lure_query = Query(
        id="crt_lure_test",
        text="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        question="How much does the ball cost?",
        options=["$0.10", "$0.05"],
        gold_answer="$0.05",
        metadata={"is_lure": True},
    )
    resp = client.judge(lure_query)
    assert resp.confidence >= 0.80
    assert resp.action == "$0.10"  # Intuitive lure answer
    assert resp.provider == "laya"

def test_laya_probability_normalization():
    """5. Test probability vector normalization in Laya response."""
    client = LayaClient(use_mock=True)
    query = Query(
        id="q_norm",
        text="Multi-class routing passage",
        question="Select category",
        options=["Alpha", "Beta", "Gamma", "Delta"],
    )
    resp = client.judge(query)
    total_p = sum(resp.probabilities.values())
    assert abs(total_p - 1.0) < 1e-4

def test_laya_fail_closed_on_error():
    """6. Test that LayaClient fails closed and raises exception when fallback_to_mock=False."""
    client = LayaClient(
        use_mock=False,
        backend="http",
        prefer_local=False,
        base_url="http://127.0.0.1:9999/v1",
        fallback_to_mock=False,
        timeout=0.1,
    )
    query = Query(
        id="q_err",
        text="Test network fail closed",
        question="Will this fail?",
        options=["Yes", "No"],
    )
    with pytest.raises(Exception):
        client.judge(query)

def test_laya_with_dual_process_controller():
    """7. Test end-to-end integration of LayaClient with DualProcessController."""
    laya_client = LayaClient(use_mock=True)
    qwen_client = QwenClient(use_mock=True)

    controller = create_p3_probe(system1=laya_client, qwen=qwen_client, tau=0.85)

    test_query = Query(
        id="laya_controller_01",
        text="A company achieved 25% profit margin this quarter.",
        question="Was the company profitable?",
        options=["Yes", "No"],
        gold_answer="Yes",
    )

    result = controller.execute(test_query)
    assert result.action in ["Yes", "No"]
    assert result.band in [DecisionBand.ACT, DecisionBand.DELIBERATE, DecisionBand.GIVE_UP]
    assert result.system1 is not None
    assert result.system1.provider == "laya"
    assert result.jev is not None  # Backward compatibility alias
    assert result.jev.provider == "laya"
