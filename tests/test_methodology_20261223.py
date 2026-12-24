"""
Compliance tests for DOC-20261223-WA0000.pdf:
'When to Wake System 2: A Theory and Traceable Evaluation Protocol for Fast and Slow AI'
(Zhang & Lee, ASSE 2026, updated 19 & 23 December 2026).

Verifies:
- Sec. 4 & 8.1: c = max_k p_k (not vendor concentration formula)
- Sec. 8.3 & Table 12: Parallel Step 1 (S1) || Step 2 (probe), structural blindness via
  LangGraph per-node input_schema, B never shown in blind prompt, prompt SHA-256 hashes,
  and Table 12 categorical Langfuse scores (a1, a0, b, band, action)
- Sec. 8.4 & Table 13: All four confusion matrices computed from the local call log
  with zero extra model calls + Table 13 worked example replication
"""

from types import SimpleNamespace
from fastapi.testclient import TestClient

from think_fast_slow.core.types import Query, QwenResponse, System1Response
from think_fast_slow.evaluation.confusion_matrices import (
    compute_accuracy_by_class_matrix,
    compute_agreement_matrix,
    compute_all_confusion_matrices,
    compute_routing_matrix,
    compute_who_is_right_matrix,
    replicate_table_13,
)
from think_fast_slow.graph import BlindProbeInput, BlindThinkInput
from think_fast_slow.observability import DEFAULT_PROMPTS, LangfuseManager
from think_fast_slow.patterns import create_p3_probe
from think_fast_slow.system1.jev_client import JevClient
from think_fast_slow.web.server import app


def test_sec4_confidence_is_max_prob_not_vendor_concentration():
    """Sec. 4 & 8.1 (23 Dec 2026): c = max_k p_k, ignoring vendor (max_k p_k - 1/K)/(1 - 1/K)."""
    client = JevClient(api_key="dummy", use_mock=False)

    # K=4 choice: max_k p_k = 0.70, vendor concentration = (0.70 - 0.25)/0.75 = 0.60
    fake_choice = SimpleNamespace(
        choice="B",
        confidence=0.60,
        probabilities={"A": 0.10, "B": 0.70, "C": 0.10, "D": 0.10},
    )
    fake_sdk = SimpleNamespace(system_one=lambda state, questions: SimpleNamespace(choices={"decision": fake_choice}))
    client._sdk_client = fake_sdk

    q = Query(id="t2_choice", text="2+2?", question="Pick:", options=["A", "B", "C", "D"])
    resp = client._live_judge(q)
    assert abs(resp.confidence - 0.70) < 1e-6
    assert abs(resp.raw["vendor_concentration"] - 0.60) < 1e-6


def test_sec83_structural_blindness_and_parallel_probe():
    """Sec. 8.3 Checks 1 & 2: Blind input_schema omits s1_* fields; probe runs in parallel with S1; B not in prompt."""
    assert not any(k.startswith("s1_") for k in BlindProbeInput.__annotations__)
    assert not any(k.startswith("s1_") for k in BlindThinkInput.__annotations__)
    assert "budget" not in DEFAULT_PROMPTS["s2-blind-deliberate"].lower()

    captured_calls = []

    class RecordingS1:
        use_mock = True

        def judge(self, query: Query):
            return System1Response(
                action="No",
                confidence=0.92,
                probabilities={"No": 0.92, "Yes": 0.08},
                latency=0.01,
                provider="stub",
                model="stub-s1",
            )

    class RecordingS2:
        def think(self, query: Query, budget: int = 1024, mode: str = "blind", hint_a1=None, hint_c=None):
            captured_calls.append({"mode": mode, "budget": budget, "hint_a1": hint_a1, "hint_c": hint_c})
            return QwenResponse(
                action="Yes",
                reasoning_trace="[blind trace]",
                budget_requested=budget,
                tokens_used=20 if budget == 0 else 300,
                latency=0.02,
                mode=mode,
                model="nvidia/nemotron-3-nano-30b-a3b",
                provider="nemotron",
            )

    lf = LangfuseManager(public_key="", secret_key="", enabled=True)
    ctrl = create_p3_probe(system1=RecordingS1(), system2=RecordingS2(), tau=0.88, langfuse_manager=lf)

    # Check 1: compiled Mermaid has parallel fan-out from __start__ to both system1_decide and probe_blind
    mermaid = ctrl.get_mermaid()
    assert "__start__ --> system1_decide" in mermaid
    assert "__start__ --> probe_blind" in mermaid

    q = Query(id="blind_check", text="Context", question="Yes or No?", options=["Yes", "No"], gold_answer="Yes")
    res = ctrl.execute(q)

    # Probe disagreed (Yes != No) -> escalated to blind think
    assert "probe_blind" in res.graph_path
    assert "system1_decide" in res.graph_path
    assert "system2_deliberate" in res.graph_path
    assert all(c["hint_a1"] is None and c["hint_c"] is None for c in captured_calls)

    # Table 12 categorical scores & SHA-256 prompt hashes recorded on trace and local call log
    trace = lf.get_trace(res.trace_id)
    assert trace is not None
    assert trace["scores"]["a1"]["value"] == "No"
    assert trace["scores"]["a0"]["value"] == "Yes"
    assert trace["scores"]["b"]["value"] == "Yes"
    assert trace["scores"]["band"]["value"] == "DELIBERATE"
    assert trace["scores"]["action"]["value"] == "Yes"
    assert len(trace["prompt_hashes"]) == len(DEFAULT_PROMPTS)

    call_log = lf.get_call_log()
    assert len(call_log) == 1
    assert call_log[0]["trace_id"] == res.trace_id
    assert "s2-blind-deliberate" in call_log[0]["prompt_hashes"]


def test_sec84_four_confusion_matrices_and_table_13():
    """Sec. 8.4 & Table 13: All four confusion matrices hold exact identities."""
    # Matrix 1: Agreement (label-free, Cohen's kappa)
    agr = compute_agreement_matrix(["A", "A", "B", "B"], ["A", "B", "B", "B"], options=["A", "B"])
    assert agr["off_diagonal_mass_M"] == 0.25
    assert agr["raw_agreement"] == 0.75
    assert -1.0 <= agr["cohens_kappa"] <= 1.0

    # Matrix 2: Accuracy by Class + 'hold' row + expected loss (H7)
    loss_m = {
        "A": {"A": 0.0, "B": 4.0},
        "B": {"A": 4.0, "B": 0.0},
        "hold": {"A": 0.5, "B": 0.5},
    }
    acc_m = compute_accuracy_by_class_matrix(["A", "hold", "B", "A"], ["A", "B", "B", "A"], options=["A", "B"], loss_matrix=loss_m)
    assert "hold" in acc_m["pred_labels"]
    assert abs(acc_m["expected_loss"] - (0.5 / 4.0)) < 1e-6

    # Matrix 3: Who Is Right (including K > 2 both_wrong_agree vs both_wrong_disagree)
    wir = compute_who_is_right_matrix(
        a1_list=["A", "A", "B", "C", "C"],
        a2_list=["A", "B", "A", "C", "B"],
        gold_list=["A", "A", "A", "A", "A"],
        total_queries=10,
    )
    assert wir["counts"]["both_right"] == 1
    assert wir["counts"]["broken"] == 1
    assert wir["counts"]["fixed"] == 1
    assert wir["counts"]["both_wrong_agree"] == 1
    assert wir["counts"]["both_wrong_disagree"] == 1
    assert wir["identity_diff"] < 1e-12

    # Matrix 4: Routing (3 x 2)
    rt = compute_routing_matrix(
        bands=["ACT", "ACT", "DELIBERATE", "DELIBERATE", "GIVE_UP"],
        s1_actions=["A", "B", "B", "A", "B"],
        gold_list=["A", "A", "A", "A", "A"],
    )
    assert rt["counts"]["ACT"]["s1_right"] == 1
    assert rt["counts"]["ACT"]["s1_wrong"] == 1
    assert abs(rt["act_band_error_rate"] - 0.5) < 1e-6
    assert abs(rt["error_detection_recall"] - (1.0 / 3.0)) < 1e-6

    # Table 13 Worked Example Replication (lambda*beta = 0.01)
    t13 = replicate_table_13(n_samples=15000, lambda_beta=0.01)
    r_sh = t13["table_13a_routing"]["shares"]
    w_sh = t13["table_13b_who_is_right"]
    assert 0.44 <= r_sh["ACT"]["total"] <= 0.54
    assert 0.46 <= r_sh["DELIBERATE"]["total"] <= 0.56
    assert t13["table_13a_routing"]["act_band_error_rate"] < 0.10
    assert 0.025 <= w_sh["G_Z_fixed_minus_broken"] <= 0.055
    assert w_sh["identity_diff"] < 1e-12

    # API endpoint /api/confusion-matrices
    client = TestClient(app)
    resp = client.get("/api/confusion-matrices")
    assert resp.status_code == 200
    body = resp.json()
    assert "live_call_log_matrices" in body
    assert "table_13_worked_example" in body
