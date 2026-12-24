import pytest
from think_fast_slow.core.types import Query, DecisionBand
from think_fast_slow.system1 import JevClient, LayaClient, EnsembleSystem1Client, get_system1_client
from think_fast_slow.system2.qwen_client import QwenClient
from think_fast_slow.patterns import create_p1_cascade

def test_ensemble_average_strategy():
    """1. Test EnsembleSystem1Client with probability averaging strategy."""
    ens = EnsembleSystem1Client(
        jev_client=JevClient(use_mock=True),
        laya_client=LayaClient(use_mock=True),
        strategy="average",
    )
    query = Query(
        id="ens_01",
        text="The server CPU load is at 95% sustained for 30 minutes.",
        question="Is action required?",
        options=["Yes", "No"],
        gold_answer="Yes",
    )
    resp = ens.judge(query)
    assert resp.action in ["Yes", "No"]
    assert resp.provider == "ensemble"
    assert 0.5 <= resp.confidence <= 1.0
    assert abs(sum(resp.probabilities.values()) - 1.0) < 1e-3
    assert "agreement" in resp.raw

def test_ensemble_highest_confidence_strategy():
    """2. Test EnsembleSystem1Client with highest_confidence strategy."""
    ens = EnsembleSystem1Client(
        jev_client=JevClient(use_mock=True),
        laya_client=LayaClient(use_mock=True),
        strategy="highest_confidence",
    )
    query = Query(
        id="ens_02",
        text="Quarterly revenue exceeded forecasts.",
        question="Select outlook:",
        options=["Positive", "Neutral", "Negative"],
        gold_answer="Positive",
    )
    resp = ens.judge(query)
    assert resp.action in ["Positive", "Neutral", "Negative"]
    assert resp.provider == "ensemble"

def test_ensemble_factory_function():
    """3. Test get_system1_client factory for all supported providers."""
    client_jev = get_system1_client(provider="jev", use_mock=True)
    assert isinstance(client_jev, JevClient)

    client_laya = get_system1_client(provider="laya", use_mock=True)
    assert isinstance(client_laya, LayaClient)

    client_ens = get_system1_client(provider="ensemble", use_mock=True)
    assert isinstance(client_ens, EnsembleSystem1Client)

def test_ensemble_with_controller():
    """4. Test Ensemble System 1 driving DualProcessController."""
    ens_client = get_system1_client(provider="ensemble", use_mock=True)
    qwen_client = QwenClient(use_mock=True)

    controller = create_p1_cascade(system1=ens_client, qwen=qwen_client, tau=0.88)
    query = Query(
        id="ens_ctrl",
        text="Annual performance review.",
        question="Approve bonus?",
        options=["Yes", "No"],
    )
    res = controller.execute(query)
    assert res.action in ["Yes", "No"]
    assert res.system1.provider == "ensemble"
