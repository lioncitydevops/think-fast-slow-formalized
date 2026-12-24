import pytest
from think_fast_slow.core.types import Query, DecisionBand
from think_fast_slow.system1 import EnsembleSystem1Client, JevClient, LayaClient
from think_fast_slow.system2 import QwenClient, TieredSystem2Client
from think_fast_slow.patterns import create_p6_s1_conflict_tiered, DualProcessController
from think_fast_slow.evaluation.benchmark_s2 import (
    run_system2_optimality_benchmark,
    format_s2_benchmark_table,
)


def test_tiered_system2_routes_by_budget():
    """1. Test that TieredSystem2Client routes small budgets to Tier 1 (8B) and large budgets to Tier 2 (Frontier)."""
    tiered = TieredSystem2Client(use_mock=True, tier_threshold=1200)
    q_routine = Query(
        id="routine_01",
        text="Water boils at 100 degrees Celsius at standard atmospheric pressure.",
        question="Is this statement true?",
        options=["Yes", "No"],
        gold_answer="Yes",
    )

    # Small budget -> Tier 1 Qwen3-8B
    r_tier1 = tiered.think(q_routine, budget=512, mode="blind")
    assert "tier1_qwen8b" in r_tier1.mode
    assert r_tier1.action in ["Yes", "No"]

    # Large budget -> Tier 2 Frontier
    r_tier2 = tiered.think(q_routine, budget=2048, mode="blind")
    assert "tier2_frontier" in r_tier2.mode
    assert r_tier2.action in ["Yes", "No"]


def test_tiered_system2_routes_lures_to_frontier():
    """2. Test that CRT lure items are automatically routed to Tier 2 Frontier to prevent inverse scaling."""
    tiered = TieredSystem2Client(use_mock=True, tier_threshold=1200)
    q_lure = Query(
        id="crt_lure_99",
        text="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.",
        question="How much does the ball cost?",
        options=["$0.10", "$0.05"],
        gold_answer="$0.05",
        metadata={"is_lure": True},
    )
    r = tiered.think(q_lure, budget=512, mode="blind")
    assert "tier2_frontier" in r.mode


def test_s1_conflict_gate_triggers_deliberation():
    """3. Test that Jev-vs-Laya disagreement triggers deliberation without needing a Qwen B=0 probe."""
    ens = EnsembleSystem1Client(
        jev_client=JevClient(use_mock=True),
        laya_client=LayaClient(use_mock=True),
    )
    controller = create_p6_s1_conflict_tiered(
        system1=ens,
        qwen=TieredSystem2Client(use_mock=True),
        tau=0.88,
        use_mock=True,
    )
    q_lure = Query(
        id="crt_lure_gate",
        text="If 5 machines take 5 minutes to make 5 widgets, how long for 100 machines to make 100 widgets?",
        question="Select duration:",
        options=["100 minutes", "5 minutes"],
        gold_answer="5 minutes",
        metadata={"is_lure": True},
    )
    res = controller.execute(q_lure)
    assert res.band == DecisionBand.DELIBERATE
    assert res.action in ["100 minutes", "5 minutes"]


def test_system2_optimality_benchmark_suite():
    """4. Test end-to-end System 2 optimality benchmark comparing 4 architectures."""
    bench = run_system2_optimality_benchmark(samples_per_task=10, use_mock=True)
    assert "architectures" in bench
    archs = bench["architectures"]
    assert len(archs) == 4
    table_str = format_s2_benchmark_table(bench)
    assert "SYSTEM 2 & CONFLICT GATING OPTIMALITY BENCHMARK" in table_str

    # Optimal Tiered architecture should beat baseline Jev+Qwen3-8B in accuracy and latency
    base = archs["1. Jev + Qwen3-8B (P3 Probe)"]
    opt = archs["4. Ensemble Conflict Gate + Tiered S2 (8B + Frontier 32B)"]
    assert opt["overall_accuracy"] >= base["overall_accuracy"]
    assert opt["mean_pipeline_latency_ms"] < base["mean_pipeline_latency_ms"]

