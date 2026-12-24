import pytest
from pathlib import Path
from think_fast_slow.evaluation.benchmark_s1 import (
    run_system1_benchmark,
    format_benchmark_markdown_table,
    generate_html_report,
    compute_cohens_kappa,
)

def test_cohens_kappa_calculation():
    # Perfect agreement
    p1 = ["A", "B", "A", "C"]
    p2 = ["A", "B", "A", "C"]
    assert compute_cohens_kappa(p1, p2) == 1.0

    # Total disagreement
    p3 = ["B", "A", "C", "A"]
    kappa = compute_cohens_kappa(p1, p3)
    assert kappa < 0.5

def test_run_system1_benchmark_mock():
    results = run_system1_benchmark(samples_per_task=8, use_mock=True)
    assert "models" in results
    assert "concordance" in results
    assert results["total_queries_evaluated"] > 0

    models = results["models"]
    for m in ["TypeSafe Jev", "Laya AI", "Dual Ensemble"]:
        assert m in models
        m_data = models[m]
        assert 0.0 <= m_data["overall_accuracy"] <= 1.0
        assert 0.0 <= m_data["ece"] <= 1.0
        assert 0.0 <= m_data["brier_score"] <= 2.0
        assert "latency" in m_data
        assert m_data["latency"]["mean_ms"] >= 0.0
        assert "act_bands" in m_data
        assert "system2_escalation_synergy" in m_data

    conc = results["concordance"]
    assert 0.0 <= conc["raw_agreement_rate"] <= 1.0
    assert -1.0 <= conc["cohens_kappa"] <= 1.0

def test_format_benchmark_table_and_html(tmp_path):
    results = run_system1_benchmark(samples_per_task=6, use_mock=True)
    table_str = format_benchmark_markdown_table(results)
    assert "SYSTEM 1 HEAD-TO-HEAD BENCHMARK" in table_str
    assert "TypeSafe Jev" in table_str
    assert "Laya AI" in table_str
    assert "Dual Ensemble" in table_str

    html_file = tmp_path / "test_benchmark.html"
    out = generate_html_report(results, str(html_file))
    assert Path(out).exists()
    content = Path(out).read_text(encoding="utf-8")
    assert "TypeSafe Jev vs Laya AI" in content
    assert "Dual Ensemble" in content
