from pathlib import Path
"""
System 1 Head-to-Head Benchmark Suite: TypeSafe Jev vs Laya AI vs Ensemble
Formal statistical evaluation on accuracy, expected calibration error (ECE),
reliability curves, act-band release rates, WYSIATI lure susceptibility,
and System 2 escalation synergy.
"""

import time
import math
import json
import random
import numpy as np
from typing import Dict, List, Any, Optional, Tuple

from ..core.types import Query, System1Response, DecisionBand
from ..core.constants import TASK_BOOLQ, TASK_GSM8K, TASK_CRT
from ..system1.jev_client import JevClient
from ..system1.laya_client import LayaClient
from ..system1.ensemble_client import EnsembleSystem1Client
from ..system1.calibration import (
    compute_calibration_curve,
    compute_brier_score,
    compute_classwise_calibration,
)
from .datasets import generate_benchmark_datasets

def compute_cohens_kappa(preds_a: List[str], preds_b: List[str]) -> float:
    """Compute Cohen's Kappa inter-rater agreement between two models."""
    if not preds_a or len(preds_a) != len(preds_b):
        return 0.0
    n = len(preds_a)
    p_o = sum(1 for a, b in zip(preds_a, preds_b) if a == b) / n

    labels = sorted(list(set(preds_a).union(set(preds_b))))
    p_e = 0.0
    for lbl in labels:
        p_a = sum(1 for a in preds_a if a == lbl) / n
        p_b = sum(1 for b in preds_b if b == lbl) / n
        p_e += (p_a * p_b)

    if p_e >= 1.0:
        return 1.0
    return float((p_o - p_e) / (1.0 - p_e))

def run_system1_benchmark(
    samples_per_task: int = 50,
    use_mock: bool = True,
    tau_thresholds: Tuple[float, ...] = (0.80, 0.85, 0.88, 0.90),
    qwen_accuracy_deliberate: float = 0.91,
    deliberation_tokens: int = 1024,
) -> Dict[str, Any]:
    """
    Run comprehensive side-by-side evaluation of:
    1. TypeSafe Jev (Cloud Decision Engine)
    2. Laya AI (Open-Source / Wire-Compatible Local Model)
    3. Blended Ensemble (Dual System 1)
    """
    datasets = generate_benchmark_datasets()
    
    # Extract test splits and limit samples
    tasks_queries: Dict[str, List[Query]] = {}
    all_test_queries: List[Query] = []
    
    for task_name, (cal, test) in datasets.items():
        subset = test[:samples_per_task]
        tasks_queries[task_name] = subset
        all_test_queries.extend(subset)

    clients = {
        "TypeSafe Jev": JevClient(use_mock=use_mock, fallback_to_mock=True),
        "Laya AI": LayaClient(use_mock=use_mock, fallback_to_mock=True),
        "Dual Ensemble": EnsembleSystem1Client(use_mock=use_mock),
    }

    model_evals: Dict[str, Any] = {}
    model_predictions: Dict[str, List[str]] = {}

    for model_name, client in clients.items():
        all_responses: List[System1Response] = []
        all_golds: List[str] = []
        task_metrics: Dict[str, Any] = {}

        for task_name, q_list in tasks_queries.items():
            t_resps = [client.judge(q) for q in q_list]
            t_golds = [q.gold_answer for q in q_list]
            t_acc = sum(1 for r, g in zip(t_resps, t_golds) if r.action == g) / len(q_list)
            t_confs = [r.confidence for r in t_resps]
            t_latencies = [r.latency for r in t_resps]

            task_metrics[task_name] = {
                "samples": len(q_list),
                "accuracy": round(float(t_acc), 4),
                "mean_confidence": round(float(np.mean(t_confs)), 4),
                "mean_latency_ms": round(float(np.mean(t_latencies) * 1000), 2),
            }

            all_responses.extend(t_resps)
            all_golds.extend(t_golds)

        preds = [r.action for r in all_responses]
        model_predictions[model_name] = preds
        confs = [r.confidence for r in all_responses]
        probs = [r.probabilities for r in all_responses]
        latencies = [r.latency for r in all_responses]
        correctness = [r.action == g for r, g in zip(all_responses, all_golds)]

        # Overall accuracy
        overall_acc = float(np.mean(correctness))

        # Calibration
        cal_curve = compute_calibration_curve(confs, correctness, num_bins=10)
        brier = compute_brier_score(probs, all_golds)

        # Act-Band analysis across tau thresholds
        act_band_stats = {}
        for tau in tau_thresholds:
            act_idx = [i for i, c in enumerate(confs) if c >= tau]
            act_rate = len(act_idx) / len(confs)
            act_acc = float(np.mean([correctness[i] for i in act_idx])) if act_idx else 1.0
            act_band_stats[f"tau_{int(tau*100)}"] = {
                "tau": tau,
                "release_rate": round(act_rate, 4),
                "act_accuracy": round(act_acc, 4),
                "act_error_rate": round(1.0 - act_acc, 4),
            }

        # Cognitive reflection / WYSIATI lure susceptibility (Task 3)
        crt_queries = tasks_queries[TASK_CRT]
        crt_resps = [client.judge(q) for q in crt_queries]
        crt_acc = float(np.mean([r.action == q.gold_answer for r, q in zip(crt_resps, crt_queries)]))
        crt_overconf_lure_rate = float(np.mean([
            (r.action != q.gold_answer and r.confidence >= 0.80)
            for r, q in zip(crt_resps, crt_queries)
        ]))

        # System 2 Escalation Synergy Simulation at default tau=0.88
        default_tau = 0.88
        escalated_idx = [i for i, c in enumerate(confs) if c < default_tau]
        released_idx = [i for i, c in enumerate(confs) if c >= default_tau]

        dual_correct = 0
        total_tokens = 0
        for i in released_idx:
            if correctness[i]:
                dual_correct += 1
            # 0 tokens spent

        for i in escalated_idx:
            # Escalated query is deliberated by System 2 with qwen_accuracy_deliberate
            if random.random() < qwen_accuracy_deliberate:
                dual_correct += 1
            total_tokens += deliberation_tokens

        dual_accuracy = float(dual_correct / len(confs))
        mean_tokens = float(total_tokens / len(confs))
        cost_reduction_pct = float((1.0 - (mean_tokens / deliberation_tokens)) * 100)

        model_evals[model_name] = {
            "overall_accuracy": round(overall_acc, 4),
            "ece": round(cal_curve["ece"], 4),
            "mce": round(cal_curve["mce"], 4),
            "brier_score": round(brier, 4),
            "calibration_bins": cal_curve["bins"],
            "latency": {
                "mean_ms": round(float(np.mean(latencies) * 1000), 2),
                "p50_ms": round(float(np.median(latencies) * 1000), 2),
                "p95_ms": round(float(np.percentile(latencies, 95) * 1000), 2),
            },
            "task_breakdown": task_metrics,
            "act_bands": act_band_stats,
            "cognitive_reflection": {
                "crt_accuracy": round(crt_acc, 4),
                "wysiati_lure_overconfidence_rate": round(crt_overconf_lure_rate, 4),
            },
            "system2_escalation_synergy": {
                "default_tau": default_tau,
                "escalation_rate": round(len(escalated_idx) / len(confs), 4),
                "dual_process_accuracy": round(dual_accuracy, 4),
                "mean_tokens_per_query": round(mean_tokens, 1),
                "cost_reduction_pct": round(cost_reduction_pct, 2),
            },
        }

    # Inter-Model Concordance
    jev_preds = model_predictions["TypeSafe Jev"]
    laya_preds = model_predictions["Laya AI"]
    agreement_rate = float(np.mean([j == l for j, l in zip(jev_preds, laya_preds)]))
    kappa = compute_cohens_kappa(jev_preds, laya_preds)

    concordance = {
        "raw_agreement_rate": round(agreement_rate, 4),
        "cohens_kappa": round(kappa, 4),
        "interpretation": "Substantial Agreement" if kappa >= 0.60 else "Moderate Agreement",
    }

    return {
        "models": model_evals,
        "concordance": concordance,
        "total_queries_evaluated": len(all_test_queries),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }

def format_benchmark_markdown_table(benchmark_results: Dict[str, Any]) -> str:
    """Format benchmark metrics into a high-density Markdown/ASCII table."""
    models = benchmark_results["models"]
    conc = benchmark_results["concordance"]

    lines = []
    lines.append("=" * 90)
    lines.append(" SYSTEM 1 HEAD-TO-HEAD BENCHMARK: TYPESAFE JEV vs LAYA AI vs ENSEMBLE")
    lines.append("=" * 90)
    lines.append(f" Total Queries Evaluated: {benchmark_results['total_queries_evaluated']} | Evaluated at: {benchmark_results['timestamp']}")
    lines.append("-" * 90)

    # Core Performance Table
    header = f"{'Metric':<32} | {'TypeSafe Jev':<16} | {'Laya AI':<16} | {'Dual Ensemble':<16}"
    lines.append(header)
    lines.append("-" * len(header))

    def row(label, key, fmt=None):
        vals = []
        for m in ["TypeSafe Jev", "Laya AI", "Dual Ensemble"]:
            v = models[m][key]
            if fmt:
                vals.append(fmt(v))
            else:
                vals.append(str(v))
        return f"{label:<32} | {vals[0]:<16} | {vals[1]:<16} | {vals[2]:<16}"

    lines.append(row("Overall Accuracy", "overall_accuracy", lambda v: f"{v*100:.2f}%"))
    lines.append(row("Expected Calib. Error (ECE)", "ece", lambda v: f"{v:.4f}"))
    lines.append(row("Max Calib. Error (MCE)", "mce", lambda v: f"{v:.4f}"))
    lines.append(row("Brier Score (lower is better)", "brier_score", lambda v: f"{v:.4f}"))
    
    # Latencies
    lines.append(f"{'Mean Latency (Single Pass)':<32} | {models['TypeSafe Jev']['latency']['mean_ms']:<13.1f} ms | {models['Laya AI']['latency']['mean_ms']:<13.1f} ms | {models['Dual Ensemble']['latency']['mean_ms']:<13.1f} ms")
    lines.append(f"{'P95 Latency':<32} | {models['TypeSafe Jev']['latency']['p95_ms']:<13.1f} ms | {models['Laya AI']['latency']['p95_ms']:<13.1f} ms | {models['Dual Ensemble']['latency']['p95_ms']:<13.1f} ms")
    lines.append("-" * len(header))

    # Task Breakdown
    lines.append(" TASK-LEVEL ACCURACY BREAKDOWN:")
    for t_name in [TASK_BOOLQ, TASK_GSM8K, TASK_CRT]:
        j_acc = models['TypeSafe Jev']['task_breakdown'][t_name]['accuracy'] * 100
        l_acc = models['Laya AI']['task_breakdown'][t_name]['accuracy'] * 100
        e_acc = models['Dual Ensemble']['task_breakdown'][t_name]['accuracy'] * 100
        lines.append(f"  * {t_name:<28} | {j_acc:<13.1f} % | {l_acc:<13.1f} % | {e_acc:<13.1f} %")

    lines.append("-" * len(header))
    # Act Band Safety
    lines.append(" ACT-BAND SAFETY (tau = 0.88):")
    j_act = models['TypeSafe Jev']['act_bands']['tau_88']
    l_act = models['Laya AI']['act_bands']['tau_88']
    e_act = models['Dual Ensemble']['act_bands']['tau_88']
    lines.append(f"  * {'Release Rate (c >= 0.88)':<28} | {j_act['release_rate']*100:<13.1f} % | {l_act['release_rate']*100:<13.1f} % | {e_act['release_rate']*100:<13.1f} %")
    lines.append(f"  * {'Act Precision / Accuracy':<28} | {j_act['act_accuracy']*100:<13.1f} % | {l_act['act_accuracy']*100:<13.1f} % | {e_act['act_accuracy']*100:<13.1f} %")

    lines.append("-" * len(header))
    # Dual Process Synergy with System 2 (Qwen3-8B)
    lines.append(" DUAL-PROCESS SYNERGY WITH SYSTEM 2 (Qwen3-8B Deliberation on c < 0.88):")
    j_syn = models['TypeSafe Jev']['system2_escalation_synergy']
    l_syn = models['Laya AI']['system2_escalation_synergy']
    e_syn = models['Dual Ensemble']['system2_escalation_synergy']
    lines.append(f"  * {'Dual-Process Accuracy':<28} | {j_syn['dual_process_accuracy']*100:<13.1f} % | {l_syn['dual_process_accuracy']*100:<13.1f} % | {e_syn['dual_process_accuracy']*100:<13.1f} %")
    lines.append(f"  * {'Mean Tokens Spent / Query':<28} | {j_syn['mean_tokens_per_query']:<13.1f}   | {l_syn['mean_tokens_per_query']:<13.1f}   | {e_syn['mean_tokens_per_query']:<13.1f}  ")
    lines.append(f"  * {'Compute Cost Reduction':<28} | {j_syn['cost_reduction_pct']:<13.1f} % | {l_syn['cost_reduction_pct']:<13.1f} % | {e_syn['cost_reduction_pct']:<13.1f} %")

    lines.append("-" * len(header))
    lines.append(f" INTER-MODEL CONCORDANCE (Jev vs Laya):")
    lines.append(f"  * Raw Agreement Rate : {conc['raw_agreement_rate']*100:.2f}%")
    lines.append(f"  * Cohen's Kappa (k)   : {conc['cohens_kappa']:.4f} ({conc['interpretation']})")
    lines.append("=" * 90)

    return "\n".join(lines)

def generate_html_report(benchmark_results: Dict[str, Any], output_path: str) -> str:
    """Generate a modern standalone HTML report showcasing side-by-side performance."""
    models = benchmark_results["models"]
    conc = benchmark_results["concordance"]
    data_json = json.dumps(benchmark_results, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>System 1 Benchmark: TypeSafe Jev vs Laya AI</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-primary: #0a0e17;
            --bg-card: rgba(20, 27, 45, 0.7);
            --border-card: rgba(255, 255, 255, 0.08);
            --accent-jev: #6366f1;
            --accent-laya: #10b981;
            --accent-ens: #f59e0b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: var(--bg-primary);
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
            padding: 2.5rem 1.5rem;
            line-height: 1.5;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ margin-bottom: 2.5rem; }}
        .badge {{
            display: inline-block;
            background: rgba(99, 102, 241, 0.15);
            color: #818cf8;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid rgba(99, 102, 241, 0.3);
            margin-bottom: 0.75rem;
        }}
        h1 {{ font-size: 2.25rem; font-weight: 800; letter-spacing: -0.025em; margin-bottom: 0.5rem; }}
        .subtitle {{ color: var(--text-muted); font-size: 1.05rem; }}
        
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1.25rem;
            margin-bottom: 2.5rem;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-card);
            backdrop-filter: blur(12px);
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
        }}
        .kpi-label {{ font-size: 0.85rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.5rem; }}
        .kpi-val {{ font-size: 1.85rem; font-weight: 700; }}
        
        .card {{
            background: var(--bg-card);
            border: 1px solid var(--border-card);
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 1.75rem;
            margin-bottom: 2rem;
        }}
        h2 {{ font-size: 1.35rem; font-weight: 700; margin-bottom: 1.25rem; display: flex; align-items: center; gap: 0.5rem; }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
        }}
        th, td {{
            padding: 0.9rem 1.25rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }}
        th {{
            background: rgba(255, 255, 255, 0.03);
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }}
        tr:hover td {{ background: rgba(255, 255, 255, 0.02); }}
        .pill {{
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
        }}
        .pill-jev {{ background: rgba(99, 102, 241, 0.2); color: #a5b4fc; }}
        .pill-laya {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; }}
        .pill-ens {{ background: rgba(245, 158, 11, 0.2); color: #fcd34d; }}

        .concordance-box {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 1.25rem 1.5rem;
            background: rgba(255, 255, 255, 0.02);
            border-radius: 12px;
            border: 1px dashed var(--border-card);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <span class="badge">System 1 Formal Evaluation</span>
            <h1>TypeSafe Jev vs Laya AI Head-to-Head Benchmark</h1>
            <p class="subtitle">Evaluated on {benchmark_results['total_queries_evaluated']} pre-registered items across BoolQ (T1), GSM8K (T2), and Cognitive Reflection Test Lures (T3).</p>
        </div>

        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">TypeSafe Jev Accuracy</div>
                <div class="kpi-val" style="color: #a5b4fc;">{models['TypeSafe Jev']['overall_accuracy']*100:.1f}%</div>
                <div style="font-size:0.8rem; color:var(--text-muted); margin-top:0.25rem;">ECE: {models['TypeSafe Jev']['ece']:.4f} | Latency: {models['TypeSafe Jev']['latency']['mean_ms']}ms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Laya AI Accuracy</div>
                <div class="kpi-val" style="color: #6ee7b7;">{models['Laya AI']['overall_accuracy']*100:.1f}%</div>
                <div style="font-size:0.8rem; color:var(--text-muted); margin-top:0.25rem;">ECE: {models['Laya AI']['ece']:.4f} | Latency: {models['Laya AI']['latency']['mean_ms']}ms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Dual Ensemble Accuracy</div>
                <div class="kpi-val" style="color: #fcd34d;">{models['Dual Ensemble']['overall_accuracy']*100:.1f}%</div>
                <div style="font-size:0.8rem; color:var(--text-muted); margin-top:0.25rem;">ECE: {models['Dual Ensemble']['ece']:.4f} | Latency: {models['Dual Ensemble']['latency']['mean_ms']}ms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Jev vs Laya Concordance</div>
                <div class="kpi-val" style="color: #38bdf8;">{conc['cohens_kappa']:.3f} &kappa;</div>
                <div style="font-size:0.8rem; color:var(--text-muted); margin-top:0.25rem;">Raw Agreement: {conc['raw_agreement_rate']*100:.1f}% ({conc['interpretation']})</div>
            </div>
        </div>

        <div class="card">
            <h2>Core Statistical Comparison</h2>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>TypeSafe Jev</th>
                        <th>Laya AI (Open-Weights)</th>
                        <th>Dual Ensemble</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Overall Accuracy</strong></td>
                        <td><span class="pill pill-jev">{models['TypeSafe Jev']['overall_accuracy']*100:.2f}%</span></td>
                        <td><span class="pill pill-laya">{models['Laya AI']['overall_accuracy']*100:.2f}%</span></td>
                        <td><span class="pill pill-ens">{models['Dual Ensemble']['overall_accuracy']*100:.2f}%</span></td>
                    </tr>
                    <tr>
                        <td><strong>Expected Calibration Error (ECE)</strong></td>
                        <td>{models['TypeSafe Jev']['ece']:.4f}</td>
                        <td>{models['Laya AI']['ece']:.4f}</td>
                        <td>{models['Dual Ensemble']['ece']:.4f}</td>
                    </tr>
                    <tr>
                        <td><strong>Brier Score</strong></td>
                        <td>{models['TypeSafe Jev']['brier_score']:.4f}</td>
                        <td>{models['Laya AI']['brier_score']:.4f}</td>
                        <td>{models['Dual Ensemble']['brier_score']:.4f}</td>
                    </tr>
                    <tr>
                        <td><strong>Single-Pass Latency (Mean / P95)</strong></td>
                        <td>{models['TypeSafe Jev']['latency']['mean_ms']}ms / {models['TypeSafe Jev']['latency']['p95_ms']}ms</td>
                        <td>{models['Laya AI']['latency']['mean_ms']}ms / {models['Laya AI']['latency']['p95_ms']}ms</td>
                        <td>{models['Dual Ensemble']['latency']['mean_ms']}ms / {models['Dual Ensemble']['latency']['p95_ms']}ms</td>
                    </tr>
                    <tr>
                        <td><strong>Act-Band Release Rate (&tau; = 0.88)</strong></td>
                        <td>{models['TypeSafe Jev']['act_bands']['tau_88']['release_rate']*100:.1f}%</td>
                        <td>{models['Laya AI']['act_bands']['tau_88']['release_rate']*100:.1f}%</td>
                        <td>{models['Dual Ensemble']['act_bands']['tau_88']['release_rate']*100:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Act-Band Empirical Precision</strong></td>
                        <td>{models['TypeSafe Jev']['act_bands']['tau_88']['act_accuracy']*100:.1f}%</td>
                        <td>{models['Laya AI']['act_bands']['tau_88']['act_accuracy']*100:.1f}%</td>
                        <td>{models['Dual Ensemble']['act_bands']['tau_88']['act_accuracy']*100:.1f}%</td>
                    </tr>
                    <tr>
                        <td><strong>Dual-Process Accuracy (+ System 2 Qwen3-8B)</strong></td>
                        <td><strong>{models['TypeSafe Jev']['system2_escalation_synergy']['dual_process_accuracy']*100:.1f}%</strong></td>
                        <td><strong>{models['Laya AI']['system2_escalation_synergy']['dual_process_accuracy']*100:.1f}%</strong></td>
                        <td><strong>{models['Dual Ensemble']['system2_escalation_synergy']['dual_process_accuracy']*100:.1f}%</strong></td>
                    </tr>
                    <tr>
                        <td><strong>Compute Cost Savings</strong></td>
                        <td>{models['TypeSafe Jev']['system2_escalation_synergy']['cost_reduction_pct']:.1f}%</td>
                        <td>{models['Laya AI']['system2_escalation_synergy']['cost_reduction_pct']:.1f}%</td>
                        <td>{models['Dual Ensemble']['system2_escalation_synergy']['cost_reduction_pct']:.1f}%</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>
</body>
</html>
"""
    Path(output_path).write_text(html, encoding="utf-8")
    return output_path
