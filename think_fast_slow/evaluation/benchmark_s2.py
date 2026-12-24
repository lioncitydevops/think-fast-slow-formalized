"""
System 2 & Conflict Gating Optimality Benchmark:
Evaluates whether standalone Qwen3-8B is optimal versus:
1. Jev + Qwen3-8B (P3 Qwen B=0 Probe) [Baseline]
2. Laya AI + Qwen3-8B (P3 Qwen B=0 Probe)
3. Ensemble (Jev+Laya 0-Token Conflict Gate) + Qwen3-8B
4. Optimal Tiered Architecture: Ensemble (Jev+Laya Conflict Gate) + Tiered S2 (Qwen3-8B + Frontier 32B)
"""

import time
import random
import numpy as np
from typing import Dict, List, Any

from ..core.types import Query, DecisionBand
from ..core.constants import TASK_BOOLQ, TASK_GSM8K, TASK_CRT
from ..system1 import JevClient, LayaClient, EnsembleSystem1Client
from ..system2 import QwenClient, TieredSystem2Client
from ..patterns import (
    create_p3_probe,
    create_p6_s1_conflict_tiered,
    DualProcessController,
)
from .datasets import generate_benchmark_datasets


def run_system2_optimality_benchmark(
    samples_per_task: int = 40,
    use_mock: bool = True,
    tau: float = 0.88,
) -> Dict[str, Any]:
    random.seed(42)
    np.random.seed(42)

    datasets = generate_benchmark_datasets()
    tasks_queries: Dict[str, List[Query]] = {}
    all_queries: List[Query] = []
    for task_name, (_, test_split) in datasets.items():
        sub = test_split[:samples_per_task]
        tasks_queries[task_name] = sub
        all_queries.extend(sub)

    jev = JevClient(use_mock=use_mock, fallback_to_mock=True)
    laya = LayaClient(use_mock=use_mock, fallback_to_mock=True)
    ens = EnsembleSystem1Client(jev_client=jev, laya_client=laya, use_mock=use_mock)

    qwen_8b = QwenClient(use_mock=use_mock)
    tiered_s2 = TieredSystem2Client(local_client=qwen_8b, use_mock=use_mock, tier_threshold=1200)

    architectures = {
        "1. Jev + Qwen3-8B (P3 Probe)": create_p3_probe(system1=jev, qwen=qwen_8b, tau=tau),
        "2. Laya AI + Qwen3-8B (P3 Probe)": create_p3_probe(system1=laya, qwen=qwen_8b, tau=tau),
        "3. Ensemble Conflict Gate + Qwen3-8B": DualProcessController(
            system1_client=ens,
            qwen_client=qwen_8b,
            tau=tau,
            probe=False,
            s1_conflict_gate=True,
            verify=True,
        ),
        "4. Ensemble Conflict Gate + Tiered S2 (8B + Frontier 32B)": create_p6_s1_conflict_tiered(
            system1=ens,
            qwen=tiered_s2,
            tau=tau,
            verify=True,
            use_mock=use_mock,
        ),
    }

    arch_results: Dict[str, Any] = {}

    for arch_name, controller in architectures.items():
        random.seed(42)
        np.random.seed(42)

        task_acc: Dict[str, float] = {}
        all_res = []
        overthinking_flips = 0
        s1_correct_escalated = 0
        s1_wrong_escalated = 0
        s2_rescues = 0
        tier1_calls = 0
        tier2_calls = 0

        q_idx = 0
        for task_name, q_list in tasks_queries.items():
            t_res = []
            for q in q_list:
                # Paired item-level seed so LangGraph internal UUID/checkpoint draws
                # do not desynchronize statistical comparisons across architectures.
                random.seed(1000 + q_idx)
                np.random.seed(1000 + q_idx)
                t_res.append(controller.execute(q))
                q_idx += 1
            t_correct = sum(1 for r, q in zip(t_res, q_list) if r.action == q.gold_answer)
            task_acc[task_name] = round(t_correct / len(q_list), 4)

            for r, q in zip(t_res, q_list):
                all_res.append((r, q))
                s1_ok = (r.system1.action == q.gold_answer)
                final_ok = (r.action == q.gold_answer)
                if r.band == DecisionBand.DELIBERATE:
                    if r.qwen and "tier2_frontier" in (r.qwen.mode or ""):
                        tier2_calls += 1
                    elif r.qwen:
                        tier1_calls += 1

                    if s1_ok:
                        s1_correct_escalated += 1
                        if not final_ok:
                            overthinking_flips += 1
                    else:
                        s1_wrong_escalated += 1
                        if final_ok:
                            s2_rescues += 1

        overall_acc = sum(1 for r, q in all_res if r.action == q.gold_answer) / len(all_res)
        mean_tokens = float(np.mean([r.tokens_spent for r, _ in all_res]))
        act_rate = sum(1 for r, _ in all_res if r.band == DecisionBand.ACT) / len(all_res)
        delib_rate = sum(1 for r, _ in all_res if r.band == DecisionBand.DELIBERATE) / len(all_res)

        # Simulated realistic pipeline latency (ms):
        # P3 Qwen B=0 probe adds ~8,650ms on every query; S1 Conflict Gate adds 0ms beyond S1 pass!
        uses_qwen_probe = controller.probe
        sim_latencies_ms = []
        for r, _ in all_res:
            s1_ms = r.system1.latency * 1000.0
            probe_ms = 8650.0 if uses_qwen_probe else 0.0
            delib_ms = (r.qwen.latency * 1000.0) if (r.qwen and r.band == DecisionBand.DELIBERATE) else 0.0
            sim_latencies_ms.append(s1_ms + probe_ms + delib_ms)

        overthink_rate = (overthinking_flips / s1_correct_escalated) if s1_correct_escalated > 0 else 0.0
        rescue_rate = (s2_rescues / s1_wrong_escalated) if s1_wrong_escalated > 0 else 0.0

        # Net EVC Utility: Accuracy - lambda * mean_tokens (with lambda = 0.01 / 1024)
        lam = 0.01 / 1024.0
        evc_net_utility = overall_acc - (lam * mean_tokens)

        arch_results[arch_name] = {
            "overall_accuracy": round(overall_acc, 4),
            "task_accuracy": task_acc,
            "mean_tokens": round(mean_tokens, 1),
            "act_rate": round(act_rate, 4),
            "deliberate_rate": round(delib_rate, 4),
            "overthinking_rate_r": round(overthink_rate, 4),
            "s2_rescue_rate_W2": round(rescue_rate, 4),
            "mean_pipeline_latency_ms": round(float(np.mean(sim_latencies_ms)), 1),
            "tier1_8b_calls": tier1_calls,
            "tier2_frontier_calls": tier2_calls,
            "evc_net_utility": round(evc_net_utility, 4),
        }

    return {
        "architectures": arch_results,
        "total_queries": len(all_queries),
        "tau": tau,
    }


def format_s2_benchmark_table(res: Dict[str, Any]) -> str:
    archs = res["architectures"]
    lines = []
    lines.append("=" * 112)
    lines.append(" SYSTEM 2 & CONFLICT GATING OPTIMALITY BENCHMARK (N = {} QUERIES)".format(res["total_queries"]))
    lines.append("=" * 112)
    header = (
        f"{'Architecture':<54} | {'Overall':<8} | {'BoolQ':<7} | {'GSM8K':<7} | {'CRT':<7} | {'Overthink':<9} | {'Tokens':<7} | {'Latency':<9}"
    )
    lines.append(header)
    lines.append("-" * 112)
    for name, d in archs.items():
        t_b = d["task_accuracy"][TASK_BOOLQ] * 100
        t_g = d["task_accuracy"][TASK_GSM8K] * 100
        t_c = d["task_accuracy"][TASK_CRT] * 100
        lines.append(
            f"{name:<54} | {d['overall_accuracy']*100:>6.2f}% | {t_b:>5.1f}% | {t_g:>5.1f}% | {t_c:>5.1f}% | {d['overthinking_rate_r']*100:>7.2f}% | {d['mean_tokens']:>6.1f} | {d['mean_pipeline_latency_ms']:>7.0f}ms"
        )
    lines.append("=" * 112)
    return "\n".join(lines)

