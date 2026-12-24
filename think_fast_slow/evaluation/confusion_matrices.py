"""
Section 8.4 & Table 13 Confusion-Matrix Evaluation (Zhang & Lee, ASSE 2026, updated 19-23 Dec 2026).

Cross-tabulates the local call log with ZERO extra model calls across four matrices:
1. Agreement (K x K, label-free): a1 vs a2, off-diagonal M_Z, raw agreement, and Cohen's kappa.
2. Accuracy by Class (K x K + optional 'hold' row): model/policy vs gold y, per-class recall/precision,
   and exact cell-by-cell expected loss against loss matrix L (Prop. 5.9 / H7).
3. Who Is Right (Table 13b, 2 x 2 on deliberated queries): S1 right/wrong vs S2 right/wrong
   (both_right, broken, fixed, both_wrong split into agree/disagree for K > 2), verifying G(Z) = fixed - broken.
4. Routing (Table 13a, 3 x 2): controller decision (ACT, DELIBERATE, GIVE_UP) vs S1 right/wrong,
   giving act-band error (H1), WYSIATI confident errors, and error-detection recall (H8).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from ..core.constants import DEFAULT_BETA, DEFAULT_EPSILON, DEFAULT_GAMMA, DEFAULT_R
from ..core.types import DecisionBand
from ..metacognition.effort_allocation import compute_closed_form_budget


def _cohens_kappa(a_list: Sequence[str], b_list: Sequence[str]) -> float:
    n = len(a_list)
    if n == 0 or n != len(b_list):
        return 0.0
    p_o = sum(1 for a, b in zip(a_list, b_list) if a == b) / n
    labels = sorted(set(a_list).union(set(b_list)))
    p_e = 0.0
    for lbl in labels:
        p_a = sum(1 for a in a_list if a == lbl) / n
        p_b = sum(1 for b in b_list if b == lbl) / n
        p_e += p_a * p_b
    if p_e >= 1.0:
        return 1.0
    return float((p_o - p_e) / (1.0 - p_e))


def compute_agreement_matrix(
    a1_list: Sequence[str],
    a2_list: Sequence[str],
    options: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Matrix 1 (Sec. 8.4): Label-free K x K Agreement Matrix between a1 and a2.
    Off-diagonal mass is M_Z (Corollary 5.2); reports raw agreement and Cohen's kappa.
    """
    n = len(a1_list)
    labels = list(options) if options else sorted(set(a1_list).union(set(a2_list)))
    counts: Dict[str, Dict[str, int]] = {r: {c: 0 for c in labels} for r in labels}

    disagreements = 0
    for a1, a2 in zip(a1_list, a2_list):
        if a1 not in counts:
            counts[a1] = {c: 0 for c in labels}
        if a2 not in counts[a1]:
            counts[a1][a2] = 0
        counts[a1][a2] += 1
        if a1 != a2:
            disagreements += 1

    off_diag_mass = (disagreements / n) if n > 0 else 0.0
    raw_agreement = 1.0 - off_diag_mass
    kappa = _cohens_kappa(a1_list, a2_list)

    return {
        "n": n,
        "labels": labels,
        "matrix": counts,
        "disagreement_count": disagreements,
        "off_diagonal_mass_M": round(off_diag_mass, 6),
        "raw_agreement": round(raw_agreement, 6),
        "cohens_kappa": round(kappa, 6),
    }


def compute_accuracy_by_class_matrix(
    pred_list: Sequence[str],
    gold_list: Sequence[str],
    options: Optional[Sequence[str]] = None,
    loss_matrix: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Matrix 2 (Sec. 8.4): Accuracy by Class (K x K + optional 'hold' row).
    Computes classwise precision/recall and cell-by-cell expected loss against L.
    """
    n = len(gold_list)
    gold_labels = list(options) if options else sorted(set(gold_list))
    pred_labels = list(gold_labels)
    for p in pred_list:
        if p not in pred_labels:
            pred_labels.append(p)

    counts: Dict[str, Dict[str, int]] = {p: {g: 0 for g in gold_labels} for p in pred_labels}
    for p, g in zip(pred_list, gold_list):
        if g not in counts[p]:
            counts[p][g] = 0
        counts[p][g] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    correct = 0
    for g in gold_labels:
        tp = counts.get(g, {}).get(g, 0)
        correct += tp
        total_gold = sum(counts[p].get(g, 0) for p in pred_labels)
        total_pred = sum(counts.get(g, {}).values())
        recall = (tp / total_gold) if total_gold > 0 else 0.0
        precision = (tp / total_pred) if total_pred > 0 else 0.0
        per_class[g] = {
            "support": total_gold,
            "predicted": total_pred,
            "tp": tp,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
        }

    expected_loss = None
    if loss_matrix is not None and n > 0:
        total_loss = 0.0
        for p, g in zip(pred_list, gold_list):
            if p in loss_matrix and g in loss_matrix[p]:
                total_loss += float(loss_matrix[p][g])
            else:
                total_loss += 0.0 if p == g else 1.0
        expected_loss = round(total_loss / n, 6)

    return {
        "n": n,
        "pred_labels": pred_labels,
        "gold_labels": gold_labels,
        "matrix": counts,
        "overall_accuracy": round((correct / n) if n > 0 else 0.0, 6),
        "per_class": per_class,
        "expected_loss": expected_loss,
    }


def compute_who_is_right_matrix(
    a1_list: Sequence[str],
    a2_list: Sequence[str],
    gold_list: Sequence[str],
    total_queries: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Matrix 3 (Sec. 8.4 & Table 13b): 2 x 2 Who-Is-Right cross-tabulation on deliberated queries.
    For K > 2, splits the both_wrong cell into both_wrong_agree and both_wrong_disagree.
    Verifies G(Z) = fixed_share - broken_share (for K = 2) and exact Prop. 5.1 identity.
    """
    n_delib = len(gold_list)
    denom = total_queries if (total_queries is not None and total_queries > 0) else max(n_delib, 1)

    both_right = 0
    broken = 0          # S1 right, S2 wrong
    fixed = 0           # S1 wrong, S2 right
    both_wrong_agree = 0
    both_wrong_disagree = 0

    for a1, a2, y in zip(a1_list, a2_list, gold_list):
        r1 = (a1 == y)
        r2 = (a2 == y)
        if r1 and r2:
            both_right += 1
        elif r1 and not r2:
            broken += 1
        elif not r1 and r2:
            fixed += 1
        else:
            if a1 == a2:
                both_wrong_agree += 1
            else:
                both_wrong_disagree += 1

    both_wrong = both_wrong_agree + both_wrong_disagree
    disagree_count = broken + fixed + both_wrong_disagree
    m_z = disagree_count / denom
    w1 = (broken / disagree_count) if disagree_count > 0 else 0.0
    w2 = (fixed / disagree_count) if disagree_count > 0 else 0.0
    g_z_direct = (fixed - broken) / denom
    g_z_identity = m_z * (w2 - w1)

    return {
        "n_deliberated": n_delib,
        "total_queries": denom,
        "counts": {
            "both_right": both_right,
            "broken": broken,
            "fixed": fixed,
            "both_wrong": both_wrong,
            "both_wrong_agree": both_wrong_agree,
            "both_wrong_disagree": both_wrong_disagree,
        },
        "shares_of_all": {
            "both_right": round(both_right / denom, 4),
            "broken": round(broken / denom, 4),
            "fixed": round(fixed / denom, 4),
            "both_wrong": round(both_wrong / denom, 4),
            "s1_right_total": round((both_right + broken) / denom, 4),
            "s1_wrong_total": round((fixed + both_wrong) / denom, 4),
        },
        "M_Z": round(m_z, 6),
        "W1": round(w1, 6),
        "W2": round(w2, 6),
        "G_Z_fixed_minus_broken": round(g_z_direct, 6),
        "G_Z_identity": round(g_z_identity, 6),
        "identity_diff": abs(g_z_direct - g_z_identity),
    }


def compute_routing_matrix(
    bands: Sequence[str],
    s1_actions: Sequence[str],
    gold_list: Sequence[str],
) -> Dict[str, Any]:
    """
    Matrix 4 (Sec. 8.4 & Table 13a): 3 x 2 Routing Matrix (ACT / DELIBERATE / GIVE_UP vs S1 right/wrong).
    Yields act-band error rate (H1), WYSIATI confident errors, and error-detection recall (H8).
    """
    n = len(gold_list)
    rows = {
        "ACT": {"s1_right": 0, "s1_wrong": 0, "total": 0},
        "DELIBERATE": {"s1_right": 0, "s1_wrong": 0, "total": 0},
        "GIVE_UP": {"s1_right": 0, "s1_wrong": 0, "total": 0},
    }

    for band_raw, a1, y in zip(bands, s1_actions, gold_list):
        band = band_raw.value if isinstance(band_raw, DecisionBand) else str(band_raw).upper()
        if band not in rows:
            band = "DELIBERATE"
        if a1 == y:
            rows[band]["s1_right"] += 1
        else:
            rows[band]["s1_wrong"] += 1
        rows[band]["total"] += 1

    act_total = rows["ACT"]["total"]
    act_errors = rows["ACT"]["s1_wrong"]
    act_band_error_rate = (act_errors / act_total) if act_total > 0 else 0.0

    total_s1_errors = sum(r["s1_wrong"] for r in rows.values())
    delib_s1_errors = rows["DELIBERATE"]["s1_wrong"]
    error_detection_recall = (delib_s1_errors / total_s1_errors) if total_s1_errors > 0 else 0.0

    shares = {
        band: {
            "s1_right": round(r["s1_right"] / n, 4) if n > 0 else 0.0,
            "s1_wrong": round(r["s1_wrong"] / n, 4) if n > 0 else 0.0,
            "total": round(r["total"] / n, 4) if n > 0 else 0.0,
        }
        for band, r in rows.items()
    }

    return {
        "n": n,
        "counts": rows,
        "shares": shares,
        "act_band_error_rate": round(act_band_error_rate, 6),
        "wysiati_confident_errors": act_errors,
        "error_detection_recall": round(error_detection_recall, 6),
    }


def compute_all_confusion_matrices(
    call_log: Sequence[Dict[str, Any]],
    options: Optional[Sequence[str]] = None,
    loss_matrix: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Compute all four Sec. 8.4 confusion matrices directly from the local call log
    with ZERO extra model calls.
    """
    delib_entries = [e for e in call_log if e.get("b") is not None]
    labelled = [e for e in call_log if e.get("gold_answer") is not None]
    labelled_delib = [e for e in delib_entries if e.get("gold_answer") is not None]

    # 1. Agreement (label-free, on all entries where both a1 and b exist)
    agreement = compute_agreement_matrix(
        [e["a1"] for e in delib_entries],
        [e["b"] for e in delib_entries],
        options=options,
    )

    # 2. Accuracy by class (policy final_action vs gold)
    accuracy_by_class = compute_accuracy_by_class_matrix(
        [e["final_action"] for e in labelled],
        [e["gold_answer"] for e in labelled],
        options=options,
        loss_matrix=loss_matrix,
    )

    # 3. Who is right (Table 13b, on deliberated labelled queries)
    who_is_right = compute_who_is_right_matrix(
        [e["a1"] for e in labelled_delib],
        [e["b"] for e in labelled_delib],
        [e["gold_answer"] for e in labelled_delib],
        total_queries=len(labelled) if labelled else None,
    )

    # 4. Routing (Table 13a, ACT/DELIBERATE/GIVE_UP vs S1 right/wrong)
    routing = compute_routing_matrix(
        [e["band"] for e in labelled],
        [e["a1"] for e in labelled],
        [e["gold_answer"] for e in labelled],
    )

    return {
        "total_log_entries": len(call_log),
        "labelled_entries": len(labelled),
        "deliberated_entries": len(delib_entries),
        "agreement": agreement,
        "accuracy_by_class": accuracy_by_class,
        "who_is_right": who_is_right,
        "routing": routing,
    }


def replicate_table_13(
    n_samples: int = 20000,
    lambda_beta: float = 0.01,
    r: float = DEFAULT_R,
    gamma: float = DEFAULT_GAMMA,
    beta: int = DEFAULT_BETA,
    eps_g: float = DEFAULT_EPSILON,
) -> Dict[str, Any]:
    """
    Replicate Table 13(a) & 13(b) of Zhang & Lee (ASSE 2026, Sec. 8.4):
    Worked example binary triage service at lambda*beta = 0.01 with c = 0.5 + 0.5 * Beta(3, 1).
    """
    rng = np.random.default_rng(42)
    u = rng.beta(3.0, 1.0, size=n_samples)
    c_vals = 0.5 + 0.5 * u

    bands: List[str] = []
    s1_actions: List[str] = []
    gold_list: List[str] = []
    delib_a1: List[str] = []
    delib_a2: List[str] = []
    delib_gold: List[str] = []

    for c in c_vals:
        gold = "Yes"
        s1_correct = rng.random() < c
        a1 = "Yes" if s1_correct else "No"

        b_star = compute_closed_form_budget(float(c), r=r, gamma=gamma, lambda_beta=lambda_beta, beta=beta)
        if b_star == 0:
            if (1.0 - c) <= eps_g:
                bands.append("ACT")
            else:
                bands.append("GIVE_UP")
        else:
            d = 2.0 * (1.0 - c)
            h_b = 1.0 - math.exp(-b_star / beta)
            p_decisive = (1.0 - (d ** gamma)) * h_b
            post_err = (1.0 - c) * (1.0 - p_decisive) + r * c * p_decisive
            if post_err > eps_g:
                bands.append("GIVE_UP")
            else:
                bands.append("DELIBERATE")
                # Simulate System 2 under Prop. 5.6 error model
                if s1_correct:
                    s2_breaks = rng.random() < (r * p_decisive)
                    a2 = "No" if s2_breaks else "Yes"
                else:
                    s2_fixes = rng.random() < p_decisive
                    a2 = "Yes" if s2_fixes else "No"
                delib_a1.append(a1)
                delib_a2.append(a2)
                delib_gold.append(gold)

        s1_actions.append(a1)
        gold_list.append(gold)

    routing = compute_routing_matrix(bands, s1_actions, gold_list)
    who_is_right = compute_who_is_right_matrix(delib_a1, delib_a2, delib_gold, total_queries=n_samples)

    return {
        "n_samples": n_samples,
        "lambda_beta": lambda_beta,
        "table_13a_routing": routing,
        "table_13b_who_is_right": who_is_right,
    }
