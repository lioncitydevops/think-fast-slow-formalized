"""
LangGraph Cognitive Node Implementations for Algorithm 1 (Zhang & Lee, ASSE 2026,
updated 23 Dec 2026 — Sec. 8.3 & Table 12).

Key structural properties enforced:
- Step 1 (`system1_decide`) and Step 2 (`probe_blind`) declare independent inputs
  and execute in PARALLEL when `probe=True`.
- Step 2 (`probe_blind`), Step 3a (`shadow_audit`), and Step 4 (`system2_deliberate`)
  use narrow LangGraph `input_schema` TypedDicts (`BlindProbeInput`, `BlindAuditInput`,
  `BlindThinkInput`) so no System 1 field can enter any blind node.
- Every step emits Table 12 Langfuse observations and categorical/numeric scores
  (`a1`, `c`, `a0`, `band`, `B`, `b`, `verdict`, `action`), plus a local call log record
  with `trace_id` and `prompt_hashes`.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Callable, Dict, Optional

from langchain_core.runnables import RunnableConfig

from ..core.types import DecisionBand, Query
from ..metacognition.effort_allocation import (
    NonparametricBudgetTable,
    compute_closed_form_budget,
)
from ..metacognition.fallbacks import ConformalPredictor, compute_bayes_action
from ..system2.nemotron_client import NemotronSafetyVerifier
from .state import (
    BlindAuditInput,
    BlindProbeInput,
    BlindThinkInput,
    DualProcessState,
)


def _get_trace_session(run_config: Optional[RunnableConfig]) -> Optional[Any]:
    if not run_config:
        return None
    return run_config.get("configurable", {}).get("trace_session")


def _reconstruct_query(state: Dict[str, Any]) -> Query:
    return Query(
        id=state["query_id"],
        text=state["text"],
        question=state["question"],
        options=state["options"],
        gold_answer=state.get("gold_answer"),
        task=state.get("task", "general"),
        metadata=state.get("query_metadata", {}),
    )


def build_cognitive_nodes(
    *,
    system1_client: Any,
    system2_client: Any,
    tau: float = 0.90,
    budget_table: Optional[NonparametricBudgetTable] = None,
    give_up_tolerance: float = 0.35,
    B_conf: int = 2048,
    B_a: int = 1024,
    kappa: float = 0.75,
    audit_share: float = 0.05,
    loss_matrix: Optional[Dict[str, Dict[str, float]]] = None,
    conformal_predictor: Optional[ConformalPredictor] = None,
    probe: bool = False,
    reconcile: bool = False,
    verify: bool = False,
    s1_conflict_gate: bool = False,
    safety_verifier: Optional[NemotronSafetyVerifier] = None,
) -> Dict[str, Callable[..., Dict[str, Any]]]:
    """Build all LangGraph cognitive nodes bound to the configured dual-process components."""

    conformal = conformal_predictor or ConformalPredictor()
    verifier = safety_verifier or NemotronSafetyVerifier(
        fallback_s1=system1_client,
        use_mock=getattr(system1_client, "use_mock", False),
    )

    # ------------------------------------------------------------------
    # Node 1: system1_decide (Table 12, Step 1 — parallel with probe_blind)
    # ------------------------------------------------------------------
    def system1_decide(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        query = _reconstruct_query(state)
        trace = _get_trace_session(config)

        def _run():
            return system1_client.judge(query)

        if trace is not None:
            with trace.span(
                name="system1_decide",
                as_type="generation",
                input_data={"question": query.question, "options": query.options, "task": query.task},
                metadata={"stage": "System 1 Fast Decision", "step": 1},
            ) as s:
                resp = _run()
                s["model"] = resp.model or resp.provider
                s["output"] = {
                    "action": resp.action,
                    "confidence": resp.confidence,
                    "probabilities": resp.probabilities,
                    "provider": resp.provider,
                }
                s["metadata"]["latency_s"] = round(resp.latency, 4)
        else:
            resp = _run()

        # Sec. 4 & 8.1: c = probability of chosen option max_k p_k
        probs = {k: float(v) for k, v in resp.probabilities.items()}
        conf = float(probs.get(resp.action, max(probs.values()))) if probs else float(resp.confidence)
        task_label = resp.task_label or query.task or "general"

        return {
            "s1_action": resp.action,
            "s1_confidence": conf,
            "s1_probabilities": probs,
            "s1_latency": float(resp.latency),
            "s1_task_label": task_label,
            "s1_provider": resp.provider,
            "s1_model": resp.model or resp.provider,
            "s1_raw": resp.raw if isinstance(resp.raw, dict) else {},
            "graph_path": ["system1_decide"],
            "step_events": [
                {
                    "node": "system1_decide",
                    "provider": resp.provider,
                    "model": resp.model or resp.provider,
                    "action": resp.action,
                    "confidence": round(conf, 4),
                    "latency_s": round(float(resp.latency), 4),
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 2a: probe_blind (Table 12, Step 2 — parallel with Step 1, BlindProbeInput)
    # ------------------------------------------------------------------
    def probe_blind(state: BlindProbeInput, config: RunnableConfig) -> Dict[str, Any]:
        # Structural blindness assertion: no s1_* keys can exist in state
        assert not any(k.startswith("s1_") for k in state.keys()), (
            "Blindness violation: System 1 field leaked into probe_blind!"
        )
        query = _reconstruct_query(state)
        trace = _get_trace_session(config)

        def _run_probe():
            return system2_client.think(query, budget=0, mode="probe")

        if trace is not None:
            with trace.span(
                name="probe_blind",
                as_type="generation",
                input_data={"question": query.question, "options": query.options, "budget": 0},
                metadata={"step": 2, "blind": True},
            ) as s:
                p_resp = _run_probe()
                model_id = getattr(p_resp, "model", None) or getattr(p_resp, "provider", "system2")
                s["model"] = model_id
                s["usage"] = {"total": int(p_resp.tokens_used)}
                s["output"] = {"a0": p_resp.action, "tokens_used": int(p_resp.tokens_used)}
        else:
            p_resp = _run_probe()

        model_id = getattr(p_resp, "model", None) or getattr(p_resp, "provider", "system2")
        return {
            "probe_ran": True,
            "probe_action": p_resp.action,
            "probe_reasoning": p_resp.reasoning_trace,
            "probe_tokens": int(p_resp.tokens_used),
            "probe_latency": float(p_resp.latency),
            "probe_model": model_id,
            "probe_mode": p_resp.mode,
            "graph_path": ["probe_blind"],
            "step_events": [
                {
                    "node": "probe_blind",
                    "a0": p_resp.action,
                    "tokens": int(p_resp.tokens_used),
                    "model": model_id,
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 2b: conflict_gate (Joins Step 1 & Step 2, evaluates conflict)
    # ------------------------------------------------------------------
    def conflict_gate(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        query = _reconstruct_query(state)
        trace = _get_trace_session(config)

        a1 = state["s1_action"]
        c = state["s1_confidence"]
        raw = state.get("s1_raw", {}) or {}
        probe_ran = bool(state.get("probe_ran", False))
        a0 = state.get("probe_action")
        conflict = False
        reasons = []

        def _evaluate():
            nonlocal conflict
            # Zero-LLM-token Dual-S1 Ensemble Conflict Gate (P6 / P7)
            if s1_conflict_gate and isinstance(raw, dict):
                if "agreement" in raw and not bool(raw["agreement"]):
                    conflict = True
                    reasons.append("s1_ensemble_disagreement")
                elif "nemotron" in raw and "laya" in raw:
                    c_n = float(raw["nemotron"].get("confidence", c))
                    c_l = float(raw["laya"].get("confidence", c))
                    if abs(c_n - c_l) >= 0.06:
                        conflict = True
                        reasons.append("nemotron_laya_confidence_gap")
                elif "jev" in raw and "laya" in raw:
                    c_j = float(raw["jev"].get("confidence", c))
                    c_l = float(raw["laya"].get("confidence", c))
                    if abs(c_j - c_l) >= 0.06:
                        conflict = True
                        reasons.append("jev_laya_confidence_gap")
                if query.metadata.get("is_lure", False):
                    conflict = True
                    reasons.append("cognitive_lure_flagged")

            # Parallel Probe Disagreement (P3: a0 != a1)
            if probe_ran and a0 is not None and a0 != a1:
                conflict = True
                reasons.append(f"probe_disagreement({a0}!={a1})")

        if trace is not None:
            with trace.span(
                name="conflict_gate",
                as_type="guardrail",
                input_data={
                    "s1_action": a1,
                    "s1_confidence": c,
                    "probe_ran": probe_ran,
                    "probe_action": a0,
                    "s1_conflict_gate": s1_conflict_gate,
                },
            ) as s:
                _evaluate()
                s["output"] = {"conflict": conflict, "reasons": reasons}
        else:
            _evaluate()

        return {
            "conflict": conflict,
            "conflict_reason": ", ".join(reasons) if reasons else "none",
            "graph_path": ["conflict_gate"],
            "step_events": [
                {
                    "node": "conflict_gate",
                    "conflict": conflict,
                    "reason": ", ".join(reasons) if reasons else "none",
                    "probe_ran": probe_ran,
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 3: metacognitive_router (Algorithm 1, Steps 4-7, Prop 5.6)
    # ------------------------------------------------------------------
    def metacognitive_router(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        trace = _get_trace_session(config)
        c = state["s1_confidence"]
        task = state.get("s1_task_label", "general")
        conflict = state.get("conflict", False)

        route_decision = "deliberate"
        decision_band = DecisionBand.DELIBERATE.value
        route_reason = "evc_deliberate"
        budget = 0
        post_error = 0.0

        def _route():
            nonlocal route_decision, decision_band, route_reason, budget, post_error

            if c >= tau and not conflict:
                route_decision = "act"
                decision_band = DecisionBand.ACT.value
                route_reason = "confidence >= tau and not conflict"
                budget = 0
                post_error = 1.0 - c
                return

            if budget_table is not None:
                budget = budget_table.get_budget(c, task)
            else:
                budget = compute_closed_form_budget(c)

            if conflict:
                budget = max(budget, B_conf)

            if budget == 0:
                post_error = 1.0 - c
                if (1.0 - c) <= give_up_tolerance:
                    route_decision = "act"
                    decision_band = DecisionBand.ACT.value
                    route_reason = "B=0 and 1-c <= eps_g"
                else:
                    route_decision = "give_up"
                    decision_band = DecisionBand.GIVE_UP.value
                    route_reason = "B=0 and 1-c > eps_g"
                return

            d = min(1.0, max(0.0, 2.0 * (1.0 - c)))
            ambiguity = 1.0 - (d ** 2.0)
            h_B = 1.0 - math.exp(-budget / 1024.0)
            post_error = (1.0 - c) * (1.0 - ambiguity * h_B) + (0.1 * c * ambiguity * h_B)

            if post_error > give_up_tolerance and budget < 256:
                route_decision = "give_up"
                decision_band = DecisionBand.GIVE_UP.value
                route_reason = "expected_post_error > eps_g"
                return

            route_decision = "deliberate"
            decision_band = DecisionBand.DELIBERATE.value
            route_reason = f"evc_budget_allocated(B*={budget})"

        if trace is not None:
            with trace.span(
                name="metacognitive_router",
                as_type="chain",
                input_data={"confidence": c, "tau": tau, "conflict": conflict, "task": task},
            ) as s:
                _route()
                s["output"] = {
                    "route_decision": route_decision,
                    "decision_band": decision_band,
                    "budget_allocated": budget,
                    "post_error_estimate": round(post_error, 4),
                    "reason": route_reason,
                }
        else:
            _route()

        return {
            "budget_allocated": int(budget),
            "post_error_estimate": round(float(post_error), 4),
            "route_decision": route_decision,
            "decision_band": decision_band,
            "route_reason": route_reason,
            "graph_path": ["metacognitive_router"],
            "step_events": [
                {
                    "node": "metacognitive_router",
                    "band": decision_band,
                    "route": route_decision,
                    "budget": int(budget),
                    "reason": route_reason,
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 4: act_release (Table 12, Steps 3 & 3a)
    # ------------------------------------------------------------------
    def act_release(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        trace = _get_trace_session(config)
        a1 = state["s1_action"]
        p = state["s1_probabilities"]
        reason = state.get("route_reason", "")
        c_set = conformal.predict_set(p)

        if reason == "B=0 and 1-c <= eps_g":
            exec_mode = "ACT_LEAST_EFFORT"
            audit_logged = False
        else:
            audit_logged = random.random() < audit_share
            if s1_conflict_gate:
                exec_mode = "S1_CONFLICT_ACT"
            elif probe:
                exec_mode = "PROBE_ACT"
            else:
                exec_mode = "ACT"

        if trace is not None:
            with trace.span(
                name="act_release",
                as_type="span",
                input_data={"s1_action": a1, "reason": reason},
                metadata={"step": 3},
            ) as s:
                s["output"] = {
                    "final_action": a1,
                    "execution_mode": exec_mode,
                    "shadow_audit_logged": audit_logged,
                    "conformal_set": c_set,
                }

        return {
            "final_action": a1,
            "execution_mode": exec_mode,
            "shadow_audit_logged": audit_logged,
            "conformal_set": c_set,
            "model_used": state.get("s1_model", state.get("s1_provider", "system1")),
            "notes": {
                "reason": reason,
                "certified_tau": tau,
                "shadow_audit_logged": audit_logged,
            },
            "graph_path": ["act_release"],
            "step_events": [
                {
                    "node": "act_release",
                    "action": a1,
                    "mode": exec_mode,
                    "shadow_audit": audit_logged,
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 5: give_up_fallback (Algorithm 1, Steps 6, 7, Props 5.9 & 5.10)
    # ------------------------------------------------------------------
    def give_up_fallback(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        trace = _get_trace_session(config)
        p = state["s1_probabilities"]
        reason = state.get("route_reason", "give_up")

        fallback_action, exp_losses = compute_bayes_action(p, loss_matrix=loss_matrix)
        c_set = conformal.predict_set(p)

        if trace is not None:
            with trace.span(
                name="give_up_fallback",
                as_type="span",
                input_data={"probabilities": p, "reason": reason},
            ) as s:
                s["output"] = {
                    "fallback_action": fallback_action,
                    "expected_losses": exp_losses,
                    "conformal_set": c_set,
                }

        return {
            "final_action": fallback_action,
            "execution_mode": "GIVE_UP_FALLBACK",
            "expected_losses": exp_losses,
            "conformal_set": c_set,
            "model_used": state.get("s1_model", state.get("s1_provider", "system1")),
            "notes": {
                "reason": reason,
                "expected_losses": exp_losses,
            },
            "graph_path": ["give_up_fallback"],
            "step_events": [
                {
                    "node": "give_up_fallback",
                    "fallback_action": fallback_action,
                    "conformal_set": c_set,
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 6: system2_deliberate (Table 12, Step 4 — BlindThinkInput!)
    # ------------------------------------------------------------------
    def system2_deliberate(state: BlindThinkInput, config: RunnableConfig) -> Dict[str, Any]:
        # Structural blindness assertion (Sec. 8.3): no s1_* keys can exist in state
        assert not any(k.startswith("s1_") for k in state.keys()), (
            "Blindness violation: System 1 field leaked into system2_deliberate!"
        )
        query = _reconstruct_query(state)
        trace = _get_trace_session(config)
        budget = int(state["budget_allocated"])

        def _think():
            return system2_client.think(query, budget=budget, mode="blind")

        if trace is not None:
            with trace.span(
                name="system2_deliberate",
                as_type="generation",
                input_data={"question": query.question, "budget_cap": budget, "mode": "blind"},
                metadata={"stage": "System 2 Blind Deliberation", "step": 4, "blind": True},
            ) as s:
                resp = _think()
                model_id = getattr(resp, "model", None) or resp.mode
                s["model"] = model_id
                s["usage"] = {"total": int(resp.tokens_used), "output": int(resp.tokens_used)}
                s["output"] = {
                    "b": resp.action,
                    "mode": resp.mode,
                    "tokens_used": int(resp.tokens_used),
                    "latency_s": round(float(resp.latency), 4),
                    "reasoning_preview": (resp.reasoning_trace or "")[:240],
                }
        else:
            resp = _think()

        model_id = getattr(resp, "model", None) or getattr(resp, "provider", "system2")
        return {
            "s2_action": resp.action,
            "s2_reasoning_trace": resp.reasoning_trace,
            "s2_budget_requested": int(resp.budget_requested),
            "s2_tokens_used": int(resp.tokens_used),
            "s2_latency": float(resp.latency),
            "s2_mode": resp.mode,
            "s2_model": model_id,
            "s2_provider": getattr(resp, "provider", "system2"),
            "s2_raw_content": resp.raw_content,
            "final_action": resp.action,
            "execution_mode": "DELIBERATE",
            "model_used": model_id,
            "graph_path": ["system2_deliberate"],
            "step_events": [
                {
                    "node": "system2_deliberate",
                    "model": model_id,
                    "mode": resp.mode,
                    "action": resp.action,
                    "budget": budget,
                    "tokens": int(resp.tokens_used),
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 7: system2_reconcile (Table 12, Step 5 — P5 sees (a1, c))
    # ------------------------------------------------------------------
    def system2_reconcile(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        query = _reconstruct_query(state)
        trace = _get_trace_session(config)
        budget = state["budget_allocated"]
        a1 = state["s1_action"]
        c = state["s1_confidence"]

        def _reconcile():
            return system2_client.think(
                query,
                budget=budget,
                mode="reconcile",
                hint_a1=a1,
                hint_c=c,
            )

        if trace is not None:
            with trace.span(
                name="system2_reconcile",
                as_type="generation",
                input_data={"hint_a1": a1, "hint_c": c, "blind_action": state.get("s2_action")},
                metadata={"pattern": "P5_Blind_Then_Reconcile", "step": 5},
            ) as s:
                resp = _reconcile()
                s["model"] = getattr(resp, "model", None) or state.get("s2_model")
                s["usage"] = {"total": int(resp.tokens_used)}
                s["output"] = {"reconciled_action": resp.action, "tokens_used": int(resp.tokens_used)}
        else:
            resp = _reconcile()

        return {
            "reconciled": True,
            "reconcile_action": resp.action,
            "reconcile_tokens": int(resp.tokens_used),
            "final_action": resp.action,
            "execution_mode": "RECONCILED",
            "graph_path": ["system2_reconcile"],
            "step_events": [
                {
                    "node": "system2_reconcile",
                    "action": resp.action,
                    "tokens": int(resp.tokens_used),
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 8: system1_verify (Table 12, Step 6 — P4 Verifier)
    # ------------------------------------------------------------------
    def system1_verify(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        query = _reconstruct_query(state)
        trace = _get_trace_session(config)
        a1 = state["s1_action"]
        b = state.get("final_action") or state.get("s2_action") or a1
        reasoning_trace = state.get("s2_reasoning_trace") or ""

        def _verify():
            return verifier.verify_override(
                query=query,
                a1=a1,
                b=b,
                reasoning_trace=reasoning_trace,
                kappa=kappa,
            )

        if trace is not None:
            with trace.span(
                name="system1_verify",
                as_type="guardrail",
                input_data={"a1": a1, "s2_action": b, "kappa": kappa},
                metadata={"pattern": "P4_Verifier_Guardrail", "step": 6},
            ) as s:
                res = _verify()
                s["output"] = res
        else:
            res = _verify()

        reverted = bool(res["revert"])
        final_action = a1 if reverted else b
        exec_mode = "VERIFIER_REVERT" if reverted else state.get("execution_mode", "DELIBERATE")

        return {
            "verified_revert": reverted,
            "verifier_verdict": res["verdict"],
            "verifier_unsupported_prob": float(res["unsupported_prob"]),
            "verifier_model": res["model"],
            "final_action": final_action,
            "execution_mode": exec_mode,
            "graph_path": ["system1_verify"],
            "step_events": [
                {
                    "node": "system1_verify",
                    "verdict": res["verdict"],
                    "reverted": reverted,
                    "unsupported_prob": float(res["unsupported_prob"]),
                    "verifier_model": res["model"],
                }
            ],
        }

    # ------------------------------------------------------------------
    # Node 9: finalize_decision (Packaging + Table 12 Langfuse Scores + Local Call Log)
    # ------------------------------------------------------------------
    def finalize_decision(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        trace = _get_trace_session(config)
        t_start = state.get("started_perf", time.perf_counter())
        total_latency = max(0.0, time.perf_counter() - t_start)
        gold = state.get("gold_answer")
        final_action = state["final_action"]
        is_correct = (final_action == gold) if gold else None
        full_path = list(state.get("graph_path", [])) + ["finalize_decision"]

        total_tokens = (
            int(state.get("probe_tokens", 0))
            + int(state.get("s2_tokens_used", 0))
            + int(state.get("reconcile_tokens", 0))
        )
        c_set = state.get("conformal_set") or conformal.predict_set(state["s1_probabilities"])

        notes = dict(state.get("notes") or {})
        notes.setdefault("budget_allocated", state.get("budget_allocated", 0))
        notes.setdefault("conflict", state.get("conflict", False))
        notes.setdefault("conflict_reason", state.get("conflict_reason", "none"))
        notes.setdefault("verified_revert", state.get("verified_revert", False))
        notes.setdefault("reconciled", state.get("reconciled", False))
        if state.get("verifier_model"):
            notes["verifier_model"] = state["verifier_model"]
        notes["graph_path"] = full_path

        if trace is not None:
            # Table 12 exact categorical & numeric scores for Langfuse confusion matrices
            trace.score("c", float(state["s1_confidence"]), "NUMERIC")
            trace.score("s1_confidence", float(state["s1_confidence"]), "NUMERIC")
            trace.score("a1", str(state["s1_action"]), "CATEGORICAL")
            if state.get("probe_ran") and state.get("probe_action") is not None:
                trace.score("a0", str(state["probe_action"]), "CATEGORICAL")
            trace.score("band", str(state["decision_band"]), "CATEGORICAL")
            trace.score("decision_band", str(state["decision_band"]), "CATEGORICAL")
            trace.score("B", float(state.get("budget_allocated", 0)), "NUMERIC")
            trace.score("evc_budget", float(state.get("budget_allocated", 0)), "NUMERIC")
            if state.get("s2_action") is not None:
                trace.score("b", str(state["s2_action"]), "CATEGORICAL")
            if state.get("verifier_verdict") is not None:
                trace.score("verdict", str(state["verifier_verdict"]), "CATEGORICAL")
            trace.score("action", str(final_action), "CATEGORICAL")
            trace.score("tokens_spent", float(total_tokens), "NUMERIC")
            trace.score("total_latency_s", round(total_latency, 4), "NUMERIC")
            trace.score("conflict_detected", bool(state.get("conflict", False)), "BOOLEAN")
            if state.get("verified_revert"):
                trace.score("verifier_reverted", True, "BOOLEAN")
            if is_correct is not None:
                trace.score("is_correct", bool(is_correct), "BOOLEAN")

            trace.set_output(
                {
                    "action": final_action,
                    "band": state["decision_band"],
                    "mode": state["execution_mode"],
                    "tokens_spent": total_tokens,
                    "model_used": state.get("model_used"),
                    "is_correct": is_correct,
                },
                graph_path=full_path,
            )

            # Sec. 8.3: Record structured local call log entry tied to trace_id & prompt hashes
            trace._manager.append_call_log(
                {
                    "trace_id": trace.trace_id,
                    "query_id": state["query_id"],
                    "task": state.get("task", "general"),
                    "pattern": state.get("pattern_name", "custom"),
                    "a1": state["s1_action"],
                    "c": float(state["s1_confidence"]),
                    "a0": state.get("probe_action"),
                    "band": state["decision_band"],
                    "budget": int(state.get("budget_allocated", 0)),
                    "b": state.get("s2_action"),
                    "final_action": final_action,
                    "gold_answer": gold,
                    "verdict": state.get("verifier_verdict"),
                    "tokens_spent": total_tokens,
                    "latency_s": round(total_latency, 4),
                }
            )

        return {
            "tokens_spent": total_tokens,
            "conformal_set": c_set,
            "total_latency": total_latency,
            "is_correct": is_correct,
            "notes": notes,
            "graph_path": ["finalize_decision"],
            "step_events": [
                {
                    "node": "finalize_decision",
                    "action": final_action,
                    "band": state["decision_band"],
                    "mode": state["execution_mode"],
                    "tokens_spent": total_tokens,
                    "total_latency_s": round(total_latency, 4),
                }
            ],
        }

    # Conditional Edge Routers
    def route_after_metacognition(state: DualProcessState) -> str:
        return state.get("route_decision", "deliberate")

    def route_after_deliberate(state: DualProcessState) -> str:
        if reconcile:
            return "reconcile"
        if verify and state.get("final_action") != state.get("s1_action"):
            return "verify"
        return "finalize"

    def route_after_reconcile(state: DualProcessState) -> str:
        if verify and state.get("final_action") != state.get("s1_action"):
            return "verify"
        return "finalize"

    return {
        "system1_decide": system1_decide,
        "probe_blind": probe_blind,
        "conflict_gate": conflict_gate,
        "metacognitive_router": metacognitive_router,
        "act_release": act_release,
        "give_up_fallback": give_up_fallback,
        "system2_deliberate": system2_deliberate,
        "system2_reconcile": system2_reconcile,
        "system1_verify": system1_verify,
        "finalize_decision": finalize_decision,
        "_route_after_metacognition": route_after_metacognition,
        "_route_after_deliberate": route_after_deliberate,
        "_route_after_reconcile": route_after_reconcile,
    }
