"""
Typed LangGraph State Schema for the Formalized Dual-Process Cognitive Architecture.

All state fields are kept JSON/msgpack-serializable so both MemorySaver and
SqliteSaver checkpointers can snapshot, persist, and replay any execution thread.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class DualProcessState(TypedDict, total=False):
    # --- Input Query Payload ---
    query_id: str
    text: str
    question: str
    options: List[str]
    gold_answer: Optional[str]
    task: str
    query_metadata: Dict[str, Any]
    pattern_name: str
    started_perf: float

    # --- Stage 1: System 1 Fast Decision ---
    s1_action: str
    s1_confidence: float
    s1_probabilities: Dict[str, float]
    s1_latency: float
    s1_task_label: str
    s1_provider: str
    s1_model: str
    s1_raw: Dict[str, Any]

    # --- Stage 2: Conflict Gate & Disagreement Probe ---
    conflict: bool
    conflict_reason: str
    probe_ran: bool
    probe_action: Optional[str]
    probe_reasoning: Optional[str]
    probe_tokens: int
    probe_latency: float
    probe_model: Optional[str]
    probe_mode: Optional[str]

    # --- Stage 3: Metacognitive EVC Controller ---
    budget_allocated: int
    post_error_estimate: float
    route_decision: str  # "act" | "give_up" | "deliberate"
    decision_band: str   # "ACT" | "DELIBERATE" | "GIVE_UP"
    route_reason: str

    # --- Stage 4: System 2 Effortful Deliberation ---
    s2_action: Optional[str]
    s2_reasoning_trace: Optional[str]
    s2_budget_requested: int
    s2_tokens_used: int
    s2_latency: float
    s2_mode: Optional[str]
    s2_model: Optional[str]
    s2_provider: Optional[str]
    s2_raw_content: Optional[str]

    # --- Stage 5: P5 Reconcile (Decision Hygiene) ---
    reconciled: bool
    reconcile_action: Optional[str]
    reconcile_tokens: int

    # --- Stage 6: P4 Verifier / Nemotron Safety Guardrail ---
    verified_revert: bool
    verifier_verdict: Optional[str]
    verifier_unsupported_prob: float
    verifier_model: Optional[str]

    # --- Fallbacks & Shadow Audit ---
    shadow_audit_logged: bool
    expected_losses: Optional[Dict[str, float]]
    conformal_set: List[str]

    # --- Final Decision & Observability ---
    final_action: str
    execution_mode: str
    tokens_spent: int
    total_latency: float
    is_correct: Optional[bool]
    model_used: str
    notes: Dict[str, Any]

    # --- Reducers for Node Path & Event Stream ---
    graph_path: Annotated[List[str], operator.add]
    step_events: Annotated[List[Dict[str, Any]], operator.add]

