"""
Typed LangGraph State Schemas for the Formalized Dual-Process Cognitive Architecture
(Sec. 8.3 & Table 12 of Zhang & Lee, ASSE 2026, updated 23 Dec 2026).

Structural blindness (Prop. 5.4) is enforced by LangGraph itself via narrow per-node
input schemas (`BlindProbeInput`, `BlindThinkInput`, `BlindAuditInput`) that omit
all System 1 fields (`s1_action`, `s1_confidence`, `s1_probabilities`, `s1_raw`).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class BlindProbeInput(TypedDict, total=False):
    """Narrow input schema for Step 2 (probe): query only — zero System 1 fields."""

    query_id: str
    text: str
    question: str
    options: List[str]
    gold_answer: Optional[str]
    task: str
    query_metadata: Dict[str, Any]


class BlindThinkInput(TypedDict, total=False):
    """Narrow input schema for Step 4 (blind think): query and budget cap B only — zero System 1 fields."""

    query_id: str
    text: str
    question: str
    options: List[str]
    gold_answer: Optional[str]
    task: str
    query_metadata: Dict[str, Any]
    budget_allocated: int


class BlindAuditInput(TypedDict, total=False):
    """Narrow input schema for Step 3a (shadow audit): query only — zero System 1 fields."""

    query_id: str
    text: str
    question: str
    options: List[str]
    gold_answer: Optional[str]
    task: str
    query_metadata: Dict[str, Any]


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

    # --- Stage 2: Parallel Blind Probe & Conflict Gate ---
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

    # --- Stage 4: Blind System 2 Effortful Deliberation ---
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

    # --- Fallbacks & Step 3a Shadow Audit ---
    shadow_audit_logged: bool
    shadow_audit_action: Optional[str]
    expected_losses: Optional[Dict[str, float]]
    conformal_set: List[str]

    # --- Final Decision & Observability ---
    final_action: str
    answer: str
    execution_mode: str
    tokens_spent: int
    total_latency: float
    is_correct: Optional[bool]
    model_used: str
    notes: Dict[str, Any]

    # --- Chat / LangSmith Studio Message Channel ---
    messages: Annotated[List[AnyMessage], add_messages]

    # --- Reducers for Parallel Node Paths & Event Stream ---
    graph_path: Annotated[List[str], operator.add]
    step_events: Annotated[List[Dict[str, Any]], operator.add]
