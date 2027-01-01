"""
LangSmith Studio / LangGraph Platform Entrypoints for Think Fast, Slow (v2.0).

Exports three studio-ready CompiledStateGraphs (compiled WITHOUT a custom checkpointer
so LangSmith Studio's `langgraph dev` server manages persistence, state editing,
breakpoints, and time-travel debugging automatically):

1. `dual_process_p7_nemotron`:
   Flagship NVIDIA Nemotron + Laya Dual-S1 Conflict Gate -> EVC Router ->
   Nemotron Tiered S2 (Nano -> Super -> Ultra) -> Nemotron Safety 4B Verifier.
2. `dual_process_p3_probe`:
   Parallel-Competitive P3 graph showing live parallel fan-out
   (system1_decide || probe_blind under BlindProbeInput) + BlindThinkInput.
3. `dual_process_p5_reconcile`:
   Decision Hygiene P5 Blind-then-Reconcile workflow.
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

# Ensure project root is on sys.path when loaded directly by path via langgraph.json
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI

# Load Studio .env if present (without overriding project .env values)
try:
    from dotenv import load_dotenv

    _studio_env = Path(r"F:\My Drive\LangSmith_Studio_AntiGravity\.env")
    if _studio_env.exists():
        load_dotenv(_studio_env, override=False)
except Exception:
    pass

from think_fast_slow.config import config as app_config
from think_fast_slow.system1 import (
    NemotronDecisionClient,
    NemotronEnsembleSystem1Client,
)
from think_fast_slow.system2 import (
    NemotronSafetyVerifier,
    NemotronTieredSystem2Client,
)
from think_fast_slow.graph.nodes import build_cognitive_nodes
from think_fast_slow.graph.state import BlindProbeInput, BlindThinkInput, DualProcessState


class StudioQueryInput(TypedDict, total=False):
    """Input form & Chat interface shown in LangSmith Studio UI."""

    messages: Annotated[List[AnyMessage], add_messages]
    question: str
    text: str
    options: List[str]
    task: str
    is_lure: bool
    gold_answer: Optional[str]


def _extract_last_user_message(messages: Optional[List[Any]]) -> str:
    """Pull plain text from the latest HumanMessage or dict message in Studio Chat."""
    if not messages:
        return ""
    for msg in reversed(messages):
        role = getattr(msg, "type", None) or (msg.get("role") if isinstance(msg, dict) else None)
        if role in ("human", "user"):
            content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts = [
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                ]
                joined = " ".join(x.strip() for x in parts if x and str(x).strip()).strip()
                if joined:
                    return joined
    return ""


def _generate_open_ended_answer(
    prompt_text: str,
    band: str,
    budget: int,
    s2_model: Optional[str],
    mock_mode: bool,
) -> tuple[str, str]:
    """
    Generate a direct natural-language answer for open-ended questions (no options provided)
    using live NVIDIA NIM Nemotron models, scaled by the Metacognitive Router band (ACT vs DELIBERATE).
    """
    use_s2 = band == "DELIBERATE"
    model_id = (s2_model or app_config.nemotron_super_model) if use_s2 else app_config.nemotron_nano_model

    if mock_mode or not app_config.has_nvidia_api_key:
        return (
            f"[Mock {band} response] Received your question: '{prompt_text}'. "
            "Configure NVIDIA_API_KEY for live Nemotron answers.",
            model_id,
        )

    client = OpenAI(
        base_url=app_config.nvidia_api_base,
        api_key=app_config.nvidia_api_key,
        timeout=60.0,
        max_retries=0,
    )
    if os.getenv("LANGSMITH_TRACING", "").lower() in ("1", "true", "yes"):
        try:
            from langsmith.wrappers import wrap_openai
            client = wrap_openai(client)
        except Exception:
            pass
    sys_msg = (
        "You are a clear, helpful assistant powered by NVIDIA Nemotron in a Dual-Process "
        "(Think Fast, Slow) cognitive architecture. Answer the user's question directly, "
        "accurately, and concisely."
    )
    kwargs: Dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt_text},
        ],
        "max_tokens": min(max(budget, 512), 2048) if use_s2 else 384,
        "temperature": 0.3 if use_s2 else 0.2,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": use_s2}},
    }
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception:
        kwargs.pop("extra_body", None)
        resp = client.chat.completions.create(**kwargs)

    msg = resp.choices[0].message
    content = (msg.content or "").strip()
    if not content:
        reasoning = (getattr(msg, "reasoning_content", "") or "").strip()
        if reasoning:
            content = reasoning.splitlines()[-1].strip()
    return content or "(No text returned by model)", model_id


def _build_studio_graph(
    *,
    pattern_name: str,
    probe: bool = False,
    reconcile: bool = False,
    verify: bool = True,
    s1_conflict_gate: bool = True,
    tau: float = 0.88,
    use_mock: Optional[bool] = None,
):
    mock_mode = (
        use_mock
        if use_mock is not None
        else os.getenv("STUDIO_USE_MOCK", "false").lower() in ("1", "true", "yes")
    )

    if s1_conflict_gate:
        s1 = NemotronEnsembleSystem1Client(use_mock=mock_mode)
    else:
        s1 = NemotronDecisionClient(use_mock=mock_mode, fallback_to_mock=True)

    s2 = NemotronTieredSystem2Client(use_mock=mock_mode)
    verifier = NemotronSafetyVerifier(fallback_s1=s1, use_mock=mock_mode)

    nodes = build_cognitive_nodes(
        system1_client=s1,
        system2_client=s2,
        tau=tau,
        probe=probe,
        reconcile=reconcile,
        verify=verify,
        s1_conflict_gate=s1_conflict_gate,
        safety_verifier=verifier,
    )

    def studio_ingest(state: StudioQueryInput, config: RunnableConfig) -> Dict[str, Any]:
        """Accept LangSmith Studio Chat messages, free-form questions, or structured multiple-choice queries."""
        prev_meta = state.get("query_metadata") or {}
        prev_prompt = str(prev_meta.get("user_prompt") or "").strip()

        raw_question = (state.get("question") or "").strip()
        raw_text = (state.get("text") or "").strip()
        msgs = state.get("messages") or []
        chat_text = _extract_last_user_message(msgs)

        # Detect if this turn came from the Studio Chat box (latest message is a HumanMessage)
        last_msg_role = None
        if msgs:
            last_m = msgs[-1]
            last_msg_role = getattr(last_m, "type", None) or (
                last_m.get("role") if isinstance(last_m, dict) else None
            )
        from_chat_box = last_msg_role in ("human", "user") and bool(chat_text)

        # Ignore our own internal open-ended routing options if carried over from an earlier turn
        _internal_opts = {"direct_fast_answer", "deep_reasoning_needed"}
        raw_options = [
            str(o).strip()
            for o in (state.get("options") or [])
            if str(o).strip() and str(o).strip() not in _internal_opts
        ]

        has_user_input = bool(raw_question or raw_text or chat_text)

        if not has_user_input and not raw_options:
            # Blank Submit demo fallback
            text = "Diff: modified auth token validation to bypass signature check in dev mode if DEBUG=1."
            question = "Does this pull request introduce a critical security regression?"
            options = ["security_risk", "safe_to_merge"]
            task = state.get("task") or "swe"
            open_ended = False
            display_prompt = f"{text}\n\n{question}"
        elif raw_options and not from_chat_box:
            # Formal closed-option Dual-Process decision mode
            question = raw_question or chat_text or raw_text
            text = raw_text or question
            options = raw_options
            task = state.get("task") or "general"
            open_ended = False
            display_prompt = question if text == question else f"{text}\n\n{question}"
        else:
            # Open-ended Chat / Q&A mode: route fast-vs-slow via System 1 + EVC, then generate full answer
            if from_chat_box:
                prompt = chat_text
            elif raw_question and raw_question != prev_prompt:
                prompt = raw_question
            elif raw_text and raw_text != prev_prompt:
                prompt = raw_text
            else:
                prompt = raw_question or raw_text or chat_text
            text = prompt
            question = (
                f"For the user prompt '{prompt}', can System 1 answer directly with high confidence "
                "('direct_fast_answer') or does it require deeper System 2 deliberation ('deep_reasoning_needed')?"
            )
            options = ["direct_fast_answer", "deep_reasoning_needed"]
            task = state.get("task") or "general"
            open_ended = True
            display_prompt = prompt

        is_lure = bool(state.get("is_lure", False))
        gold = state.get("gold_answer")

        out: Dict[str, Any] = {
            "query_id": f"studio_{uuid.uuid4().hex[:8]}",
            "text": text,
            "question": question,
            "options": list(options),
            "gold_answer": gold,
            "task": task,
            "query_metadata": {
                "is_lure": is_lure,
                "source": "langsmith_studio",
                "open_ended": open_ended,
                "user_prompt": display_prompt,
            },
            "pattern_name": pattern_name,
            "started_perf": time.perf_counter(),
            "tokens_spent": 0,
            "probe_tokens": 0,
            "s2_tokens_used": 0,
            "reconcile_tokens": 0,
            "s2_action": None,
            "s2_raw_content": None,
            "s2_reasoning_trace": None,
            "verifier_verdict": None,
            "verified_revert": False,
            "graph_path": ["studio_ingest"],
            "step_events": [
                {
                    "node": "studio_ingest",
                    "pattern": pattern_name,
                    "task": task,
                    "open_ended": open_ended,
                }
            ],
        }
        # If user submitted via the Graph form (not Chat), record a HumanMessage so Studio Chat tab stays synced
        if not from_chat_box:
            out["messages"] = [HumanMessage(content=display_prompt)]
        return out

    def studio_respond(state: DualProcessState, config: RunnableConfig) -> Dict[str, Any]:
        """Format a clear human-readable answer + AIMessage for LangSmith Studio Chat & Graph views."""
        meta = state.get("query_metadata") or {}
        open_ended = bool(meta.get("open_ended", False))
        band = state.get("decision_band", "ACT")
        conf = float(state.get("s1_confidence", 0.0))
        budget = int(state.get("budget_allocated", 0))
        latency = float(state.get("total_latency", 0.0))
        final_action = state.get("final_action", "")
        model_used = state.get("model_used", state.get("s1_model", "nemotron"))

        if open_ended:
            # If System 1 explicitly flagged deep_reasoning_needed, wake System 2 for the reply
            effective_band = "DELIBERATE" if (band == "DELIBERATE" or final_action == "deep_reasoning_needed") else "ACT"
            answer_text, reply_model = _generate_open_ended_answer(
                prompt_text=meta.get("user_prompt") or state.get("text", ""),
                band=effective_band,
                budget=budget or (1024 if effective_band == "DELIBERATE" else 0),
                s2_model=state.get("s2_model"),
                mock_mode=mock_mode,
            )
            route_label = "System 2 · DELIBERATE" if effective_band == "DELIBERATE" else "System 1 · ACT (Fast Path)"
            footer = f"\n\n---\n*Dual-Process Route: `{route_label}` | S1 Confidence `c={conf:.2f}` | Model: `{reply_model}` | Pattern: `{state.get('pattern_name', pattern_name)}`*"
            reply = f"{answer_text}{footer}"
            return {
                "answer": answer_text,
                "final_action": answer_text,
                "model_used": reply_model,
                "messages": [AIMessage(content=reply)],
                "graph_path": ["studio_respond"],
            }

        # Formal closed-option Dual-Process decision summary
        s1_act = state.get("s1_action", "")
        s2_act = state.get("s2_action")
        s2_raw = (state.get("s2_raw_content") or "").strip()
        lines = [
            f"**Answer:** `{final_action}`",
            f"**Decision Band:** `{band}` (`{state.get('execution_mode', '')}`) · **S1 Confidence:** `c={conf:.2f}` · **EVC Budget:** `B*={budget}` · **Latency:** `{latency:.2f}s`",
            f"**Model:** `{model_used}` · **Graph Path:** `{' → '.join(state.get('graph_path', []))}`",
        ]
        if s2_act:
            lines.append(f"**System 1 vs System 2:** S1=`{s1_act}` → S2=`{s2_act}` (`{state.get('s2_mode', '')}`)")
        if s2_raw:
            snippet = s2_raw[:600] + ("..." if len(s2_raw) > 600 else "")
            lines.append(f"\n**System 2 Reasoning:**\n{snippet}")

        reply = "\n".join(lines)
        return {
            "answer": final_action,
            "messages": [AIMessage(content=reply)],
            "graph_path": ["studio_respond"],
        }

    builder = StateGraph(DualProcessState, input_schema=StudioQueryInput)
    builder.add_node("studio_ingest", studio_ingest)
    builder.add_node("system1_decide", nodes["system1_decide"])
    if probe:
        builder.add_node("probe_blind", nodes["probe_blind"], input_schema=BlindProbeInput)
    builder.add_node("conflict_gate", nodes["conflict_gate"])
    builder.add_node("metacognitive_router", nodes["metacognitive_router"])
    builder.add_node("act_release", nodes["act_release"])
    builder.add_node("give_up_fallback", nodes["give_up_fallback"])
    builder.add_node("system2_deliberate", nodes["system2_deliberate"], input_schema=BlindThinkInput)
    builder.add_node("system2_reconcile", nodes["system2_reconcile"])
    builder.add_node("system1_verify", nodes["system1_verify"])
    builder.add_node("finalize_decision", nodes["finalize_decision"])
    builder.add_node("studio_respond", studio_respond)

    builder.add_edge(START, "studio_ingest")
    builder.add_edge("studio_ingest", "system1_decide")
    if probe:
        builder.add_edge("studio_ingest", "probe_blind")
        builder.add_edge(["system1_decide", "probe_blind"], "conflict_gate")
    else:
        builder.add_edge("system1_decide", "conflict_gate")

    builder.add_edge("conflict_gate", "metacognitive_router")
    builder.add_conditional_edges(
        "metacognitive_router",
        nodes["_route_after_metacognition"],
        {
            "act": "act_release",
            "give_up": "give_up_fallback",
            "deliberate": "system2_deliberate",
        },
    )
    builder.add_edge("act_release", "finalize_decision")
    builder.add_edge("give_up_fallback", "finalize_decision")

    builder.add_conditional_edges(
        "system2_deliberate",
        nodes["_route_after_deliberate"],
        {
            "reconcile": "system2_reconcile",
            "verify": "system1_verify",
            "finalize": "finalize_decision",
        },
    )
    builder.add_conditional_edges(
        "system2_reconcile",
        nodes["_route_after_reconcile"],
        {
            "verify": "system1_verify",
            "finalize": "finalize_decision",
        },
    )
    builder.add_edge("system1_verify", "finalize_decision")
    builder.add_edge("finalize_decision", "studio_respond")
    builder.add_edge("studio_respond", END)

    # IMPORTANT: Compile WITHOUT a custom checkpointer — LangSmith Studio injects its own!
    return builder.compile()


dual_process_p7_nemotron = _build_studio_graph(
    pattern_name="P7_Nemotron_LangGraph",
    probe=False,
    reconcile=False,
    verify=True,
    s1_conflict_gate=True,
)

dual_process_p3_probe = _build_studio_graph(
    pattern_name="P3_Parallel_Probe",
    probe=True,
    reconcile=False,
    verify=True,
    s1_conflict_gate=False,
)

dual_process_p5_reconcile = _build_studio_graph(
    pattern_name="P5_Blind_Then_Reconcile",
    probe=False,
    reconcile=True,
    verify=True,
    s1_conflict_gate=False,
)
