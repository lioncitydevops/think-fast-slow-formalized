"""
Langfuse Observability, Tracing, Prompt Management & Scoring Layer (Langfuse v5 OTEL SDK).

Operates seamlessly in dual mode:
1. Live Langfuse Cloud / Self-Hosted Mode when LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY are set:
   - Native OpenTelemetry nested observations (agent / chain / generation / guardrail / evaluator)
   - LangGraph CallbackHandler integration (`langfuse.langchain.CallbackHandler`)
   - Automated quantitative trace scoring (confidence, EVC budget, tokens, band, correctness)
   - Versioned Prompt Management (`get_prompt`) with deterministic local fallback
   - Dataset & Evaluation Harness score logging
2. Local Telemetry Store Mode (always active, zero-crash offline fallback):
   - Thread-safe ring buffer preserving every trace, span, generation, score, and LangGraph path
   - Powers `/api/traces`, CLI `traces`, and the live Observability tab even without cloud keys
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import Any, Deque, Dict, Iterator, List, Optional

from ..config import config

try:
    from langfuse import Langfuse, propagate_attributes
    from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

    LANGFUSE_SDK_AVAILABLE = True
except Exception:  # pragma: no cover
    Langfuse = None
    propagate_attributes = None
    LangfuseCallbackHandler = None
    LANGFUSE_SDK_AVAILABLE = False


# Canonical prompt templates registered in Langfuse Prompt Management (with local fallback)
DEFAULT_PROMPTS: Dict[str, str] = {
    "s1-nemotron-decision": (
        "You are a calibrated System 1 fast decision engine ({model}). "
        "Select the single best option from [{options}] and estimate calibrated probabilities "
        "summing to 1.0. Respond ONLY in compact JSON: "
        '{{"choice": "<option>", "confidence": 0.0-1.0, "probabilities": {{...}}}}'
    ),
    "s2-probe-nonthinking": (
        "You are an immediate fast associative decision probe (budget=0, non-thinking mode). "
        "Do NOT generate reasoning blocks or analysis. Immediately output the final choice.\n"
        "Available options: {options}.\n"
        "Output format: Answer: <choice>"
    ),
    "s2-blind-deliberate": (
        "You are an effortful System 2 reasoning model ({model}). "
        "Deliberate rigorously step by step.\n"
        "Available options: {options}.\n"
        "Conclude your reasoning and on the final line output: Answer: <choice>"
    ),
    "s2-reconcile-audit": (
        "Decision Hygiene Audit (Pattern P5): The fast System 1 decision engine proposed answer "
        "'{hint_a1}' with calibrated confidence {hint_c:.2f}. "
        "Carefully audit your reasoning for any concrete error, arithmetic slip, or overlooked evidence. "
        "Revise your answer ONLY if you identify a verified flaw; otherwise maintain your independent answer.\n"
        "Final decision on last line: Answer: <choice>"
    ),
    "p4-safety-verifier": (
        "You are a System 1 Verifier & Nemotron Safety Guardrail ({model}). "
        "System 2 overturned System 1's initial choice '{a1}' in favor of '{b}'. "
        "Audit whether the reasoning trace factually supports '{b}' without hallucination or rationalization. "
        "Respond with JSON: {{\"verdict\": \"supported\" | \"unsupported\", \"confidence\": 0.0-1.0}}"
    ),
}


@dataclass
class LocalSpanRecord:
    span_id: str
    name: str
    as_type: str
    started_at: float
    ended_at: float
    latency_ms: float
    model: Optional[str] = None
    input: Optional[Dict[str, Any]] = None
    output: Optional[Dict[str, Any]] = None
    usage: Optional[Dict[str, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    level: str = "DEFAULT"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LocalTraceRecord:
    trace_id: str
    name: str
    session_id: str
    started_at: float
    ended_at: Optional[float] = None
    latency_ms: float = 0.0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    input: Optional[Dict[str, Any]] = None
    output: Optional[Dict[str, Any]] = None
    spans: List[LocalSpanRecord] = field(default_factory=list)
    scores: Dict[str, Any] = field(default_factory=dict)
    graph_path: List[str] = field(default_factory=list)
    trace_url: Optional[str] = None
    exported_to_langfuse: bool = False
    prompt_hashes: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "name": self.name,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "latency_ms": round(self.latency_ms, 2),
            "tags": list(self.tags),
            "metadata": self.metadata,
            "input": self.input,
            "output": self.output,
            "spans": [s.to_dict() for s in self.spans],
            "scores": self.scores,
            "graph_path": list(self.graph_path),
            "trace_url": self.trace_url,
            "exported_to_langfuse": self.exported_to_langfuse,
            "prompt_hashes": dict(self.prompt_hashes),
        }


class TraceSession:
    """Active trace context passed through a single LangGraph dual-process run."""

    def __init__(
        self,
        manager: "LangfuseManager",
        record: LocalTraceRecord,
        live_client: Optional[Any] = None,
    ):
        self._manager = manager
        self.record = record
        self._live_client = live_client
        self.trace_id = record.trace_id
        self.trace_url = record.trace_url

    @contextmanager
    def span(
        self,
        name: str,
        as_type: str = "span",
        model: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Record a nested Langfuse observation + local span for a LangGraph node or model call."""
        t0 = time.perf_counter()
        started_wall = time.time()
        span_box: Dict[str, Any] = {
            "output": None,
            "usage": None,
            "metadata": dict(metadata or {}),
            "model": model,
            "level": "DEFAULT",
        }

        if self._live_client is not None:
            obs_kwargs: Dict[str, Any] = {
                "name": name,
                "as_type": as_type,
                "input": input_data,
                "metadata": metadata or {},
            }
            if model and as_type == "generation":
                obs_kwargs["model"] = model
            try:
                with self._live_client.start_as_current_observation(**obs_kwargs) as obs:
                    try:
                        yield span_box
                    finally:
                        update_kwargs: Dict[str, Any] = {}
                        if span_box["output"] is not None:
                            update_kwargs["output"] = span_box["output"]
                        if span_box["metadata"]:
                            update_kwargs["metadata"] = span_box["metadata"]
                        if as_type == "generation" and span_box["usage"]:
                            update_kwargs["usage_details"] = span_box["usage"]
                        if as_type == "generation" and span_box["model"]:
                            update_kwargs["model"] = span_box["model"]
                        if update_kwargs:
                            try:
                                obs.update(**update_kwargs)
                            except Exception:
                                pass
            except Exception:
                # If live OTEL context fails, fall back smoothly to local tracking
                yield span_box
        else:
            yield span_box

        latency_ms = (time.perf_counter() - t0) * 1000.0
        span_rec = LocalSpanRecord(
            span_id=uuid.uuid4().hex[:16],
            name=name,
            as_type=as_type,
            started_at=started_wall,
            ended_at=time.time(),
            latency_ms=round(latency_ms, 2),
            model=span_box["model"],
            input=input_data,
            output=span_box["output"],
            usage=span_box["usage"],
            metadata=span_box["metadata"],
            level=span_box["level"],
        )
        self.record.spans.append(span_rec)

    def score(
        self,
        name: str,
        value: Any,
        data_type: str = "NUMERIC",
        comment: Optional[str] = None,
    ) -> None:
        self._manager.score_trace(
            trace_id=self.trace_id,
            name=name,
            value=value,
            data_type=data_type,
            comment=comment,
            local_record=self.record,
        )

    def set_output(self, output: Dict[str, Any], graph_path: Optional[List[str]] = None) -> None:
        self.record.output = output
        if graph_path is not None:
            self.record.graph_path = list(graph_path)


class LangfuseManager:
    """
    Central Langfuse Observability, Prompt Management, and Evaluation Manager.
    Safe to instantiate with or without Langfuse API credentials.
    """

    def __init__(
        self,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        base_url: Optional[str] = None,
        enabled: Optional[bool] = None,
        environment: Optional[str] = None,
        release: Optional[str] = None,
        max_local_traces: int = 200,
    ):
        self.public_key = public_key if public_key is not None else config.langfuse_public_key
        self.secret_key = secret_key if secret_key is not None else config.langfuse_secret_key
        self.base_url = (base_url or config.langfuse_base_url).rstrip("/")
        self.enabled = config.langfuse_enabled if enabled is None else enabled
        self.environment = environment or config.langfuse_environment
        self.release = release or config.langfuse_release

        self._lock = threading.Lock()
        self._local_traces: Deque[LocalTraceRecord] = deque(maxlen=max_local_traces)
        self._trace_index: Dict[str, LocalTraceRecord] = {}
        self._call_log: Deque[Dict[str, Any]] = deque(maxlen=max_local_traces * 5)
        self._prompt_cache: Dict[str, str] = {}
        self._client: Optional[Any] = None
        self._client_init_attempted = False
        self._client_error: Optional[str] = None

    def get_prompt_hashes(self) -> Dict[str, str]:
        """Return SHA-256 hashes of all active prompt templates (Sec. 8.3 traceability)."""
        hashes: Dict[str, str] = {}
        for name, default_tpl in DEFAULT_PROMPTS.items():
            tpl = self._prompt_cache.get(name, default_tpl)
            hashes[name] = hashlib.sha256(tpl.encode("utf-8")).hexdigest()[:16]
        return hashes

    def append_call_log(self, entry: Dict[str, Any]) -> None:
        """Append one structured call record (with trace_id and prompt_hashes) to the local log."""
        enriched = dict(entry)
        enriched.setdefault("prompt_hashes", self.get_prompt_hashes())
        with self._lock:
            self._call_log.append(enriched)

    def get_call_log(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Return recent local call log records for offline replay & Sec. 8.4 confusion matrices."""
        with self._lock:
            items = list(self._call_log)[-limit:]
        return items

    @property
    def is_live_configured(self) -> bool:
        return bool(
            LANGFUSE_SDK_AVAILABLE
            and self.enabled
            and self.public_key
            and self.secret_key
            and not self.public_key.startswith("pk-lf-...")
        )

    def get_client(self) -> Optional[Any]:
        """Lazily initialize live Langfuse SDK client if credentials are present."""
        if not self.is_live_configured:
            return None
        if not self._client_init_attempted:
            with self._lock:
                if not self._client_init_attempted:
                    self._client_init_attempted = True
                    try:
                        self._client = Langfuse(
                            public_key=self.public_key,
                            secret_key=self.secret_key,
                            base_url=self.base_url,
                            tracing_enabled=True,
                            environment=self.environment,
                            release=self.release,
                        )
                    except Exception as exc:
                        self._client_error = str(exc)
                        self._client = None
        return self._client

    def get_langchain_handler(self, trace_id: Optional[str] = None) -> Optional[Any]:
        """Return a Langfuse LangChain/LangGraph CallbackHandler when live mode is configured."""
        if not self.is_live_configured or LangfuseCallbackHandler is None:
            return None
        if self.get_client() is None:
            return None
        try:
            trace_ctx = {"trace_id": trace_id} if trace_id else None
            return LangfuseCallbackHandler(
                public_key=self.public_key,
                trace_context=trace_ctx,
            )
        except Exception:
            return None

    def get_prompt(
        self,
        name: str,
        variables: Optional[Dict[str, Any]] = None,
        fallback: Optional[str] = None,
    ) -> str:
        """
        Retrieve a versioned prompt template from Langfuse Prompt Management,
        falling back cleanly to the canonical local prompt registry.
        """
        template = fallback or DEFAULT_PROMPTS.get(name, "")
        client = self.get_client()
        if client is not None:
            try:
                if name not in self._prompt_cache:
                    prompt_obj = client.get_prompt(name)
                    if hasattr(prompt_obj, "prompt") and isinstance(prompt_obj.prompt, str):
                        self._prompt_cache[name] = prompt_obj.prompt
                template = self._prompt_cache.get(name, template)
            except Exception:
                pass
        if variables:
            try:
                return template.format(**variables)
            except Exception:
                return template
        return template

    @contextmanager
    def trace_run(
        self,
        name: str = "dual_process_decision",
        session_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        input_data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[TraceSession]:
        """Open a root Langfuse trace (and local telemetry record) for a LangGraph invocation."""
        trace_id = uuid.uuid4().hex
        sid = session_id or f"session-{trace_id[:8]}"
        t0 = time.perf_counter()
        client = self.get_client()

        trace_url = f"{self.base_url}/trace/{trace_id}" if client is not None else f"local://traces/{trace_id}"

        record = LocalTraceRecord(
            trace_id=trace_id,
            name=name,
            session_id=sid,
            started_at=time.time(),
            tags=list(tags or []),
            metadata=dict(metadata or {}),
            input=input_data,
            trace_url=trace_url,
            exported_to_langfuse=client is not None,
            prompt_hashes=self.get_prompt_hashes(),
        )
        session = TraceSession(manager=self, record=record, live_client=client)

        try:
            if client is not None and propagate_attributes is not None:
                try:
                    with propagate_attributes(
                        session_id=sid,
                        tags=record.tags,
                        trace_name=name,
                        environment=self.environment,
                        metadata={k: str(v) for k, v in (metadata or {}).items()},
                    ):
                        with client.start_as_current_observation(
                            name=name,
                            as_type="agent",
                            trace_context={"trace_id": trace_id},
                            input=input_data,
                            metadata=metadata or {},
                        ) as root_obs:
                            yield session
                            if record.output is not None:
                                try:
                                    root_obs.update(output=record.output)
                                except Exception:
                                    pass
                except Exception:
                    yield session
            else:
                yield session
        finally:
            record.ended_at = time.time()
            record.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._lock:
                self._local_traces.appendleft(record)
                self._trace_index[trace_id] = record
                while len(self._trace_index) > self._local_traces.maxlen:
                    oldest_key = next(iter(self._trace_index))
                    if oldest_key != trace_id:
                        self._trace_index.pop(oldest_key, None)
                    else:
                        break

    def score_trace(
        self,
        trace_id: str,
        name: str,
        value: Any,
        data_type: str = "NUMERIC",
        comment: Optional[str] = None,
        local_record: Optional[LocalTraceRecord] = None,
    ) -> None:
        """Attach a quantitative or categorical Langfuse score to a trace."""
        rec = local_record or self._trace_index.get(trace_id)
        if rec is not None:
            rec.scores[name] = {
                "value": value,
                "data_type": data_type,
                "comment": comment,
            }

        client = self.get_client()
        if client is not None:
            try:
                coerced_value: Any = value
                if data_type == "BOOLEAN":
                    coerced_value = 1.0 if bool(value) else 0.0
                elif data_type == "NUMERIC":
                    coerced_value = float(value)
                else:
                    coerced_value = str(value)
                client.create_score(
                    trace_id=trace_id,
                    name=name,
                    value=coerced_value,
                    data_type=data_type,
                    comment=comment,
                )
            except Exception:
                pass

    def log_evaluation_suite(
        self,
        suite_name: str,
        results: Dict[str, Any],
    ) -> str:
        """Log Section 8 EvaluationHarness results (H1-H9, Prop 5.1, Prop 5.4) as a Langfuse trace."""
        with self.trace_run(
            name=f"eval:{suite_name}",
            tags=["evaluation", "section8", f"s1:{results.get('system1_provider', 'unknown')}"],
            input_data={"suite": suite_name, "system1_provider": results.get("system1_provider")},
            metadata={"certified_tau": results.get("certified_tau")},
        ) as session:
            hyps = results.get("hypotheses", [])
            passed = sum(1 for h in hyps if not h.get("falsified", True))
            total = len(hyps) or 1
            session.score("hypotheses_pass_rate", round(passed / total, 4), "NUMERIC", f"{passed}/{total} supported")

            esc = results.get("escalation_identity", {})
            if "identity_holds" in esc:
                session.score("prop_5_1_holds", bool(esc["identity_holds"]), "BOOLEAN")
            if "M_Z" in esc:
                session.score("disagreement_mass_MZ", float(esc["M_Z"]), "NUMERIC")

            decomp = results.get("paired_decomposition", {})
            if "identity_holds" in decomp:
                session.score("prop_5_4_holds", bool(decomp["identity_holds"]), "BOOLEAN")

            conf = results.get("conformal_evaluation", {})
            if "empirical_coverage" in conf:
                session.score("conformal_coverage", float(conf["empirical_coverage"]), "NUMERIC")

            session.set_output(
                {
                    "hypotheses_passed": passed,
                    "hypotheses_total": total,
                    "certified_tau": results.get("certified_tau"),
                    "prop_5_1_holds": esc.get("identity_holds"),
                    "prop_5_4_holds": decomp.get("identity_holds"),
                }
            )
            return session.trace_id

    def get_recent_traces(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._local_traces)[:limit]
        return [item.to_dict() for item in items]

    def get_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._trace_index.get(trace_id)
        return rec.to_dict() if rec else None

    def flush(self) -> None:
        client = self.get_client()
        if client is not None:
            try:
                client.flush()
            except Exception:
                pass

    def get_status(self) -> Dict[str, Any]:
        return {
            "sdk_installed": LANGFUSE_SDK_AVAILABLE,
            "enabled": self.enabled,
            "live_configured": self.is_live_configured,
            "mode": "Live Langfuse Cloud/Self-Hosted" if self.is_live_configured else "Local Telemetry Store (Set LANGFUSE_PUBLIC_KEY & LANGFUSE_SECRET_KEY for Cloud)",
            "base_url": self.base_url,
            "environment": self.environment,
            "release": self.release,
            "traces_recorded": len(self._local_traces),
            "call_log_entries": len(self._call_log),
            "registered_prompts": list(DEFAULT_PROMPTS.keys()),
            "prompt_hashes": self.get_prompt_hashes(),
            "error": self._client_error,
        }


_DEFAULT_MANAGER: Optional[LangfuseManager] = None


def get_langfuse_manager() -> LangfuseManager:
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        _DEFAULT_MANAGER = LangfuseManager()
    return _DEFAULT_MANAGER

