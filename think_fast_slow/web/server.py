import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import config
from ..core.types import Query
from ..domains.applications import ALL_DOMAINS
from ..evaluation.benchmark_s1 import run_system1_benchmark
from ..evaluation.benchmark_s2 import run_system2_optimality_benchmark
from ..evaluation.harness import EvaluationHarness
from ..evaluation.replications import (
    generate_figure_1_data,
    generate_figure_2_data,
    generate_figure_4_data,
    replicate_table_6,
    replicate_table_9,
)
from ..evaluation.confusion_matrices import (
    compute_all_confusion_matrices,
    replicate_table_13,
)
from ..observability.langfuse_manager import get_langfuse_manager
from ..patterns import (
    DualProcessController,
    create_p1_cascade,
    create_p2_budgeted,
    create_p3_probe,
    create_p4_verifier,
    create_p5_reconcile,
    create_p6_s1_conflict_tiered,
    create_p7_nemotron_langgraph,
)
from ..system1 import get_system1_client
from ..system2 import get_nemotron_catalog, get_system2_client

app = FastAPI(
    title="Thinking, Fast and Slow, Formalized (v2.0 · LangGraph + Langfuse + NVIDIA Nemotron)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class QueryRequest(BaseModel):
    text: str
    question: str
    options: List[str]
    pattern: str = "P7"
    system1_provider: str = "nemotron_ensemble"  # "nemotron", "nemotron_ensemble", "ensemble", "laya", "jev"
    system2_provider: str = "nemotron"           # "nemotron", "tiered", "qwen"
    tau: float = 0.88
    use_mock: bool = False
    task: Optional[str] = "general"
    probe: bool = False
    reconcile: bool = False
    verify: bool = True
    thread_id: Optional[str] = None
    session_id: Optional[str] = None


def _build_controller_from_request(req: QueryRequest) -> DualProcessController:
    system1 = get_system1_client(
        provider=req.system1_provider,
        use_mock=req.use_mock,
        fallback_to_mock=True,
    )
    system2 = get_system2_client(
        provider=req.system2_provider,
        use_mock=req.use_mock,
    )

    if req.pattern == "P1":
        return create_p1_cascade(system1=system1, system2=system2, tau=req.tau)
    elif req.pattern == "P2":
        return create_p2_budgeted(system1=system1, system2=system2, tau=req.tau)
    elif req.pattern == "P3":
        return create_p3_probe(system1=system1, system2=system2, tau=req.tau)
    elif req.pattern == "P4":
        return create_p4_verifier(system1=system1, system2=system2, tau=req.tau)
    elif req.pattern == "P5":
        return create_p5_reconcile(system1=system1, system2=system2, tau=req.tau)
    elif req.pattern == "P6":
        return create_p6_s1_conflict_tiered(
            system1=system1,
            system2=system2,
            tau=req.tau,
            verify=True,
            use_mock=req.use_mock,
        )
    elif req.pattern == "P7":
        return create_p7_nemotron_langgraph(
            system1=system1,
            system2=system2,
            tau=req.tau,
            verify=True,
            reconcile=req.reconcile,
            use_mock=req.use_mock,
        )
    return DualProcessController(
        system1_client=system1,
        system2_client=system2,
        tau=req.tau,
        probe=req.probe,
        reconcile=req.reconcile,
        verify=req.verify,
    )


def _serialize_controller_result(res) -> Dict[str, Any]:
    qwen_info = None
    if res.qwen:
        qwen_info = {
            "action": res.qwen.action,
            "reasoning_trace": res.qwen.reasoning_trace,
            "tokens_used": res.qwen.tokens_used,
            "latency": round(res.qwen.latency, 3),
            "mode": res.qwen.mode,
            "model": res.qwen.model,
            "provider": res.qwen.provider,
        }

    s1 = res.system1
    return {
        "action": res.action,
        "band": res.band.value,
        "mode": res.mode,
        "tokens_spent": res.tokens_spent,
        "total_latency": round(res.total_latency, 3),
        "conformal_set": res.conformal_set,
        "notes": res.notes,
        "model_used": res.model_used,
        "langgraph": {
            "thread_id": res.thread_id,
            "graph_path": res.graph_path,
        },
        "langfuse": {
            "trace_id": res.trace_id,
            "trace_url": res.trace_url,
            "live_configured": get_langfuse_manager().is_live_configured,
        },
        "system1": {
            "provider": s1.provider,
            "model": s1.model,
            "action": s1.action,
            "confidence": round(s1.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in s1.probabilities.items()},
            "latency": round(s1.latency, 3),
        },
        "system2": qwen_info,
    }


@app.get("/api/status")
def get_system_status() -> Dict[str, Any]:
    """Check connectivity & status for LangGraph, Langfuse, NVIDIA Nemotron Suite, Laya AI, Jev, and Qwen3-8B."""
    nemotron_catalog = get_nemotron_catalog()
    lf_status = get_langfuse_manager().get_status()
    has_typesafe_key = bool(config.typesafe_api_key and len(config.typesafe_api_key) > 10)

    has_laya_package = False
    try:
        import laya  # noqa: F401
        has_laya_package = True
    except ImportError:
        has_laya_package = False

    laya_http_online = False
    try:
        import requests
        base = config.laya_base_url.rstrip("/")
        url = f"{base}/systemone" if base.endswith("/v1") else f"{base}/v1/systemone"
        health_url = url.replace("/systemone", "/health")
        r = requests.get(health_url, timeout=0.35)
        laya_http_online = r.status_code == 200
    except Exception:
        laya_http_online = False

    if has_laya_package:
        laya_status = "Online (Python In-Memory Engine Available)"
    elif laya_http_online:
        laya_status = f"Online (HTTP Server at {config.laya_base_url})"
    else:
        laya_status = "Offline / Emulator Mode"

    qwen_online = False
    try:
        from openai import OpenAI
        client = OpenAI(base_url=config.qwen_api_base, api_key="none", timeout=0.6)
        client.models.list()
        qwen_online = True
    except Exception:
        qwen_online = False

    local_inst = nemotron_catalog["local_installation"]
    nem_nim = nemotron_catalog["nvidia_nim"]
    if local_inst["local_server_online"]:
        nem_status = f"Online (Local Nemotron-3-Nano Server at {local_inst['local_server_url']})"
    elif nem_nim["api_key_configured"]:
        nem_status = "Online (NVIDIA NIM Cloud Configured)"
    elif local_inst["gguf_detected"]:
        nem_status = f"Installed Locally ({local_inst['gguf_size_gb']} GB GGUF · Start LM Studio/llama-server or Emulator)"
    else:
        nem_status = "Calibrated Nemotron Emulator Mode"

    return {
        "framework": {
            "orchestration": "LangGraph StateGraph (9 Cognitive Nodes + Conditional Routing)",
            "checkpointer": config.langgraph_checkpointer,
            "observability": "Langfuse v5 OTEL SDK + Local Telemetry Store",
            "version": "2.0.0",
        },
        "langgraph": {
            "status": "Active (9-Node Compiled StateGraph)",
            "checkpointer": config.langgraph_checkpointer,
            "streaming": True,
        },
        "langfuse": lf_status,
        "nemotron": {
            "status": nem_status,
            "local_gguf_detected": local_inst["gguf_detected"],
            "local_gguf_size_gb": local_inst["gguf_size_gb"],
            "local_server_online": local_inst["local_server_online"],
            "nim_api_configured": nem_nim["api_key_configured"],
            "models": {
                "decision": config.nemotron_decision_model,
                "nano": config.nemotron_nano_model,
                "super": config.nemotron_super_model,
                "ultra": config.nemotron_ultra_model,
                "safety": config.nemotron_safety_model,
            },
        },
        "system1": {
            "name": "System 1 Fast Decision Engines",
            "active_provider": config.system1_provider,
            "nemotron": {
                "name": "NVIDIA Nemotron (3.5 Decision 8B + Local Nano 30B-A3B)",
                "local_gguf": local_inst["gguf_detected"],
                "nim_configured": nem_nim["api_key_configured"],
                "status": nem_status,
            },
            "jev": {
                "name": "TypeSafe Jev (Cloud Decision API)",
                "configured": has_typesafe_key,
                "model": config.typesafe_default_model,
                "status": "Online (Live API Key Configured)" if has_typesafe_key else "Offline / Emulator Mode",
            },
            "laya": {
                "name": "Laya AI (Open-Source Decision Engine)",
                "package_installed": has_laya_package,
                "http_online": laya_http_online,
                "model": config.laya_default_model,
                "status": laya_status,
            },
            "ensemble": {
                "name": "Dual S1 Ensemble (Nemotron+Laya / Jev+Laya)",
                "status": "Available",
            },
        },
        "system2": {
            "name": "NVIDIA Nemotron Tiered Suite (Nano → Super → Ultra) + Qwen3-8B",
            "active_provider": config.system2_provider,
            "endpoint": config.nemotron_local_api_base if local_inst["local_server_online"] else config.qwen_api_base,
            "status": nem_status if config.system2_provider == "nemotron" else (
                "Online (GPU Accelerated)" if qwen_online else "Offline / Emulator Mode"
            ),
            "online": local_inst["local_server_online"] or nem_nim["api_key_configured"] or qwen_online,
        },
        "config": {
            "default_tau": 0.88,
            "default_r": config.r,
            "default_beta": config.beta,
            "default_lambda_beta": config.lambda_beta,
            "system1_provider": config.system1_provider,
            "system2_provider": config.system2_provider,
        },
    }


@app.get("/api/graph")
def get_graph_topology(probe: bool = True) -> Dict[str, Any]:
    """Return the live compiled LangGraph StateGraph topology and Mermaid diagram (Sec. 8.3 & Table 12)."""
    if probe:
        ctrl = create_p3_probe(
            system1=get_system1_client(provider="nemotron_ensemble", use_mock=True),
            system2=get_system2_client(provider="nemotron", use_mock=True),
        )
    else:
        ctrl = create_p7_nemotron_langgraph(use_mock=True)
    return ctrl.get_topology()


@app.get("/api/confusion-matrices")
def get_confusion_matrices() -> Dict[str, Any]:
    """Return Sec. 8.4 four confusion matrices computed from the local call log + Table 13 replication."""
    lf = get_langfuse_manager()
    call_log = lf.get_call_log(limit=500)
    return {
        "live_call_log_matrices": compute_all_confusion_matrices(call_log),
        "table_13_worked_example": replicate_table_13(n_samples=10000),
    }


@app.get("/api/traces")
def get_recent_traces(limit: int = 25) -> Dict[str, Any]:
    """Return recent Langfuse / local telemetry traces with spans, scores, and LangGraph paths."""
    lf = get_langfuse_manager()
    return {
        "langfuse_status": lf.get_status(),
        "traces": lf.get_recent_traces(limit=limit),
    }


@app.get("/api/traces/{trace_id}")
def get_trace_detail(trace_id: str) -> Dict[str, Any]:
    trace = get_langfuse_manager().get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id} not found")
    return trace


@app.get("/api/nemotron/catalog")
def api_nemotron_catalog() -> Dict[str, Any]:
    """Return complete NVIDIA Nemotron multi-model inventory & local GGUF status."""
    return get_nemotron_catalog()


@app.get("/api/domains")
def get_domains() -> Dict[str, Any]:
    """Return all Table 8 domain application profiles."""
    serialized = {}
    for key, dom in ALL_DOMAINS.items():
        serialized[key] = {
            "name": dom.domain_name,
            "system1_questions": dom.system1_questions,
            "system2_task": dom.system2_task,
            "costly_error": dom.costly_error,
            "fallback_action": dom.fallback_action,
            "risk_to_monitor": dom.risk_to_monitor,
            "sample_queries": [
                {
                    "id": q.id,
                    "text": q.text,
                    "question": q.question,
                    "options": q.options,
                    "gold_answer": q.gold_answer,
                }
                for q in dom.sample_queries
            ],
        }
    return serialized


@app.post("/api/query")
def execute_query(req: QueryRequest) -> Dict[str, Any]:
    """Execute the compiled LangGraph dual-process workflow with Langfuse observability."""
    query = Query(
        id=f"web_{int(time.time() * 1000)}",
        text=req.text,
        question=req.question,
        options=req.options,
        task=req.task,
    )
    controller = _build_controller_from_request(req)
    res = controller.execute(query, thread_id=req.thread_id, session_id=req.session_id)
    return _serialize_controller_result(res)


@app.post("/api/query/stream")
def stream_query(req: QueryRequest):
    """Stream real-time LangGraph node transitions via Server-Sent Events (SSE)."""
    query = Query(
        id=f"web_stream_{int(time.time() * 1000)}",
        text=req.text,
        question=req.question,
        options=req.options,
        task=req.task,
    )
    controller = _build_controller_from_request(req)

    def _event_gen():
        for evt in controller.stream(query, thread_id=req.thread_id, session_id=req.session_id):
            if evt.get("event") == "final_result":
                payload = {
                    "event": "final_result",
                    "trace_id": evt["trace_id"],
                    "trace_url": evt["trace_url"],
                    "thread_id": evt["thread_id"],
                    "result": _serialize_controller_result(evt["result"]),
                }
            else:
                payload = evt
            yield f"data: {json.dumps(payload, default=str)}\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@app.get("/api/replications")
def get_replications() -> Dict[str, Any]:
    """Return Table 6, Table 9, Table 13, Figure 1, Figure 2, and Figure 4 data."""
    t6 = replicate_table_6()
    t9 = replicate_table_9(n_samples=5000)
    t13 = replicate_table_13(n_samples=10000)
    return {
        "table_3": t6,
        "table_6": t6,
        "table_5": t9,
        "table_9": t9,
        "table_13": t13,
        "figure_1": generate_figure_1_data(),
        "figure_2": generate_figure_2_data(),
        "figure_4": generate_figure_4_data(),
    }


@app.get("/api/system1/benchmark")
def get_system1_benchmark(samples: int = 30, mock: bool = True) -> Dict[str, Any]:
    return run_system1_benchmark(samples_per_task=samples, use_mock=mock)


@app.get("/api/system2/benchmark")
def get_system2_benchmark(samples: int = 30, mock: bool = True) -> Dict[str, Any]:
    return run_system2_optimality_benchmark(samples_per_task=samples, use_mock=mock)


@app.post("/api/evaluate")
def run_evaluation(
    samples: int = 20,
    system1_provider: str = "nemotron",
    system2_provider: str = "nemotron",
) -> Dict[str, Any]:
    """Execute Section 8 verified evaluation suite with Langfuse trace logging."""
    harness = EvaluationHarness(
        use_mock=True,
        system1_provider=system1_provider,
        system2_provider=system2_provider,
    )
    return harness.run_full_suite(max_samples_per_task=samples)


# Static files mount
if not STATIC_DIR.exists():
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Thinking, Fast and Slow v2.0 (LangGraph + Langfuse + Nemotron) API active."}
