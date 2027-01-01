# Thinking, Fast and Slow (v2.0 — LangGraph × Langfuse × NVIDIA Nemotron)

Dual-process cognitive decision system rebuilt on **LangGraph (`StateGraph`)**, **Langfuse (v5 OTEL Tracing & Scoring)**, and the **NVIDIA Nemotron Multi-Model Suite** (auto-detecting local `NVIDIA-Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf`, plus Nemotron Decision 8B, Super 120B-A12B, Ultra 550B-A55B, and Safety 4B).

## Quick Start (1 Step)

```bash
python start.py
```

This launches the dashboard at `http://127.0.0.1:8000` and opens it in your browser automatically.

- To also auto-launch your local `NVIDIA-Nemotron-3-Nano-30B-A3B` GGUF via `llama-server`:
  ```bash
  python start.py --local-llm
  ```
- To launch **LangSmith Studio** (visual LangGraph node debugger & time-travel UI at `http://127.0.0.1:2024`):
  ```bash
  python start.py --studio
  ```
- Optional cloud keys (see `.env.example`): add `NVIDIA_API_KEY` for Nemotron NIM models and `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` for live Langfuse Cloud tracing. Without them, local telemetry + calibrated fallbacks work out of the box.

## Run Tests

```bash
pytest tests/ -q
```
