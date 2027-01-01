"""
One-step launcher for Think Fast, Slow (v2.0 — LangGraph + Langfuse + NVIDIA Nemotron).

Usage:
    python start.py              # Launch Web Dashboard (http://127.0.0.1:8000)
    python start.py --local-llm  # Also auto-start local Nemotron-3-Nano GGUF server
    python start.py --studio     # Launch LangSmith Studio Agent Server (http://127.0.0.1:2024)
"""

import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from think_fast_slow.config import config

STUDIO_LANGGRAPH_EXE = Path(r"F:\My Drive\LangSmith_Studio_AntiGravity\.venv\Scripts\langgraph.exe")


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def _maybe_start_local_nemotron() -> subprocess.Popen | None:
    """Auto-start local llama-server with installed Nemotron-3-Nano GGUF if no local server is running."""
    if _port_open("127.0.0.1", 1234):
        print("[OK] Local LM Studio / Nemotron server detected on http://127.0.0.1:1234/v1")
        return None
    if _port_open("127.0.0.1", 8088):
        print("[OK] Local llama-server detected on http://127.0.0.1:8088/v1")
        return None

    gguf = Path(config.nemotron_local_gguf_path)
    llama_exe = Path(config.llama_server_path)
    if "--local-llm" in sys.argv and gguf.exists() and llama_exe.exists():
        print(f"[+] Starting local Nemotron-3-Nano via llama-server on port 1234 ({gguf.name})...")
        return subprocess.Popen(
            [
                str(llama_exe),
                "-m",
                str(gguf),
                "-ngl",
                "99",
                "--host",
                "127.0.0.1",
                "--port",
                "1234",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return None


def _find_free_port(preferred: tuple[int, ...] = (2024, 2026, 2028, 2030, 8123)) -> int:
    """Return the first port that can actually bind on 127.0.0.1 (handles Windows reserved/bound ports)."""
    for port in preferred:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_langsmith_studio() -> None:
    """Launch LangSmith Studio Agent Server using the installed LangSmith_Studio_AntiGravity venv."""
    project_root = Path(__file__).resolve().parent
    config_file = project_root / "langgraph.json"
    if not STUDIO_LANGGRAPH_EXE.exists():
        raise FileNotFoundError(f"LangGraph CLI not found at {STUDIO_LANGGRAPH_EXE}")

    port = _find_free_port()
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        if idx + 1 < len(sys.argv):
            port = int(sys.argv[idx + 1])

    env = os.environ.copy()
    # Pre-load LangSmith Studio .env (for LANGSMITH_API_KEY / LANGSMITH_TRACING) before langgraph dev starts
    studio_env_file = Path(r"F:\My Drive\LangSmith_Studio_AntiGravity\.env")
    try:
        from dotenv import dotenv_values

        if studio_env_file.exists():
            for k, v in dotenv_values(studio_env_file).items():
                if v and not env.get(k):
                    env[k] = v
        local_env_file = project_root / ".env"
        if local_env_file.exists():
            for k, v in dotenv_values(local_env_file).items():
                if v:
                    env[k] = v
    except Exception:
        pass
    env["PYTHONPATH"] = str(project_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        str(STUDIO_LANGGRAPH_EXE),
        "dev",
        "--no-reload",
        "--allow-blocking",
        "--config",
        str(config_file),
        "--port",
        str(port),
    ]
    if "--no-browser" in sys.argv:
        cmd.append("--no-browser")

    print(f"[+] Launching LangSmith Studio Agent Server on http://127.0.0.1:{port} ...")
    subprocess.run(cmd, cwd=str(project_root), env=env, check=True)


def main() -> None:
    if "--studio" in sys.argv:
        _run_langsmith_studio()
        return

    host, port = "127.0.0.1", 8000
    url = f"http://{host}:{port}"

    llm_proc = _maybe_start_local_nemotron()

    def _open_browser() -> None:
        time.sleep(1.2)
        webbrowser.open(url)

    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open_browser, daemon=True).start()

    print(f"[+] Starting Think Fast, Slow v2.0 (LangGraph + Langfuse + Nemotron) at {url}")
    try:
        import uvicorn
        from think_fast_slow.web.server import app

        uvicorn.run(app, host=host, port=port)
    finally:
        if llm_proc is not None:
            llm_proc.terminate()


if __name__ == "__main__":
    main()
