"""
One-step launcher for Think Fast, Slow (v2.0 — LangGraph + Langfuse + NVIDIA Nemotron).

Usage:
    python start.py
"""

import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

from think_fast_slow.config import config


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


def main() -> None:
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
