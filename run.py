"""Start Nibble (API + website) with one command.

    python run.py              # start both, open the browser
    python run.py --no-browser # start both, don't open the browser

Press Ctrl+C to stop both. Uses only the Python standard library, so any Python 3.10+
works; the backend itself runs in backend/.venv.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"
WINDOWS = os.name == "nt"
VENV_PY = BACKEND / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")

API_PORT = 8000
WEB_PORT = 5173
# 127.0.0.1, not "localhost": on Windows localhost resolves to IPv6 (::1) first, which the
# API does not listen on, costing ~2 s per request.
API_URL = f"http://127.0.0.1:{API_PORT}"
WEB_URL = f"http://localhost:{WEB_PORT}"


def fail(msg: str) -> None:
    print(f"\n[nibble] {msg}\n")
    sys.exit(1)


def port_in_use(port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def check_setup() -> str:
    if not VENV_PY.exists():
        activate = r".venv\Scripts\activate" if WINDOWS else "source .venv/bin/activate"
        fail(
            "Backend not installed. Run once:\n"
            "  cd backend\n  python -m venv .venv\n"
            f"  {activate}\n"
            "  pip install -r requirements-dev.txt"
        )
    npm = shutil.which("npm.cmd" if WINDOWS else "npm") or shutil.which("npm")
    if not npm:
        fail("Node.js/npm not found. Install Node 22.22+ from https://nodejs.org")
    if not (FRONTEND / "node_modules").exists():
        print("[nibble] Installing frontend packages (first run only)...")
        subprocess.run([npm, "install"], cwd=FRONTEND, check=True)
    for port, what in ((API_PORT, "API"), (WEB_PORT, "website")):
        if port_in_use(port):
            fail(
                f"Port {port} ({what}) is already in use - Nibble may already be running.\n"
                f"Close the other window, or find it with:  netstat -ano | findstr :{port}"
            )
    return npm


def pipe_output(proc: subprocess.Popen, tag: str) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{tag}] {line.rstrip()}", flush=True)


def start(cmd: list[str], cwd: Path, tag: str, env: dict | None = None) -> subprocess.Popen:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0,
        start_new_session=not WINDOWS,
    )
    threading.Thread(target=pipe_output, args=(proc, tag), daemon=True).start()
    return proc


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if WINDOWS:  # npm starts node as a child: kill the whole tree
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], check=False, capture_output=True
        )
    else:
        os.killpg(proc.pid, signal.SIGTERM)


def wait_until_up(url: str, procs: list[subprocess.Popen], timeout: float = 180) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(p.poll() is not None for p in procs):
            return False
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Nibble API and website.")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser")
    args = parser.parse_args()

    npm = check_setup()
    print("[nibble] Starting the API (loading models, ~10 s) and the website...")
    api = start(
        [
            str(VENV_PY),
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(API_PORT),
        ],
        BACKEND,
        "api",
    )
    web = start(
        [npm, "run", "dev", "--", "--port", str(WEB_PORT), "--strictPort"],
        FRONTEND,
        "web",
        env={"VITE_API_URL": API_URL},
    )
    procs = [api, web]

    try:
        ready = wait_until_up(f"{API_URL}/api/health", procs) and wait_until_up(
            f"http://127.0.0.1:{WEB_PORT}/", procs
        )
        if not ready:
            print("\n[nibble] Something failed to start - see the [api]/[web] lines above.")
            return
        print(
            f"\n[nibble] ============================================\n"
            f"[nibble]  Nibble is running:  {WEB_URL}\n"
            f"[nibble]  API docs:           {API_URL}/docs\n"
            f"[nibble]  Press Ctrl+C to stop both.\n"
            f"[nibble] ============================================\n",
            flush=True,
        )
        if not args.no_browser:
            webbrowser.open(WEB_URL)
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
        print("\n[nibble] One of the servers stopped - see the lines above.")
    except KeyboardInterrupt:
        print("\n[nibble] Stopping...")
    finally:
        for p in procs:
            stop(p)
        print("[nibble] Stopped.")


if __name__ == "__main__":
    main()
