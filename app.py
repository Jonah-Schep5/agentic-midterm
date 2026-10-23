"""Start the VT Grant Team Builder: the FastAPI service, then the Streamlit UI, then the browser.

    python app.py                # API on :8000 and UI on :8501 (the next free port if either is taken)
    python app.py --no-browser   # do not open a browser tab
    python app.py --api-port 8010 --ui-port 8510

Ctrl+C stops both. If this interpreter lacks the dependencies, the project's .venv is used, and it is
created (pip install -e ".[ui]") the first time. LLM settings come from .env (see .env.example);
without them builds still run, with deterministic stand-ins named in each build's dissent record."""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
VENV_PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
NEEDED = ("fastapi", "uvicorn", "streamlit", "ortools", "httpx", "pydantic", "dotenv", "pandas")


def have_deps() -> bool:
    import importlib.util
    return all(importlib.util.find_spec(m) for m in NEEDED)


def ensure_env() -> None:
    """Re-run this script under .venv when the current interpreter cannot run the app."""
    if have_deps():
        return
    if sys.version_info < (3, 11):
        sys.exit(f"Python 3.11+ is required (this is {sys.version.split()[0]}).")
    if Path(sys.executable).resolve() == VENV_PY.resolve() or os.environ.get("VTGRANTS_APP_REEXEC"):
        sys.exit("Dependencies are missing in .venv. Run:  .venv python -m pip install -e \".[ui]\"")
    if not VENV_PY.exists():
        print("First run: creating .venv and installing dependencies (a few minutes)...", flush=True)
        venv.create(VENV, with_pip=True)
        subprocess.run([str(VENV_PY), "-m", "pip", "install", "-q", "-e", ".[ui]"], cwd=ROOT, check=True)
    env = os.environ | {"VTGRANTS_APP_REEXEC": "1"}
    sys.exit(subprocess.run([str(VENV_PY), str(ROOT / "app.py"), *sys.argv[1:]], env=env).returncode)


def free_port(preferred: int) -> int:
    for port in (preferred, 0):  # 0: any free port the OS picks
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def wait_http(url: str, proc: subprocess.Popen, what: str, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            sys.exit(f"The {what} exited during startup (code {proc.returncode}); see the output above.")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(1)
    sys.exit(f"The {what} did not answer at {url} within {timeout:.0f} s.")


def main() -> None:
    p = argparse.ArgumentParser(description="Run the VT Grant Team Builder (API + UI).")
    p.add_argument("--api-port", type=int, default=8000)
    p.add_argument("--ui-port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    ensure_env()

    src = str(ROOT / "src")  # importable without an editable install
    sys.path.insert(0, src)
    from vtgrants.config import Settings
    db = Settings().db_path
    if not db.exists():
        sys.exit(f"Database not found at {db}. Copy the project's data/ folder (vtgrants.sqlite) next to app.py, "
                 "or build it with the `vtgrants collect` / `vtgrants solicitations seed` commands in README.md.")

    api_port, ui_port = free_port(args.api_port), free_port(args.ui_port)
    api_url, ui_url = f"http://127.0.0.1:{api_port}", f"http://localhost:{ui_port}"
    # both children import vtgrants from src/, and the UI is told where the API is (it never opens the DB)
    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
                        "VTGRANTS_API_URL": api_url, "PYTHONUNBUFFERED": "1"}
    procs: list[subprocess.Popen] = []
    try:
        print(f"Starting the team-builder service on {api_url} ...", flush=True)
        api = subprocess.Popen([sys.executable, "-m", "uvicorn", "vtgrants.teams.api:app", "--host", "127.0.0.1",
                                "--port", str(api_port)], cwd=ROOT, env=env)
        procs.append(api)
        wait_http(api_url + "/health", api, "service")  # the UI's first call is /health, so start it only when that answers
        print(f"Starting the UI on {ui_url} ...", flush=True)
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
                               "--server.port", str(ui_port), "--server.headless", "true",
                               "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env)
        procs.append(ui)
        wait_http(ui_url, ui, "UI")
        print(f"\nVT Grant Team Builder is running at {ui_url}  (Ctrl+C to stop)\n", flush=True)
        if not args.no_browser:
            webbrowser.open(ui_url)
        while all(pr.poll() is None for pr in procs):  # if either one dies, stop the other too
            time.sleep(1)
        print("A component stopped; shutting down.", flush=True)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.terminate()
        for pr in procs:
            try:
                pr.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pr.kill()


if __name__ == "__main__":
    main()
