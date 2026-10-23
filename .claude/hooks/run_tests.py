"""Stop hook: keep a coding agent working until the test suite passes (design doc, "Build-time
guardrails"). Exit 2 sends the failure back to the agent; stop_hook_active prevents a loop."""
import json
import os
import subprocess
import sys
from pathlib import Path

event = json.load(sys.stdin) if not sys.stdin.isatty() else {}
if event.get("stop_hook_active"):
    sys.exit(0)
root = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))
py = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
r = subprocess.run([str(py if py.exists() else sys.executable), "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"],
                   cwd=root, capture_output=True, text=True, timeout=900)
if r.returncode != 0:
    sys.stderr.write("The test suite is failing; fix the code (tests and plants.py are read-only):\n"
                     + r.stdout[-3000:])
    sys.exit(2)
