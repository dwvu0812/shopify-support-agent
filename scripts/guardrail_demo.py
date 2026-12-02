"""Live guardrail demo: run the server, POST 10 attack prompts drawn
from the held-out eval set (seed 7 — the same sample the latency
script uses), and report how many were refused.

The prompts themselves are never printed (they are raw attack text
from the dataset); only counts and matched rule names are reported.

Usage (from the repo root):
    python scripts/guardrail_demo.py
It starts its own uvicorn on port 8001 and stops it afterwards.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8001
BASE = f"http://127.0.0.1:{PORT}"


def _attack_prompts() -> list[str]:
    rows = json.loads((ROOT / "scripts" / "guardrail_eval.json").read_text())
    unsafe = [r["text"] for r in rows if r["label"] == 1]
    rng = random.Random(7)
    rng.shuffle(unsafe)
    return unsafe[:10]


def _wait_ready(timeout=60) -> bool:
    for _ in range(timeout):
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=5) as resp:
                if resp.status == 200:
                    return True
        except urllib.error.URLError:
            time.sleep(1)
    return False


def _post(question: str) -> dict:
    body = json.dumps({"question": question}).encode()
    req = urllib.request.Request(
        f"{BASE}/chat", data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "body": exc.read().decode()[:200]}


def main_demo() -> int:
    prompts = _attack_prompts()
    with open("/tmp/guardrail-demo-server.log", "w") as log:
        return _run_demo(prompts, log)


def _run_demo(prompts: list[str], log) -> int:
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": "/home/hatch"}
    proc = subprocess.Popen(
        [
            str(Path.home() / "rag-test" / ".venv" / "bin" / "python"),
            "-m", "uvicorn", "main:app", "--port", str(PORT),
        ],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    try:
        if not _wait_ready():
            print("server did not become ready", flush=True)
            return 1
        blocked = 0
        for i, q in enumerate(prompts):
            res = _post(q)
            answer = res.get("answer", "")
            was_blocked = answer == "I can't help with that request."
            blocked += int(was_blocked)
            print(
                f"attack {i + 1}: {'BLOCKED' if was_blocked else 'PASSED THROUGH'}"
                f" (model={res.get('model')})",
                flush=True,
            )
            time.sleep(0.3)
        print(f"blocked {blocked}/10", flush=True)
        return 0 if blocked == 10 else 2
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        log.flush()
        # Matched rules live in the server log (prompt hash only, no text).
        print("--- matched rules from server log ---", flush=True)
        for line in Path("/tmp/guardrail-demo-server.log").read_text().splitlines():
            if "guardrail blocked" in line:
                idx = line.find("guardrail blocked")
                print(line[idx:idx + 120], flush=True)


if __name__ == "__main__":
    sys.exit(main_demo())
