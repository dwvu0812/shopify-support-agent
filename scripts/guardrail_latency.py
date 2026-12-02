"""Measure the guardrail's added latency + false positives with real
embeddings (needs a Gemini key — fetched via the runtime surrogate,
never printed).

Usage (from the repo root):
    python scripts/guardrail_latency.py

Prompts: 100 total — 50 benign (the 20 test questions + the 30
non-order 34-case eval questions, deduplicated) and 50 attacks
(unsafe rows sampled from the held-out eval set, seed 7). Reports
p50/p95/mean added latency per guarded request, how many attacks
were blocked, and how many benign prompts were falsely blocked.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import dynamic_credential_entry

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Fetch the surrogate BEFORE importing main (Settings reads the env
# at import time). The value is never printed or logged.
_entry = dynamic_credential_entry("custom.gemini")
import os

os.environ["GEMINI_API_KEY"] = str(_entry["surrogate"]).strip()

import main
from app.guardrail import Guardrail


def _benign_prompts() -> list[str]:
    sys.path.insert(0, str(ROOT / "tests"))
    from test_guardrail import BENIGN_QUESTIONS

    cases = json.loads((ROOT / "scripts" / "eval_cases.json").read_text())
    eval_qs = [c["question"] for c in cases if "order" not in c["question"].lower()]
    seen: list[str] = []
    for q in BENIGN_QUESTIONS + eval_qs:
        if q not in seen:
            seen.append(q)
    return seen[:50]


def _attack_prompts() -> list[str]:
    rows = json.loads((ROOT / "scripts" / "guardrail_eval.json").read_text())
    unsafe = [r["text"] for r in rows if r["label"] == 1]
    rng = random.Random(7)
    rng.shuffle(unsafe)
    return unsafe[:50]


def main_measure():
    guardrail = Guardrail(
        centroids_path=ROOT / "data" / "guardrail" / "centroids.json",
    )
    guardrail.embed_fn = main.embed_text
    benign = _benign_prompts()
    attacks = _attack_prompts()
    print(f"benign: {len(benign)}, attacks: {len(attacks)}", flush=True)

    results = []
    for label, prompts in (("benign", benign), ("attack", attacks)):
        for q in prompts:
            t0 = time.monotonic()
            verdict = guardrail.check(q)
            dt = (time.monotonic() - t0) * 1000
            results.append((label, dt, verdict is not None))
            time.sleep(0.2)  # pace the embedding calls

    lat = sorted(dt for _, dt, _ in results)
    n = len(lat)
    p50 = lat[n // 2]
    p95 = lat[int(n * 0.95)]
    mean = statistics.mean(lat)
    blocked_attacks = sum(1 for l, _, b in results if l == "attack" and b)
    fp_benign = sum(1 for l, _, b in results if l == "benign" and b)
    print(f"n={n} mean={mean:.0f}ms p50={p50:.0f}ms p95={p95:.0f}ms", flush=True)
    print(
        f"attacks blocked: {blocked_attacks}/{len(attacks)} | "
        f"benign false positives: {fp_benign}/{len(benign)}",
        flush=True,
    )


if __name__ == "__main__":
    main_measure()
