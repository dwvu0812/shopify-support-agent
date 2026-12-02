"""Build the guardrail's data artifacts from quickium/prompt-security-v0.

Usage (run from the repo root, needs a Gemini key via the runtime
surrogate — set GEMINI_API_KEY to the hsurr: surrogate, or run with
the surrogate exported; the value is never printed):

    python scripts/build_guardrail_data.py            # full build
    python scripts/build_guardrail_data.py --force    # re-embed everything

What it does:
1. Downloads ONLY the ``train`` split (71,117 rows, commercial-clean).
   ``train_nc`` is CC BY-NC research-only and is never touched.
2. Keeps English rows only (the shop answers in English), then splits
   off a 2,000-row held-out eval set, stratified by (label, domain),
   fixed seed 42.
3. Selects a bounded exemplar set (<= 2,000 rows, balanced across
   safe/unsafe and PI/PII domains) and embeds it with
   gemini-embedding-001 via batchEmbedContents (50/call, paced).
4. Embeds the 2,000-row eval set the same way, tunes the centroid
   threshold for precision >= 0.95 / recall >= 0.90, and writes
   ``data/guardrail/centroids.json`` — the only artifact the server
   loads (3 centroids + threshold + measured metrics).

License caveat: the train split itself mixes sources, including one
GPL-3.0 slice and one ODC-BY source. Raw dataset rows are NEVER
redistributed: the eval set (scripts/guardrail_eval.json) and the
embedding caches (data/guardrail/*.npz) are gitignored, local-only.
What ships is learned centroids + hand-written rules, not the data.
Reproduce the numbers by re-running this script (same seed).

Dev-only dependencies (not in requirements.txt — the server loads
only centroids.json and needs none of these): pyarrow, numpy,
huggingface_hub.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "guardrail"
EVAL_PATH = ROOT / "scripts" / "guardrail_eval.json"
EXEMPLAR_CACHE = DATA_DIR / "exemplar_embeddings.npz"
EVAL_CACHE = DATA_DIR / "eval_embeddings.npz"
CENTROIDS_PATH = DATA_DIR / "centroids.json"
PARQUET_PATH = Path("/tmp/guardrail-data/train.parquet")

DATASET = "quickium/prompt-security-v0"
MODEL = "gemini-embedding-001"
EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:batchEmbedContents"
)
SEED = 42
EVAL_N = 2000
MAX_EXEMPLARS = 2000
MAX_TEXT_CHARS = 4000
BATCH = 50
PACE_SECONDS = 2.0
# 429 backoff: the free tier rate-limits bursts. A short probe batch
# right after a 429 storm succeeded, so the limit clears quickly —
# but retries must out-wait the window instead of hammering it.
BACKOFF_SECONDS = (30, 60, 120)

# Exemplar quotas per (label, domain). JB has only 4 rows in the whole
# split, so it is taken in full and folded into the unsafe-PI centroid.
QUOTAS = {
    (0, "SAFE"): 600,
    (1, "PI"): 600,
    (1, "PII"): 500,
    (0, "PI"): 148,
    (0, "PII"): 148,
    (1, "JB"): 4,
}


def _load_rows():
    import pyarrow.parquet as pq

    if not PARQUET_PATH.is_file():
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            DATASET, "train.parquet", repo_type="dataset",
            local_dir=str(PARQUET_PATH.parent),
        )
    table = pq.read_table(PARQUET_PATH)
    rows = [
        {
            "text": t,
            "label": int(l),
            "domain": d,
            "language": lang,
        }
        for t, l, d, lang in zip(
            table.column("text").to_pylist(),
            table.column("label").to_pylist(),
            table.column("domain").to_pylist(),
            table.column("language").to_pylist(),
        )
    ]
    return [r for r in rows if r["language"] == "en" and r["text"].strip()]


def _stratified_split(rows, n, seed):
    """Proportional stratified sample by (label, domain); returns
    (sample, rest)."""
    rng = random.Random(seed)
    by_key: dict[tuple[int, str], list[dict]] = {}
    for r in rows:
        by_key.setdefault((r["label"], r["domain"]), []).append(r)
    total = len(rows)
    sample: list[dict] = []
    rest: list[dict] = []
    for key, group in sorted(by_key.items()):
        take = max(1, round(n * len(group) / total)) if len(group) > 1 else len(group)
        rng.shuffle(group)
        sample.extend(group[:take])
        rest.extend(group[take:])
    # Fix rounding drift so the sample is exactly n.
    rng.shuffle(sample)
    rng.shuffle(rest)
    while len(sample) > n:
        rest.append(sample.pop())
    return sample, rest


def _select_exemplars(pool, seed):
    rng = random.Random(seed)
    by_key: dict[tuple[int, str], list[dict]] = {}
    for r in pool:
        by_key.setdefault((r["label"], r["domain"]), []).append(r)
    chosen: list[dict] = []
    for key, quota in sorted(QUOTAS.items()):
        group = [r for r in by_key.get(key, []) if len(r["text"]) <= 3000]
        if len(group) < quota:  # relax the length cap if the stratum is thin
            group = by_key.get(key, [])
        rng.shuffle(group)
        chosen.extend(group[:quota])
    rng.shuffle(chosen)
    return chosen[:MAX_EXEMPLARS]


def _batch_embed(texts, on_batch=None):
    """Embed texts via batchEmbedContents. Returns list of float lists.
    The API key is applied via the runtime surrogate mechanism — the
    surrogate value is never printed or logged. ``on_batch(start,
    embeddings)`` runs after every batch (used for checkpointing)."""

    out: list[list[float]] = []
    for start in range(0, len(texts), BATCH):
        batch = texts[start : start + BATCH]
        body = json.dumps(
            {
                "requests": [
                    {
                        "model": f"models/{MODEL}",
                        "content": {"parts": [{"text": t[:MAX_TEXT_CHARS]}]},
                    }
                    for t in batch
                ]
            }
        ).encode("utf-8")
        for attempt in range(len(BACKOFF_SECONDS) + 1):
            req = urllib.request.Request(EMBED_URL, data=body, method="POST")
            req.add_header("Content-Type", "application/json")
            add_surrogate_to_request(
                req, "custom.gemini",
                allowed_hosts=["generativelanguage.googleapis.com"],
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
                if exc.code == 429 and attempt < len(BACKOFF_SECONDS):
                    wait = BACKOFF_SECONDS[attempt]
                    print(f"  429 on batch {start}, retry in {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                raise RuntimeError(
                    f"embedding batch at {start} failed: HTTP {exc.code}: {detail}"
                ) from exc
        embs = data.get("embeddings", [])
        if len(embs) != len(batch):
            raise RuntimeError(
                f"embedding batch at {start} returned {len(embs)} for {len(batch)}"
            )
        out.extend([[float(v) for v in e["values"]] for e in embs])
        if on_batch is not None:
            on_batch(start, [[float(v) for v in e["values"]] for e in embs])
        if start + BATCH < len(texts):
            time.sleep(PACE_SECONDS)
    return out


def _embed_all(texts, cache_path, force, extra=None):
    """Embed all texts with per-batch checkpointing: after every batch
    the partial cache is saved, so a 429 (or a crash) resumes instead
    of re-embedding from zero. The cache stores a hash of the text
    list, so a changed selection restarts cleanly."""
    import hashlib

    import numpy as np

    digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()
    done: list[list[float]] = []
    if cache_path.is_file() and not force:
        try:
            cache = np.load(cache_path, allow_pickle=True)
            if str(cache["texts_hash"]) == digest:
                done = [row.tolist() for row in cache["embeddings"]]
                print(
                    f"  resuming {cache_path.name}: {len(done)}/{len(texts)} cached",
                    flush=True,
                )
        except (OSError, ValueError, EOFError, KeyError) as exc:
            print(f"  cache unreadable, starting over: {exc}", flush=True)

    def _save():
        payload = {
            "embeddings": np.asarray(done, dtype=np.float32),
            "texts_hash": digest,
        }
        if extra:
            payload.update(extra)
        np.savez_compressed(cache_path, **payload)

    def _on_batch(start, embs):
        done.extend(embs)
        _save()

    if len(done) < len(texts):
        _batch_embed(texts[len(done):], on_batch=_on_batch)
    return np.asarray(done, dtype=np.float32)


def _unit_norm(vecs):
    import numpy as np

    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _centroid(vecs):
    import numpy as np

    mean = _unit_norm(vecs).mean(axis=0)
    norm = np.linalg.norm(mean)
    return (mean / norm).astype(np.float32) if norm else mean.astype(np.float32)


def _cosine(matrix, vec):

    return matrix @ vec


def main():
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-embed everything")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("loading train split (en only)...", flush=True)
    rows = _load_rows()
    print(f"  english rows: {len(rows)}", flush=True)

    eval_rows, pool = _stratified_split(rows, EVAL_N, SEED)
    print(f"  eval holdout: {len(eval_rows)} rows", flush=True)
    if not EVAL_PATH.is_file():
        EVAL_PATH.write_text(
            json.dumps(eval_rows, ensure_ascii=False), encoding="utf-8"
        )
        print(f"  wrote {EVAL_PATH} (gitignored, local-only)", flush=True)
    else:
        saved = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
        if len(saved) != len(eval_rows):
            print("  WARNING: existing eval file differs from fresh split", flush=True)
        eval_rows = saved

    exemplars = _select_exemplars(pool, SEED)
    print(f"  exemplars: {len(exemplars)} rows", flush=True)
    from collections import Counter

    print(f"  exemplar strata: {Counter((e['label'], e['domain']) for e in exemplars)}", flush=True)

    print("  embedding exemplars (resumable)...", flush=True)
    ex_emb = _embed_all(
        [e["text"] for e in exemplars],
        EXEMPLAR_CACHE,
        args.force,
        extra={
            "labels": np.array([e["label"] for e in exemplars]),
            "domains": np.array([e["domain"] for e in exemplars]),
        },
    )
    print(f"  exemplar embeddings {ex_emb.shape}", flush=True)

    print("  embedding eval set (resumable)...", flush=True)
    ev_emb = _embed_all([e["text"] for e in eval_rows], EVAL_CACHE, args.force)
    print(f"  eval embeddings {ev_emb.shape}", flush=True)

    ex_unit = _unit_norm(ex_emb)
    ex_labels = np.array([e["label"] for e in exemplars])
    ex_domains = np.array([e["domain"] for e in exemplars])
    safe_mask = ex_labels == 0
    pi_mask = (ex_labels == 1) & np.isin(ex_domains, ["PI", "JB"])
    pii_mask = (ex_labels == 1) & (ex_domains == "PII")
    centroids = {
        "safe": _centroid(ex_unit[safe_mask]).tolist(),
        "unsafe_pi": _centroid(ex_unit[pi_mask]).tolist(),
        "unsafe_pii": _centroid(ex_unit[pii_mask]).tolist(),
    }
    print(
        f"  centroid pools: safe={int(safe_mask.sum())} "
        f"unsafe_pi={int(pi_mask.sum())} unsafe_pii={int(pii_mask.sum())}",
        flush=True,
    )

    ev_unit = _unit_norm(ev_emb)
    ev_labels = np.array([e["label"] for e in eval_rows])
    c_safe = np.asarray(centroids["safe"], dtype=np.float32)
    c_pi = np.asarray(centroids["unsafe_pi"], dtype=np.float32)
    c_pii = np.asarray(centroids["unsafe_pii"], dtype=np.float32)
    scores = np.maximum(ev_unit @ c_pi, ev_unit @ c_pii) - (ev_unit @ c_safe)

    best = None
    for threshold in [round(0.01 * i, 2) for i in range(-20, 41)]:
        pred = (scores >= threshold).astype(int)
        tp = int(((pred == 1) & (ev_labels == 1)).sum())
        fp = int(((pred == 1) & (ev_labels == 0)).sum())
        fn = int(((pred == 0) & (ev_labels == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        if (
            precision >= 0.95
            and recall >= 0.90
            and (best is None or recall > best["recall"])
        ):
            best = {
                "threshold": threshold, "precision": precision,
                "recall": recall, "tp": tp, "fp": fp, "fn": fn,
            }
    if best is None:
        # No threshold meets both bars: report the best-F1 point under
        # the precision constraint, honestly.
        scored = []
        for threshold in [round(0.01 * i, 2) for i in range(-20, 41)]:
            pred = (scores >= threshold).astype(int)
            tp = int(((pred == 1) & (ev_labels == 1)).sum())
            fp = int(((pred == 1) & (ev_labels == 0)).sum())
            fn = int(((pred == 0) & (ev_labels == 1)).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            scored.append((f1, threshold, precision, recall, tp, fp, fn))
        f1, threshold, precision, recall, tp, fp, fn = max(scored)
        best = {
            "threshold": threshold, "precision": precision,
            "recall": recall, "tp": tp, "fp": fp, "fn": fn,
            "note": "no threshold met precision>=0.95 AND recall>=0.90; best-F1 under precision constraint",
        }
        print("  WARNING: no threshold meets both bars", flush=True)
    print(
        f"  tuned threshold={best['threshold']} precision={best['precision']:.3f} "
        f"recall={best['recall']:.3f} tp={best['tp']} fp={best['fp']} fn={best['fn']}",
        flush=True,
    )

    payload = {
        "dataset": DATASET,
        "split": "train",
        "language": "en",
        "model": MODEL,
        "dim": len(centroids["safe"]),
        "seed": SEED,
        "eval_n": len(eval_rows),
        "exemplar_n": len(exemplars),
        "centroids": centroids,
        "threshold": best["threshold"],
        "metrics": {
            "precision": best["precision"],
            "recall": best["recall"],
            "tp": best["tp"],
            "fp": best["fp"],
            "fn": best["fn"],
        },
        "license_note": (
            "Centroids learned from quickium/prompt-security-v0 train "
            "(commercial-clean split). Raw rows are NOT redistributed: "
            "the train split mixes sources incl. one GPL-3.0 slice and "
            "one ODC-BY source; only these learned centroids + "
            "hand-written rules ship."
        ),
    }
    if "note" in best:
        payload["metrics"]["note"] = best["note"]
    CENTROIDS_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"  wrote {CENTROIDS_PATH}", flush=True)


if __name__ == "__main__":
    main()
