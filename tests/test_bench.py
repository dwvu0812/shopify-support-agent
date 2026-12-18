"""Tests for scripts/bench.py (deterministic-path latency bench).

The bench is only honest while every benched question stays on a
deterministic, done-only path — so the integration test runs the real
bench for two passes and checks the shape, not the timings (timings
are machine-dependent; asserting them would flake CI).
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "bench", ROOT / "scripts" / "bench.py"
)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def test_percentile_is_nearest_rank():
    samples = [10.0, 20.0, 30.0, 40.0]
    assert bench.percentile(samples, 50) == 20.0
    assert bench.percentile(samples, 95) == 40.0
    assert bench.percentile(samples, 100) == 40.0
    assert bench.percentile([5.0], 50) == 5.0


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        bench.percentile([], 50)
    with pytest.raises(ValueError):
        bench.percentile([1.0], 0)
    with pytest.raises(ValueError):
        bench.percentile([1.0], 101)


def test_summarize_reports_median_p95_max_mean():
    stats = bench.summarize([10.0, 20.0, 30.0, 40.0])
    assert stats == {
        "requests": 4,
        "median_ms": 20.0,
        "p95_ms": 40.0,
        "max_ms": 40.0,
        "mean_ms": 25.0,
    }
    with pytest.raises(ValueError):
        bench.summarize([])


def test_done_payload_requires_single_done_event():
    body = 'event: done\ndata: {"answer": "ok"}\n\n'
    assert bench._done_payload(body) == {"answer": "ok"}
    streamed = (
        'event: token\ndata: {"text": "hi"}\n\n'
        'event: done\ndata: {"answer": "hi"}\n\n'
    )
    with pytest.raises(RuntimeError):
        bench._done_payload(streamed)


def test_run_bench_covers_every_deterministic_path():
    result = bench.run_bench(passes=2)
    assert result["passes"] == 2
    assert result["overall"]["requests"] == 2 * len(bench.QUESTIONS)
    assert set(result["per_path"]) == {label for label, _ in bench.QUESTIONS}
    for stats in result["per_path"].values():
        assert stats["requests"] == 2
        assert stats["model"]  # the deterministic path that answered
        assert 0 <= stats["median_ms"] <= stats["p95_ms"] <= stats["max_ms"]
    with pytest.raises(ValueError):
        bench.run_bench(passes=0)
