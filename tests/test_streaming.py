"""Tests for POST /chat/stream (SSE twin of /chat).

The contract mirrors /chat: same guardrail, order lookup, retrieval
threshold and refusal semantics — only the transport differs. A
refusal must never stream as answer text.
"""

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from main import RetrievalResult, RetrievedChunk, app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _point_at_seed_data(monkeypatch):
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    main._shop_data.clear()
    yield
    main._shop_data.clear()
    app.dependency_overrides.clear()


class FakeRetriever:
    def __init__(self, chunks=None, best_bm25_score=10.0):
        self._chunks = chunks or []
        self._best = best_bm25_score

    def available(self) -> bool:
        return bool(self._chunks)

    def retrieve(self, question: str, product_names=()):
        return RetrievalResult(
            chunks=self._chunks, best_bm25_score=self._best
        )


class StreamingProvider:
    name = "fake:stream"

    def __init__(self, tokens):
        self._tokens = tokens

    def generate(self, system_prompt: str, question: str) -> str:
        return "".join(self._tokens)

    def generate_stream(self, system_prompt: str, question: str):
        yield from self._tokens


def make_client(monkeypatch, provider=None, chunks=None):
    if provider is not None:
        monkeypatch.setattr(main, "get_llm_provider", lambda: provider)
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(
        chunks
    )
    return TestClient(app)


def parse_sse(text: str):
    events = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        event = next(
            line[7:] for line in lines if line.startswith("event: ")
        )
        data = json.loads(
            next(line[6:] for line in lines if line.startswith("data: "))
        )
        events.append((event, data))
    return events


CHUNK = RetrievedChunk("docs/shipping.md", 0, "Free shipping over $75.")


def test_stream_tokens_then_done_with_citations(monkeypatch):
    provider = StreamingProvider(["Free ", "shipping ", "over $75."])
    client = make_client(monkeypatch, provider=provider, chunks=[CHUNK])
    resp = client.post(
        "/chat/stream", json={"question": "Is shipping free?"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    tokens = [d["text"] for e, d in events if e == "token"]
    assert "".join(tokens) == "Free shipping over $75."
    done = events[-1][1]
    assert events[-1][0] == "done"
    assert done["answer"] == "Free shipping over $75."
    assert done["model"] == "fake:stream"
    assert done["refused"] is False
    assert done["citations"][0]["source"] == "docs/shipping.md"
    assert done["stream_chunks"] == len(tokens)
    assert done["ttft_ms"] is not None and done["ttft_ms"] >= 0


def test_stream_refusal_never_streams_tokens(monkeypatch):
    # The sentinel arrives split across tokens; none of it may leak.
    provider = StreamingProvider(
        ["I don't ", "know — the shop ", "documents don't cover that."]
    )
    client = make_client(monkeypatch, provider=provider, chunks=[CHUNK])
    resp = client.post(
        "/chat/stream", json={"question": "Do you sell kayaks?"}
    )
    events = parse_sse(resp.text)
    assert [e for e, _ in events] == ["done"]
    done = events[0][1]
    assert done["refused"] is True
    assert done["answer"] == main.UNKNOWN_ANSWER
    assert done["citations"] == []
    assert done["handoff"]["reason"] == "low_confidence"
    assert done["stream_chunks"] == 0
    assert done["ttft_ms"] is None


def test_stream_answer_starting_like_refusal_flushes_held(monkeypatch):
    # Held while it could still become the sentinel, flushed whole
    # the moment it diverges — no text is lost.
    provider = StreamingProvider(
        ["I don't ", "know the exact date, ", "but shipping is free."]
    )
    client = make_client(monkeypatch, provider=provider, chunks=[CHUNK])
    resp = client.post(
        "/chat/stream", json={"question": "When will it arrive?"}
    )
    events = parse_sse(resp.text)
    tokens = [d["text"] for e, d in events if e == "token"]
    assert "".join(tokens) == (
        "I don't know the exact date, but shipping is free."
    )
    assert events[-1][1]["refused"] is False


def test_stream_order_lookup_is_done_only_without_llm(monkeypatch):
    def _boom():
        raise AssertionError("LLM must not be called for order lookup")

    monkeypatch.setattr(main, "get_llm_provider", _boom)
    client = make_client(monkeypatch)
    resp = client.post(
        "/chat/stream", json={"question": "Where is my order #1002?"}
    )
    events = parse_sse(resp.text)
    assert [e for e, _ in events] == ["done"]
    assert events[0][1]["model"] == "order-lookup"
    assert events[0][1]["order"]["id"] == "1002"
    assert events[0][1]["stream_chunks"] == 0


def test_stream_generate_only_provider_word_chunks(monkeypatch):
    class GenerateOnly:
        name = "fake:plain"

        def generate(self, system_prompt: str, question: str) -> str:
            return "Returns are free within 60 days."

    client = make_client(
        monkeypatch, provider=GenerateOnly(), chunks=[CHUNK]
    )
    resp = client.post(
        "/chat/stream", json={"question": "What is the return policy?"}
    )
    events = parse_sse(resp.text)
    tokens = [d["text"] for e, d in events if e == "token"]
    assert "".join(tokens) == "Returns are free within 60 days."
    assert events[-1][1]["stream_chunks"] == len(tokens) > 1


def test_stream_fallback_before_first_token():
    class Failing:
        name = "fake:down"

        def generate(self, system_prompt, question):
            raise AssertionError("stream path only")

        def generate_stream(self, system_prompt, question):
            exc = HTTPException(status_code=503, detail="rate limited")
            exc._retryable = True
            raise exc
            yield  # pragma: no cover - makes this a generator

    good = StreamingProvider(["ok"])
    tokens = list(
        main.stream_with_fallback([Failing(), good], "sys", "q")
    )
    assert tokens == [("ok", "fake:stream")]


def test_stream_whitespace_only_falls_back_to_next_provider():
    # Whitespace tokens are held as a possible refusal prefix, so a
    # provider that streams only whitespace has committed nothing and
    # the next provider may still answer.
    empty = StreamingProvider([" ", "\n"])
    good = StreamingProvider(["Free shipping."])
    tokens = list(
        main.stream_with_fallback([empty, good], "sys", "q")
    )
    assert tokens[-1] == ("Free shipping.", "fake:stream")


def test_stream_empty_answer_is_error_event_not_cited_done(monkeypatch):
    client = make_client(
        monkeypatch,
        provider=StreamingProvider(["  "]),
        chunks=[CHUNK],
    )
    resp = client.post(
        "/chat/stream", json={"question": "Is shipping free?"}
    )
    assert resp.status_code == 200  # 200 already sent; error is an event
    events = parse_sse(resp.text)
    assert [e for e, _ in events] == ["error"]
    assert events[0][1]["status"] == 502
    assert "empty answer" in events[0][1]["detail"]


def test_stream_mid_stream_failure_is_error_event(monkeypatch):
    class DiesMidway:
        name = "fake:flaky"

        def generate(self, system_prompt, question):
            raise AssertionError("stream path only")

        def generate_stream(self, system_prompt, question):
            yield "Partial answer "
            raise HTTPException(status_code=502, detail="upstream died")

    client = make_client(
        monkeypatch, provider=DiesMidway(), chunks=[CHUNK]
    )
    resp = client.post(
        "/chat/stream", json={"question": "Is shipping free?"}
    )
    assert resp.status_code == 200  # 200 already sent; error is an event
    events = parse_sse(resp.text)
    assert events[0] == ("token", {"text": "Partial answer "})
    assert events[-1][0] == "error"
    assert events[-1][1]["status"] == 502


def test_stream_shares_chat_rate_limit(monkeypatch):
    provider = StreamingProvider(["ok"])
    client = make_client(monkeypatch, provider=provider, chunks=[CHUNK])
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 2)
    main._rate_hits.clear()
    body = {"question": "Is shipping free?"}
    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat/stream", json=body).status_code == 200
    # Third request across either endpoint trips the shared limit.
    assert client.post("/chat/stream", json=body).status_code == 429
    assert client.post("/chat", json=body).status_code == 429
