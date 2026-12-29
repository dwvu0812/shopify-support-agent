"""Tests for LLM provider switching: Groq, LLM_PROVIDER selection,
automatic fallback and the per-request X-LLM-Provider header.

Run:  pytest -q tests/test_providers.py
No real key or network is needed: Groq's HTTP calls are mocked, and
/chat tests use fake provider classes. Only the candidate-ordering
tests touch the real provider classes (Gemini/Groq construct with no
network; OpenAI is never constructed here).
"""

import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from main import (
    GroqProvider,
    RetrievalResult,
    app,
    candidate_provider_names,
    generate_with_fallback,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _point_at_seed_data(monkeypatch):
    """Every test reads the shipped seed data, wherever pytest runs from."""
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    main._shop_data.clear()
    # TestClient calls all come from one IP, so the 60 req/min
    # /chat rate limit would trip mid-file without this reset.
    main._rate_hits.clear()
    yield
    main._shop_data.clear()


class FakeRetriever:
    def __init__(self, chunks=None, best_bm25_score=10.0):
        self._chunks = chunks or []
        self._best = best_bm25_score

    def available(self) -> bool:
        return bool(self._chunks)

    def retrieve(self, question: str, product_names=()):
        return RetrievalResult(chunks=self._chunks, best_bm25_score=self._best)


def make_client(monkeypatch, chunks=None):
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    return TestClient(app)


def _set_keys(
    monkeypatch, openai=None, gemini=None, groq=None, llm_provider="auto"
):
    """Pin keys, provider selection and model names so assertions do
    not depend on whatever .env the developer happens to have."""
    monkeypatch.setattr(main.settings, "openai_api_key", openai)
    monkeypatch.setattr(main.settings, "gemini_api_key", gemini)
    monkeypatch.setattr(main.settings, "groq_api_key", groq)
    monkeypatch.setattr(main.settings, "llm_provider", llm_provider)
    monkeypatch.setattr(main.settings, "openai_model", "gpt-4o-mini")
    monkeypatch.setattr(main.settings, "gemini_model", "gemini-3.5-flash-lite")
    monkeypatch.setattr(main.settings, "groq_model", "openai/gpt-oss-120b")


# ---------------------------------------------------------------------------
# Candidate ordering and explicit selection
# ---------------------------------------------------------------------------


def test_auto_order_is_openai_gemini_groq(monkeypatch):
    _set_keys(monkeypatch, openai="o", gemini="g", groq="q")
    assert candidate_provider_names() == ["openai", "gemini", "groq"]
    assert main.settings.llm_configured is True
    assert main.settings.provider_name == "openai:gpt-4o-mini"


def test_auto_order_skips_unconfigured_providers(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    assert candidate_provider_names() == ["gemini", "groq"]
    assert main.settings.provider_name == "gemini:gemini-3.5-flash-lite"


def test_explicit_llm_provider_goes_first(monkeypatch):
    _set_keys(monkeypatch, openai="o", gemini="g", groq="q", llm_provider="groq")
    assert candidate_provider_names() == ["groq", "openai", "gemini"]
    assert main.settings.provider_name == "groq:openai/gpt-oss-120b"


def test_explicit_llm_provider_unconfigured_is_ignored(monkeypatch):
    _set_keys(monkeypatch, gemini="g", llm_provider="groq")
    assert candidate_provider_names() == ["gemini"]
    assert main.settings.provider_name == "gemini:gemini-3.5-flash-lite"


def test_header_preferred_provider_goes_first(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    assert candidate_provider_names("groq") == ["groq", "gemini"]
    assert candidate_provider_names("openai") == ["gemini", "groq"]
    assert candidate_provider_names("bogus") == ["gemini", "groq"]


def test_get_llm_providers_gemini_then_groq(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    providers = main.get_llm_providers()
    assert [p.name for p in providers] == [
        "gemini:gemini-3.5-flash-lite",
        "groq:openai/gpt-oss-120b",
    ]


def test_no_key_error_mentions_all_three_keys(monkeypatch):
    _set_keys(monkeypatch)
    assert main.settings.llm_configured is False
    assert main.settings.provider_name == "none"
    with pytest.raises(HTTPException) as excinfo:
        main.get_llm_provider()
    assert excinfo.value.status_code == 500
    assert "OPENAI_API_KEY" in excinfo.value.detail
    assert "GEMINI_API_KEY" in excinfo.value.detail
    assert "GROQ_API_KEY" in excinfo.value.detail
    with pytest.raises(HTTPException) as excinfo:
        main.get_llm_providers()
    assert excinfo.value.status_code == 500
    assert "GROQ_API_KEY" in excinfo.value.detail


# ---------------------------------------------------------------------------
# GroqProvider: OpenAI-compatible response parsing (mocked HTTP)
# ---------------------------------------------------------------------------


class _FakeResp:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(status):
    return urllib.error.HTTPError(
        "http://test.invalid", status, "error", {},
        io.BytesIO(b'{"error": "boom"}'),
    )


def test_groq_provider_parses_chat_completions(monkeypatch):
    monkeypatch.setattr(main.settings, "groq_api_key", "test-groq-key")
    monkeypatch.setattr(main.settings, "groq_model", "openai/gpt-oss-120b")
    monkeypatch.setattr(main, "_backoff_sleep", lambda attempt: None)
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        return _FakeResp(
            {"choices": [{"message": {"role": "assistant", "content": "Hello from Groq"}}]}
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert GroqProvider().generate("system prompt", "hello") == "Hello from Groq"
    req = captured["req"]
    assert req.get_full_url() == "https://api.groq.com/openai/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer test-groq-key"
    # Cloudflare blocks urllib's default User-Agent with 403 error
    # 1010: the helper must send a browser User-Agent.
    assert "Mozilla/5.0" in req.get_header("User-agent")
    assert req.get_header("Accept") == "application/json"
    body = json.loads(req.data.decode("utf-8"))
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
    ]


def test_groq_provider_429_returns_503(monkeypatch):
    monkeypatch.setattr(main.settings, "groq_api_key", "test-groq-key")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(_http_error(429)))
    monkeypatch.setattr(main, "_backoff_sleep", lambda attempt: None)
    with pytest.raises(HTTPException) as excinfo:
        GroqProvider().generate("system", "question")
    assert excinfo.value.status_code == 503
    assert excinfo.value.headers["Retry-After"] == "60"


def test_groq_provider_400_returns_502_and_is_not_retryable(monkeypatch):
    monkeypatch.setattr(main.settings, "groq_api_key", "test-groq-key")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(_http_error(400)))
    monkeypatch.setattr(main, "_backoff_sleep", lambda attempt: None)
    with pytest.raises(HTTPException) as excinfo:
        GroqProvider().generate("system", "question")
    assert excinfo.value.status_code == 502
    assert getattr(excinfo.value, "_retryable", None) is False


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


class _Failing503:
    name = "gemini:gemini-3.5-flash-lite"

    def generate(self, system_prompt: str, question: str) -> str:
        raise HTTPException(
            status_code=503, detail="rate limited",
            headers={"Retry-After": "60"},
        )


class _Failing400:
    name = "gemini:gemini-3.5-flash-lite"

    def generate(self, system_prompt: str, question: str) -> str:
        err = HTTPException(status_code=502, detail="Gemini error 400: bad request")
        err._retryable = False
        raise err


class _GeminiOk:
    name = "gemini:gemini-3.5-flash-lite"

    def generate(self, system_prompt: str, question: str) -> str:
        return "Gemini answer"


class _GroqOk:
    name = "groq:openai/gpt-oss-120b"

    def generate(self, system_prompt: str, question: str) -> str:
        return "Groq answer"


def test_generate_with_fallback_tries_next_on_503():
    answer, name = generate_with_fallback(
        [_Failing503(), _GroqOk()], "system", "question"
    )
    assert answer == "Groq answer"
    assert name == "groq:openai/gpt-oss-120b"


def test_generate_with_fallback_raises_last_error_when_all_fail():
    with pytest.raises(HTTPException) as excinfo:
        generate_with_fallback([_Failing503(), _Failing503()], "system", "question")
    assert excinfo.value.status_code == 503
    assert excinfo.value.headers["Retry-After"] == "60"


class _Empty:
    name = "gemini:gemini-3.5-flash-lite"

    def generate(self, system_prompt: str, question: str) -> str:
        return "  \n"


def test_generate_with_fallback_tries_next_on_empty_answer():
    # A safety-blocked candidate / null content collapses to "" with
    # no HTTP error; that is a provider failure, not a cited 200.
    answer, name = generate_with_fallback(
        [_Empty(), _GroqOk()], "system", "question"
    )
    assert answer == "Groq answer"
    assert name == "groq:openai/gpt-oss-120b"


def test_generate_with_fallback_empty_from_all_providers_is_502():
    with pytest.raises(HTTPException) as excinfo:
        generate_with_fallback([_Empty()], "system", "question")
    assert excinfo.value.status_code == 502
    assert "empty answer" in excinfo.value.detail


def test_generate_with_fallback_does_not_retry_non_retryable():
    with pytest.raises(HTTPException) as excinfo:
        generate_with_fallback([_Failing400(), _GroqOk()], "system", "question")
    assert excinfo.value.status_code == 502
    assert "Gemini error 400" in excinfo.value.detail


def test_chat_falls_back_to_groq_when_gemini_429(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    monkeypatch.setattr(main, "GeminiProvider", _Failing503)
    monkeypatch.setattr(main, "GroqProvider", _GroqOk)
    client = make_client(monkeypatch, chunks=[])
    resp = client.post("/chat", json={"question": "How long is shipping?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Groq answer"
    assert body["model"] == "groq:openai/gpt-oss-120b"


def test_chat_does_not_fall_back_on_non_retryable_error(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    monkeypatch.setattr(main, "GeminiProvider", _Failing400)
    monkeypatch.setattr(main, "GroqProvider", _GroqOk)
    client = make_client(monkeypatch, chunks=[])
    resp = client.post("/chat", json={"question": "How long is shipping?"})
    assert resp.status_code == 502


# ---------------------------------------------------------------------------
# Per-request header switch
# ---------------------------------------------------------------------------


def test_chat_header_switches_to_groq(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    monkeypatch.setattr(main, "GeminiProvider", _GeminiOk)
    monkeypatch.setattr(main, "GroqProvider", _GroqOk)
    client = make_client(monkeypatch, chunks=[])
    resp = client.post(
        "/chat",
        json={"question": "How long is shipping?"},
        headers={"X-LLM-Provider": "groq"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Groq answer"
    assert body["model"] == "groq:openai/gpt-oss-120b"
    # Without the header, the default order (Gemini first) applies.
    resp = client.post("/chat", json={"question": "How long is shipping?"})
    assert resp.json()["answer"] == "Gemini answer"
    assert resp.json()["model"] == "gemini:gemini-3.5-flash-lite"


def test_chat_header_unconfigured_provider_is_ignored(monkeypatch):
    _set_keys(monkeypatch, gemini="g")
    monkeypatch.setattr(main, "GeminiProvider", _GeminiOk)
    client = make_client(monkeypatch, chunks=[])
    for header in ("groq", "openai", "bogus"):
        resp = client.post(
            "/chat",
            json={"question": "How long is shipping?"},
            headers={"X-LLM-Provider": header},
        )
        assert resp.status_code == 200
        assert resp.json()["model"] == "gemini:gemini-3.5-flash-lite"


def test_chat_header_falls_back_when_preferred_provider_429(monkeypatch):
    _set_keys(monkeypatch, gemini="g", groq="q")
    monkeypatch.setattr(main, "GeminiProvider", _GeminiOk)

    class _FailingGroq503:
        name = "groq:openai/gpt-oss-120b"

        def generate(self, system_prompt: str, question: str) -> str:
            raise HTTPException(
                status_code=503, detail="rate limited",
                headers={"Retry-After": "60"},
            )

    monkeypatch.setattr(main, "GroqProvider", _FailingGroq503)
    client = make_client(monkeypatch, chunks=[])
    resp = client.post(
        "/chat",
        json={"question": "How long is shipping?"},
        headers={"X-LLM-Provider": "groq"},
    )
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Gemini answer"
    assert resp.json()["model"] == "gemini:gemini-3.5-flash-lite"
