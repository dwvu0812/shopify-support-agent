"""Settings validation + MAX_QUESTION_LENGTH actually taking effect.

Regression: ChatRequest hardcoded max_length=2000, so raising
MAX_QUESTION_LENGTH above the default silently did nothing (the
request 422'd before the settings check ran). The model now enforces
only an abuse ceiling; the operator cap lives in _chat_plan.
"""

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import QUESTION_HARD_CEILING, Settings, app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _point_at_seed_data(monkeypatch):
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    main._shop_data.clear()
    yield
    main._shop_data.clear()


def _long_order_question(chars: int) -> str:
    base = "Where is my order #1001? "
    filler = "please check the tracking details for me. "
    question = base + filler * (chars // len(filler) + 1)
    return question[:chars].strip()


def test_raised_cap_allows_question_over_2000(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 5000)
    question = _long_order_question(2500)
    assert len(question) > 2000
    resp = TestClient(app).post("/chat", json={"question": question})
    assert resp.status_code == 200
    assert resp.json()["order"]["id"] == "1001"


def test_default_cap_rejects_over_2000_with_named_cap(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 2000)
    resp = TestClient(app).post(
        "/chat", json={"question": _long_order_question(2100)}
    )
    # 400 from the settings check naming the cap, not a bare 422.
    assert resp.status_code == 400
    assert "2000" in resp.json()["detail"]


def test_lowered_cap_rejects(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 10)
    resp = TestClient(app).post(
        "/chat", json={"question": "Where is my order #1001?"}
    )
    assert resp.status_code == 400
    assert "10" in resp.json()["detail"]


def test_env_var_parsed(monkeypatch):
    monkeypatch.setenv("MAX_QUESTION_LENGTH", "5000")
    assert Settings().max_question_length == 5000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_question_length": 0},
        {"max_question_length": -1},
        {"max_question_length": QUESTION_HARD_CEILING + 1},
        {"rate_limit_per_minute": 0},
        {"llm_timeout_seconds": 0},
        # Non-finite floats parse from the env ("nan"/"inf") and
        # every NaN comparison is False, so they slipped past the
        # old `<= 0` timeout check and boot with the bound removed:
        # no timeout, no BM25 refusal floor, a guardrail centroid
        # layer that can never block.
        {"llm_timeout_seconds": math.nan},
        {"llm_timeout_seconds": math.inf},
        {"llm_timeout_seconds": -math.inf},
        {"retrieval_min_bm25_score": math.nan},
        {"retrieval_min_bm25_score": math.inf},
        {"guardrail_threshold": math.nan},
        {"guardrail_threshold": math.inf},
        {"retrieval_top_k": 0},
    ],
)
def test_invalid_settings_fail_at_startup(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_nan_timeout_env_fails_at_startup(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "nan")
    with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS"):
        Settings()


def test_embedding_call_uses_operator_timeout(monkeypatch):
    # embed_text hardcoded timeout=60, so lowering
    # LLM_TIMEOUT_SECONDS still left retrieval waiting a full
    # minute on a hung Gemini embedding request.
    monkeypatch.setattr(main.settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(main.settings, "llm_timeout_seconds", 7.5)
    seen = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(
                {"embedding": {"values": [0.1, 0.2]}}
            ).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        seen["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(main.urllib.request, "urlopen", _fake_urlopen)
    assert main.embed_text("where is my order?") == [0.1, 0.2]
    assert seen["timeout"] == 7.5


def test_hard_ceiling_still_bounds_payload():
    with pytest.raises(ValueError):
        main.ChatRequest(question="x" * (QUESTION_HARD_CEILING + 1))


def _long_history_turn(chars: int) -> str:
    base = "Where is my order #1001? "
    filler = "please check the tracking details for me. "
    return (base + filler * (chars // len(filler) + 1))[:chars].strip()


def test_raised_cap_allows_long_history_turn(monkeypatch):
    # A question asked under a raised cap comes back as history on the
    # next turn; the old hardcoded 2000 model cap 422'd it.
    monkeypatch.setattr(main.settings, "max_question_length", 5000)
    resp = TestClient(app).post(
        "/chat",
        json={
            "question": "Where is my order #1001?",
            "history": [
                {"role": "user", "content": _long_history_turn(2500)}
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["order"]["id"] == "1001"


def test_default_cap_rejects_long_history_turn_with_named_cap(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 2000)
    resp = TestClient(app).post(
        "/chat",
        json={
            "question": "Where is my order #1001?",
            "history": [
                {"role": "user", "content": _long_history_turn(2100)}
            ],
        },
    )
    # 400 from the settings check naming the cap, not a bare 422.
    assert resp.status_code == 400
    assert "2000" in resp.json()["detail"]


def test_lowered_cap_cannot_be_bypassed_via_history(monkeypatch):
    monkeypatch.setattr(main.settings, "max_question_length", 500)
    resp = TestClient(app).post(
        "/chat",
        json={
            "question": "Where is my order #1001?",
            "history": [
                {"role": "assistant", "content": _long_history_turn(1500)}
            ],
        },
    )
    assert resp.status_code == 400
    assert "500" in resp.json()["detail"]


def test_history_turn_hard_ceiling_still_bounds_payload():
    with pytest.raises(ValueError):
        main.ChatMessage(
            role="user", content="x" * (QUESTION_HARD_CEILING + 1)
        )


# GUARDRAIL_ENABLED used to parse as ``!= "0"``, so "false"/"no"/"off"
# (the values an operator actually writes to disable something) all
# booted with the guardrail still on.
@pytest.mark.parametrize("raw", ["0", "false", "False", "no", "off", " 0 "])
def test_guardrail_enabled_false_env_values(monkeypatch, raw):
    monkeypatch.setenv("GUARDRAIL_ENABLED", raw)
    assert Settings().guardrail_enabled is False


@pytest.mark.parametrize("raw", ["1", "true", "yes", "on"])
def test_guardrail_enabled_true_env_values(monkeypatch, raw):
    monkeypatch.setenv("GUARDRAIL_ENABLED", raw)
    assert Settings().guardrail_enabled is True


@pytest.mark.parametrize("raw", ["banana", "", "2"])
def test_guardrail_enabled_invalid_env_fails_naming_variable(
    monkeypatch, raw
):
    monkeypatch.setenv("GUARDRAIL_ENABLED", raw)
    with pytest.raises(ValueError, match="GUARDRAIL_ENABLED"):
        Settings()


@pytest.mark.parametrize("value", ["false", 0, 1])
def test_guardrail_enabled_direct_non_bool_fails(value):
    # "false" is truthy; 0/1 are ints, not bools. All three used to
    # slip through and silently decide the guardrail state.
    with pytest.raises(TypeError, match="GUARDRAIL_ENABLED"):
        Settings(guardrail_enabled=value)


# TRUST_PROXY_HEADERS decides whether X-Forwarded-For may key the
# rate-limit buckets. Default off (directly exposed, the header is
# spoofable); a typo must fail at startup instead of silently
# picking a side -- the wrong side either re-opens spoofing or puts
# every proxied customer back in one bucket.
def test_trust_proxy_headers_default_off(monkeypatch):
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    assert Settings().trust_proxy_headers is False


@pytest.mark.parametrize(
    "raw,expected",
    [("true", True), ("1", True), ("false", False), ("off", False)],
)
def test_trust_proxy_headers_env_values(monkeypatch, raw, expected):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    assert Settings().trust_proxy_headers is expected


@pytest.mark.parametrize("raw", ["ture", ""])
def test_trust_proxy_headers_invalid_env_fails_naming_variable(
    monkeypatch, raw
):
    monkeypatch.setenv("TRUST_PROXY_HEADERS", raw)
    with pytest.raises(ValueError, match="TRUST_PROXY_HEADERS"):
        Settings()


@pytest.mark.parametrize("value", ["false", 1])
def test_trust_proxy_headers_direct_non_bool_fails(value):
    # "false" is truthy: direct construction must not open XFF
    # spoofing while the operator believes it is off.
    with pytest.raises(TypeError, match="TRUST_PROXY_HEADERS"):
        Settings(trust_proxy_headers=value)


# Credentialed CORS: browsers reject "*" + credentials, so
# CORS_ORIGINS=* booted fine and broke the widget silently. Same
# for origins copied from a browser bar (trailing slash is
# normalized; a path or missing scheme can never equal an Origin
# header, so those fail at startup naming CORS_ORIGINS).
@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "shop.example.com",  # no scheme: never equals an Origin header
        "https://shop.example.com/chat",  # path: Origin has none
        "https://user:pass@shop.example.com",  # embedded credentials
        "https://*.example.com",  # wildcard host is not an origin
        "https://shop.example.com:abc",  # non-numeric port
        "https://shop.example.com:99999",  # port out of range
        "",
    ],
)
def test_invalid_cors_origin_fails_at_startup(origin):
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings(cors_origins=[origin])


def test_cors_wildcard_env_fails_at_startup(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        Settings()


def test_cors_trailing_slash_and_duplicates_normalized():
    # The harmless copy-from-browser-bar forms are fixed, not
    # rejected: one trailing slash, surrounding spaces, repeats.
    parsed = Settings(
        cors_origins=[
            "https://shop.example.com/",
            " https://shop.example.com ",
            "http://localhost:3000",
        ]
    )
    assert parsed.cors_origins == [
        "https://shop.example.com",
        "http://localhost:3000",
    ]


def test_empty_cors_origins_allowed():
    # No CORS at all is a legitimate deployment (same-origin only).
    assert Settings(cors_origins=[]).cors_origins == []


# LOG_LEVEL went straight to logger.setLevel(.upper()): "verbose",
# set-but-empty, or " debug " crashed startup with logging's bare
# "Unknown level", naming no knob to fix. Case/space forms are
# normalized; anything else fails here naming LOG_LEVEL.
@pytest.mark.parametrize(
    "raw,expected",
    [("debug", "DEBUG"), (" Warning ", "WARNING"), ("CRITICAL", "CRITICAL")],
)
def test_log_level_normalized(raw, expected):
    assert Settings(log_level=raw).log_level == expected


@pytest.mark.parametrize("raw", ["verbose", "", "info2"])
def test_invalid_log_level_fails_naming_variable(raw):
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings(log_level=raw)


def test_invalid_log_level_env_fails_naming_variable(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "verbose")
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings()


def test_log_level_direct_non_string_fails():
    with pytest.raises(TypeError, match="LOG_LEVEL"):
        Settings(log_level=10)


# A whitespace-only secret is truthy: "GEMINI_API_KEY= " booted as
# "LLM configured" while every call failed auth, and a blank
# ADMIN_TOKEN locked the operator out of /admin. Blank means unset;
# padded values are stripped.
@pytest.mark.parametrize(
    "field",
    [
        "openai_api_key",
        "gemini_api_key",
        "groq_api_key",
        "admin_token",
        "shop_url",
        "shopify_admin_token",
    ],
)
def test_blank_secret_is_unset(field):
    assert getattr(Settings(**{field: "   "}), field) is None


def test_padded_secrets_stripped():
    parsed = Settings(
        gemini_api_key="  key-123 ",
        admin_token=" tok ",
        shop_url=" https://demo.myshopify.com ",
    )
    assert parsed.gemini_api_key == "key-123"
    assert parsed.admin_token == "tok"
    assert parsed.shop_url == "https://demo.myshopify.com"


def test_blank_secret_env_is_unset(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    assert Settings().gemini_api_key is None


# Model names have no unset state: blank would be sent to the
# provider as-is. Strip padding, reject blank naming the knob.
@pytest.mark.parametrize(
    "field,env_name",
    [
        ("openai_model", "OPENAI_MODEL"),
        ("gemini_model", "GEMINI_MODEL"),
        ("groq_model", "GROQ_MODEL"),
        ("gemini_embedding_model", "GEMINI_EMBEDDING_MODEL"),
    ],
)
def test_blank_model_fails_naming_variable(field, env_name):
    with pytest.raises(ValueError, match=env_name):
        Settings(**{field: "  "})


def test_padded_model_stripped():
    assert Settings(gemini_model=" gemini-x ").gemini_model == "gemini-x"
