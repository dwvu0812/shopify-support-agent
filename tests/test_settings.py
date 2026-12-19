"""Settings validation + MAX_QUESTION_LENGTH actually taking effect.

Regression: ChatRequest hardcoded max_length=2000, so raising
MAX_QUESTION_LENGTH above the default silently did nothing (the
request 422'd before the settings check ran). The model now enforces
only an abuse ceiling; the operator cap lives in _chat_plan.
"""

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
        {"retrieval_top_k": 0},
    ],
)
def test_invalid_settings_fail_at_startup(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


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
