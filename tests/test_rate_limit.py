"""Rate-limit middleware: honest Retry-After, bounded state, proxy IP.

The limiter used to answer every 429 with a flat ``Retry-After: 60``
even when the oldest hit was about to leave the window, and it kept
one ``_rate_hits`` entry per IP ever seen for the life of the
process. These tests pin both fixes. Order lookup is deterministic
and needs no LLM, so it is the request that exercises the limiter.
"""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import app

ROOT = Path(__file__).resolve().parent.parent
# Starlette's TestClient reports this host for every request.
CLIENT_IP = "testclient"
ORDER_QUESTION = {"question": "Where is my order #1002?"}


@pytest.fixture(autouse=True)
def _seed_data_and_limit(monkeypatch):
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 3)
    main._shop_data.clear()
    main._rate_hits.clear()
    main._order_rate_hits.clear()
    yield
    main._shop_data.clear()
    main._rate_hits.clear()
    main._order_rate_hits.clear()


def test_retry_after_reflects_oldest_hit_age():
    now = time.monotonic()
    # Oldest hit leaves the 60s window in ~10s, so the honest
    # Retry-After is ~10, not the old flat 60.
    main._rate_hits[CLIENT_IP] = [now - 50, now - 10, now - 1]
    resp = TestClient(app).post("/chat", json=ORDER_QUESTION)
    assert resp.status_code == 429
    retry_after = int(resp.headers["Retry-After"])
    assert 9 <= retry_after <= 11
    assert f"in {retry_after} seconds" in resp.json()["detail"]


def test_stale_ips_are_pruned_so_state_stays_bounded():
    now = time.monotonic()
    main._rate_hits["203.0.113.1"] = [now - 3600]
    main._rate_hits["203.0.113.2"] = [now - 61, now - 120]
    resp = TestClient(app).post("/chat", json=ORDER_QUESTION)
    assert resp.status_code == 200
    assert "203.0.113.1" not in main._rate_hits
    assert "203.0.113.2" not in main._rate_hits
    assert list(main._rate_hits) == [CLIENT_IP]


def test_expired_hits_do_not_count_toward_the_limit():
    now = time.monotonic()
    # Three hits, but all outside the window: the request must pass
    # and replace them with a single fresh hit.
    main._rate_hits[CLIENT_IP] = [now - 61, now - 90, now - 600]
    resp = TestClient(app).post("/chat", json=ORDER_QUESTION)
    assert resp.status_code == 200
    assert len(main._rate_hits[CLIENT_IP]) == 1


def test_limit_still_blocks_at_the_cap():
    client = TestClient(app)
    for _ in range(3):
        assert client.post("/chat", json=ORDER_QUESTION).status_code == 200
    resp = client.post("/chat", json=ORDER_QUESTION)
    assert resp.status_code == 429
    # All hits are fresh, so the wait really is close to a minute.
    assert 55 <= int(resp.headers["Retry-After"]) <= 60


def test_order_lookup_is_rate_limited_too():
    # GET /orders/{id} is unauthenticated with sequential ids: it
    # used to bypass the limiter entirely, so orders (and, on a
    # live store, 20-page Admin API scans per miss) could be
    # enumerated at line speed.
    client = TestClient(app)
    for _ in range(3):
        assert client.get("/orders/1002").status_code == 200
    resp = client.get("/orders/1003")
    assert resp.status_code == 429
    assert 55 <= int(resp.headers["Retry-After"]) <= 60


def test_order_and_chat_buckets_are_independent():
    # Exhausting one budget must not lock the customer out of the
    # other: chatting is not order enumeration and vice versa.
    client = TestClient(app)
    for _ in range(3):
        assert client.get("/orders/1002").status_code == 200
    assert client.get("/orders/1002").status_code == 429
    assert client.post("/chat", json=ORDER_QUESTION).status_code == 200
    main._order_rate_hits.clear()
    for _ in range(2):
        assert client.post("/chat", json=ORDER_QUESTION).status_code == 200
    assert client.post("/chat", json=ORDER_QUESTION).status_code == 429
    assert client.get("/orders/1002").status_code == 200


def test_order_bucket_prunes_stale_ips():
    now = time.monotonic()
    main._order_rate_hits["203.0.113.1"] = [now - 3600]
    resp = TestClient(app).get("/orders/1002")
    assert resp.status_code == 200
    assert list(main._order_rate_hits) == [CLIENT_IP]


def test_forwarded_for_ignored_by_default(monkeypatch):
    # Directly exposed, X-Forwarded-For is client-supplied text:
    # varying it must not mint a fresh bucket per request.
    monkeypatch.setattr(main.settings, "trust_proxy_headers", False)
    client = TestClient(app)
    for i in range(3):
        resp = client.post(
            "/chat",
            json=ORDER_QUESTION,
            headers={"X-Forwarded-For": f"10.0.0.{i}"},
        )
        assert resp.status_code == 200
    resp = client.post(
        "/chat",
        json=ORDER_QUESTION,
        headers={"X-Forwarded-For": "10.0.0.99"},
    )
    assert resp.status_code == 429


def test_trusted_proxy_buckets_by_rightmost_forwarded_ip(monkeypatch):
    # Behind one proxy hop the TCP peer is the proxy, so without
    # this every customer shared one bucket. The rightmost entry is
    # the address the proxy saw; a spoofed prefix left of it is
    # ignored. Both buckets (chat and /orders) key the same way.
    monkeypatch.setattr(main.settings, "trust_proxy_headers", True)
    client = TestClient(app)
    for i in range(3):
        resp = client.post(
            "/chat",
            json=ORDER_QUESTION,
            headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.7"},
        )
        assert resp.status_code == 200
    # Same real client, new spoofed prefix: still limited.
    resp = client.post(
        "/chat",
        json=ORDER_QUESTION,
        headers={"X-Forwarded-For": "10.9.9.9, 203.0.113.7"},
    )
    assert resp.status_code == 429
    # A different real client behind the same proxy is not.
    resp = client.post(
        "/chat",
        json=ORDER_QUESTION,
        headers={"X-Forwarded-For": "203.0.113.8"},
    )
    assert resp.status_code == 200
    # The /orders bucket keys per forwarded IP too: exhausting
    # 203.0.113.7 there does not throttle 203.0.113.8.
    for _ in range(3):
        resp = client.get(
            "/orders/1002", headers={"X-Forwarded-For": "203.0.113.7"}
        )
        assert resp.status_code == 200
    resp = client.get(
        "/orders/1002", headers={"X-Forwarded-For": "203.0.113.7"}
    )
    assert resp.status_code == 429
    resp = client.get(
        "/orders/1002", headers={"X-Forwarded-For": "203.0.113.8"}
    )
    assert resp.status_code == 200


def test_trusted_proxy_malformed_forwarded_falls_back_to_peer(monkeypatch):
    # Garbage in the header must not become its own bucket (that
    # would be a fresh allowance per distinct garbage string).
    monkeypatch.setattr(main.settings, "trust_proxy_headers", True)
    client = TestClient(app)
    for i in range(3):
        resp = client.post(
            "/chat",
            json=ORDER_QUESTION,
            headers={"X-Forwarded-For": f"not-an-ip-{i}"},
        )
        assert resp.status_code == 200
    resp = client.post(
        "/chat",
        json=ORDER_QUESTION,
        headers={"X-Forwarded-For": "still-not-an-ip"},
    )
    assert resp.status_code == 429
