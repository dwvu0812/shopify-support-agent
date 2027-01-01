"""HEAD on the read routes.

Current FastAPI/Starlette no longer auto-adds HEAD to @app.get
routes, so an uptime probe (or a link checker) using HEAD got 405
on a healthy instance -- /health included, the one route a probe
is most likely to HEAD. The four read routes now declare GET+HEAD
explicitly; HEAD must mirror GET's status and headers with an
empty body. HEAD /orders/{id} still runs the lookup, so it stays
in the order rate-limit bucket (see rate_limit_middleware).
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import RetrievedChunk, app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _point_at_seed_data(monkeypatch):
    """Order/product reads use the shipped seed data, wherever
    pytest runs from (same fixture as test_api.py)."""
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    main._shop_data.clear()
    main._order_rate_hits.clear()
    yield
    main._shop_data.clear()
    app.dependency_overrides.clear()


class FakeRetriever:
    def __init__(self, chunks=None):
        self._chunks = chunks or []

    def available(self) -> bool:
        return bool(self._chunks)


def make_client(chunks=None):
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    return TestClient(app)


def test_head_health_ok_empty_body():
    resp = make_client().head("/health")
    assert resp.status_code == 200
    assert resp.content == b""
    assert "X-Request-ID" in resp.headers


def test_head_ready_ok_empty_body():
    client = make_client(chunks=[RetrievedChunk("docs/faq.md", 0, "hello")])
    resp = client.head("/ready")
    assert resp.status_code == 200
    assert resp.content == b""


def test_head_order_found_empty_body():
    resp = make_client().head("/orders/1002")
    assert resp.status_code == 200
    assert resp.content == b""


def test_head_order_missing_is_404_not_405():
    # HEAD mirrors GET's status: a missing order is 404, never the
    # 405 a HEAD probe used to get on every read route.
    resp = make_client().head("/orders/9999")
    assert resp.status_code == 404
    assert resp.content == b""


def test_head_products_ok_empty_body():
    resp = make_client().head("/products")
    assert resp.status_code == 200
    assert resp.content == b""
