"""Tests for the shop support agent API.

Run:  pytest -q
No API key and no Chroma database are needed: the LLM provider and
the retriever are replaced with fakes, and order lookup is
deterministic (it reads data/orders.json, never the LLM).
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import (
    RetrievalResult,
    RetrievedChunk,
    app,
    extract_order_id,
    get_order,
    order_answer,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _point_at_seed_data(monkeypatch):
    """Every test reads the shipped seed data, wherever pytest runs from."""
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    main._shop_data.clear()
    yield
    main._shop_data.clear()


class FakeProvider:
    name = "fake:test"

    def generate(self, system_prompt: str, question: str) -> str:
        return f"Fake answer for: {question}"


class FakeRetriever:
    def __init__(self, chunks=None, best_bm25_score=10.0):
        # Default best score is above the relevance threshold, so
        # tests about the LLM prompt are not refused by it; the
        # threshold itself is tested in test_hybrid_retrieval.py.
        self._chunks = chunks or []
        self._best = best_bm25_score

    def available(self) -> bool:
        return bool(self._chunks)

    def retrieve(self, question: str, product_names=()):
        return RetrievalResult(chunks=self._chunks, best_bm25_score=self._best)


def make_client(monkeypatch, chunks=None, provider=None):
    if provider is not None:
        monkeypatch.setattr(main, "get_llm_provider", lambda: provider)
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(chunks)
    return TestClient(app)


def test_health_ok(monkeypatch):
    client = make_client(monkeypatch)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert "X-Request-ID" in resp.headers


def test_ready_reports_retrieval(monkeypatch):
    client = make_client(
        monkeypatch, chunks=[RetrievedChunk("docs/faq.md", 0, "hello")]
    )
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["retrieval_available"] is True


def test_chat_blank_question_rejected_without_key(monkeypatch):
    # No provider override at all: order lookup does not need a key,
    # and blank questions are rejected before any provider is resolved.
    client = make_client(monkeypatch)
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "   "}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422


def test_chat_order_lookup_needs_no_llm(monkeypatch):
    """Order questions answer from the order record, never the LLM."""
    def _boom():
        raise AssertionError("LLM provider must not be called for order lookup")

    monkeypatch.setattr(main, "get_llm_provider", _boom)
    client = make_client(monkeypatch)
    resp = client.post("/chat", json={"question": "Where is my order #1002?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "order-lookup"
    assert body["order"]["id"] == "1002"
    assert body["order"]["status"] == "shipped"
    assert body["order"]["total"] == 161.25  # real Cotopaxi prices
    assert "shipped" in body["answer"]
    assert "784512369014" in body["answer"]  # real tracking number, not invented
    assert body["citations"][0]["source"] == "orders/1002"


def test_chat_order_lookup_variants(monkeypatch):
    def _boom():
        raise AssertionError("LLM provider must not be called for order lookup")

    monkeypatch.setattr(main, "get_llm_provider", _boom)
    client = make_client(monkeypatch)
    for question, order_id in [
        ("order 1007 status please", "1007"),
        ("#1001", "1001"),
        ("Hi, where is my order #1004?", "1004"),
    ]:
        body = client.post("/chat", json={"question": question}).json()
        assert body["order"]["id"] == order_id


def test_chat_unknown_order_is_a_clear_answer_not_an_error(monkeypatch):
    client = make_client(monkeypatch)
    resp = client.post("/chat", json={"question": "Where is my order #9999?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["order"] is None
    assert "couldn't find order #9999" in body["answer"]


def test_chat_rag_returns_citations_and_product_card(monkeypatch):
    chunks = [
        RetrievedChunk(
            "docs/products.md", 0,
            "Tasra 26L Travel Pack - Del Día — $123.75. In stock.",
        )
    ]
    client = make_client(monkeypatch, chunks=chunks, provider=FakeProvider())
    resp = client.post(
        "/chat", json={"question": "How much is the Tasra 26L Travel Pack?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieved"] is True
    assert body["citations"][0]["source"] == "docs/products.md"
    assert len(body["products"]) == 1
    assert body["products"][0]["id"] == "7919992406077"
    assert body["products"][0]["price"] == 123.75
    assert body["products"][0]["in_stock"] is True


def test_chat_rag_without_key_returns_500(monkeypatch):
    monkeypatch.setattr(main.settings, "openai_api_key", None)
    monkeypatch.setattr(main.settings, "gemini_api_key", None)
    client = make_client(monkeypatch, chunks=[])
    resp = client.post("/chat", json={"question": "How long is shipping?"})
    assert resp.status_code == 500


def test_get_order_endpoint(monkeypatch):
    client = make_client(monkeypatch)
    resp = client.get("/orders/1002")
    assert resp.status_code == 200
    assert resp.json()["status"] == "shipped"
    assert client.get("/orders/9999").status_code == 404


def test_list_products(monkeypatch):
    client = make_client(monkeypatch)
    resp = client.get("/products")
    assert resp.status_code == 200
    products = resp.json()
    assert len(products) == 30
    # Real Cotopaxi catalog: 27 in stock, 3 out of stock (no quantities —
    # Shopify's public catalog does not publish inventory counts).
    assert sum(1 for p in products if p["in_stock"]) == 27
    allpa_35 = next(p for p in products if p["id"] == "7804268511293")
    assert allpa_35["name"] == "Allpa 35L Travel Pack"
    assert allpa_35["in_stock"] is False
    assert "stock" not in allpa_35  # no invented quantity, ever


def test_extract_order_id():
    assert extract_order_id("Where is my order #1002?") == "1002"
    assert extract_order_id("order 1007 status") == "1007"
    assert extract_order_id("How long does shipping take?") is None
    assert extract_order_id("Do you have the jacket in size M?") is None


def test_order_answer_wording():
    assert "was delivered on 2026-11-20" in order_answer(get_order("1001"))
    assert "out for delivery today" in order_answer(get_order("1007"))
    assert "was cancelled" in order_answer(get_order("1006"))
    assert "Estimated delivery: 2026-12-02" in order_answer(get_order("1003"))


def test_admin_upload_doc_reindexes(monkeypatch, tmp_path):
    monkeypatch.setattr(main.settings, "docs_dir", str(tmp_path))
    monkeypatch.setattr(main.settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(main.settings, "admin_token", None)
    monkeypatch.setattr(main, "embed_text", lambda text: [1.0, 0.0, 0.0])
    main._retriever = None
    client = make_client(monkeypatch)
    resp = client.post(
        "/admin/docs",
        json={"filename": "policy.md", "content": "Free returns within 30 days."},
    )
    assert resp.status_code == 200
    assert resp.json()["chunks"] >= 1
    assert (tmp_path / "policy.md").read_text() == "Free returns within 30 days."
    # Uploading again replaces the doc instead of duplicating chunks.
    resp2 = client.post(
        "/admin/docs",
        json={"filename": "policy.md", "content": "Free returns within 60 days."},
    )
    assert resp2.status_code == 200
    main._retriever = None


def test_admin_upload_doc_rejects_bad_filename(monkeypatch, tmp_path):
    monkeypatch.setattr(main.settings, "docs_dir", str(tmp_path))
    client = make_client(monkeypatch)
    assert client.post(
        "/admin/docs", json={"filename": "../secret.md", "content": "x"}
    ).status_code == 422
    assert client.post(
        "/admin/docs", json={"filename": "notes.txt", "content": "x"}
    ).status_code == 422


def test_admin_upload_doc_requires_token_when_set(monkeypatch, tmp_path):
    monkeypatch.setattr(main.settings, "docs_dir", str(tmp_path))
    monkeypatch.setattr(main.settings, "chroma_path", str(tmp_path / "chroma"))
    monkeypatch.setattr(main.settings, "admin_token", "secret-token")
    monkeypatch.setattr(main, "embed_text", lambda text: [1.0, 0.0, 0.0])
    main._retriever = None
    client = make_client(monkeypatch)
    assert client.post(
        "/admin/docs", json={"filename": "a.md", "content": "hi"}
    ).status_code == 401
    assert client.post(
        "/admin/docs",
        json={"filename": "a.md", "content": "hi"},
        headers={"X-Admin-Token": "secret-token"},
    ).status_code == 200
    main._retriever = None


class RecordingProvider(FakeProvider):
    """Fake LLM that keeps the system prompts it was given."""

    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, system_prompt: str, question: str) -> str:
        self.prompts.append(system_prompt)
        return f"Fake answer for: {question}"


def test_chat_grounds_exact_product_name_on_catalog_row(monkeypatch):
    # Regression: "How much is the Allpa 35L Travel Pack - Del Dia?"
    # (no accent) retrieved Del Día chunks for OTHER products and the
    # live draft over-refused, even though the catalog row answers it.
    # A product named exactly in the question must reach the prompt
    # as a catalog fact, even when the retrieved chunks do not name it.
    provider = RecordingProvider()
    chunks = [
        RetrievedChunk(
            "docs/products.md", 0,
            "Tasra 26L Travel Pack - Del Día — $123.75. In stock.",
        )
    ]
    client = make_client(monkeypatch, chunks=chunks, provider=provider)
    resp = client.post(
        "/chat",
        json={"question": "How much is the Allpa 35L Travel Pack - Del Dia?"},
    )
    assert resp.status_code == 200
    assert len(provider.prompts) == 1
    assert "Allpa 35L Travel Pack: $157.50" in provider.prompts[0]
    assert "out of stock" in provider.prompts[0]
    # The Del Día chunk the retriever returned must not leak in as a
    # competing catalog fact.
    assert "Tasra 26L Travel Pack: $" not in provider.prompts[0]


def test_chat_no_catalog_block_for_unnamed_or_unknown_product(monkeypatch):
    provider = RecordingProvider()
    client = make_client(monkeypatch, chunks=[], provider=provider)
    client.post("/chat", json={"question": "How much is the Quantum 99X Tent?"})
    assert provider.prompts and "Catalog products named" not in provider.prompts[0]
    client.post("/chat", json={"question": "How much is the Allpa?"})
    assert "Catalog products named" not in provider.prompts[1]


def test_load_shop_data_prefers_live_store(monkeypatch):
    """When the Admin API is configured, products/orders come from the
    live store, not the local snapshot."""
    live_products = [
        {"id": "1", "name": "Live Snowboard", "price": 100.0,
         "in_stock": True, "variants": ["Default"]}
    ]
    live_orders = [
        {"id": "9001", "customer": "Test Buyer", "status": "processing",
         "placed_date": "2026-12-02", "items": [], "total": 100.0,
         "tracking_number": None, "carrier": None,
         "estimated_delivery": None, "delivered_date": None},
    ]

    class FakeClient:
        def list_products(self, limit=250):
            return live_products

        def list_orders(self, limit=50):
            return live_orders

    monkeypatch.setattr(main.settings, "shop_url", "https://example.myshopify.com")
    monkeypatch.setattr(main.settings, "shopify_admin_token", "shpat_test")
    monkeypatch.setattr(
        "app.shopify_admin.get_client_from_env", lambda: FakeClient()
    )
    data = main.load_shop_data()
    assert [p["name"] for p in data["products"]] == ["Live Snowboard"]
    assert "9001" in data["orders"]


def test_load_shop_data_falls_back_to_local_when_live_fails(monkeypatch):
    """A dead/unreachable store must not take the agent down: the local
    snapshot is the fallback."""
    monkeypatch.setattr(main.settings, "shop_url", "https://example.myshopify.com")
    monkeypatch.setattr(main.settings, "shopify_admin_token", "shpat_test")
    monkeypatch.setattr(
        "app.shopify_admin.get_client_from_env",
        lambda: (_ for _ in ()).throw(RuntimeError("store unreachable")),
    )
    data = main.load_shop_data()
    assert len(data["products"]) == 30  # local Cotopaxi snapshot
    assert "1002" in data["orders"]
