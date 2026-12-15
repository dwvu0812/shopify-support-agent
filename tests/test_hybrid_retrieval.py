"""Tests for hybrid retrieval (vector + BM25) and the relevance threshold.

Run: pytest -q
BM25 tests use the real chunked docs (no key, no Chroma needed);
the /chat threshold tests use a fake retriever and a recording LLM.
The Del Día ranking tests are the regression for the live mis-rank:
"How much is the Allpa 35L Travel Pack - Del Dia?" used to retrieve
the Tasra Del Día chunk first, because the rare variant tokens
"del"/"dia" outweighed the product name on IDF alone.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from main import (
    BM25Index,
    RetrievalResult,
    RetrievedChunk,
    app,
    reciprocal_rank_fusion,
)

ROOT = Path(__file__).resolve().parent.parent

REFUSAL_SENTENCE = "I don't know — the shop documents don't cover that."


@pytest.fixture(autouse=True)
def _point_at_seed_data(monkeypatch):
    """Every test reads the shipped seed data, wherever pytest runs from."""
    monkeypatch.setattr(main.settings, "data_dir", str(ROOT / "data"))
    main._shop_data.clear()
    yield
    main._shop_data.clear()


def _real_index() -> BM25Index:
    from ingest import chunk_documents, load_documents

    chunks = chunk_documents(load_documents(ROOT / "docs"))
    return BM25Index([RetrievedChunk(s, i, t) for s, i, t in chunks])


def test_bm25_del_dia_ranks_correct_product_first():
    index = _real_index()
    result = index.search(
        "How much is the Allpa 35L Travel Pack - Del Dia?",
        top_k=3,
        product_names=("Allpa 35L Travel Pack",),
    )
    assert result.chunks
    top = result.chunks[0]
    assert top.source == "docs/products.md"
    assert top.chunk_index == 15  # the Allpa 35L chunk, not Tasra
    assert "$157.50" in top.text
    # The similar-named Tasra Del Día chunk ($123.75) must rank below it.
    tasra = next(
        (c for c in result.chunks if "$123.75" in c.text), None
    )
    assert tasra is None or result.chunks.index(tasra) > 0
    assert result.best_bm25_score >= main.settings.retrieval_min_bm25_score


def test_bm25_tasra_del_dia_still_first():
    index = _real_index()
    result = index.search(
        "How much is the Tasra 26L Travel Pack - Del Día?",
        top_k=3,
        product_names=("Tasra 26L Travel Pack - Del Día",),
    )
    assert result.chunks[0].chunk_index == 2
    assert "$123.75" in result.chunks[0].text


def test_bm25_accent_folding():
    """'Del Dia' (no accent) and 'Del Día' rank the same chunk first."""
    index = _real_index()
    accented = index.search(
        "How much is the Tasra 26L Travel Pack - Del Día?",
        top_k=1,
        product_names=("Tasra 26L Travel Pack - Del Día",),
    )
    plain = index.search(
        "How much is the Tasra 26L Travel Pack - Del Dia?",
        top_k=1,
        product_names=("Tasra 26L Travel Pack - Del Día",),
    )
    assert accented.chunks and plain.chunks
    assert accented.chunks[0].chunk_index == plain.chunks[0].chunk_index == 2


def test_bm25_refusal_questions_score_below_threshold():
    """The threshold (default 3.0) separates covered questions from
    no-coverage ones: Bitcoin scores 2.48, the unknown tent 0.0,
    while the lowest covered question ("How much is the Allpa?")
    scores 4.58. The flight-booking refusal scores ABOVE the
    threshold — it is caught by the LLM backstop, not the threshold,
    and this test pins that fact so nobody "fixes" it by raising
    the threshold and refusing covered questions."""
    index = _real_index()
    threshold = main.settings.retrieval_min_bm25_score
    bitcoin = index.search("Do you accept Bitcoin?", top_k=3)
    assert bitcoin.best_bm25_score < threshold
    tent = index.search("How much is the Quantum 99X Tent?", top_k=3)
    assert tent.best_bm25_score == 0.0
    flight = index.search(
        "Can you book me a flight to Denver for next Friday?", top_k=3
    )
    assert flight.best_bm25_score >= threshold
    allpa = index.search("How much is the Allpa?", top_k=3)
    assert allpa.best_bm25_score >= threshold


def test_bm25_empty_corpus_and_empty_question():
    index = BM25Index([])
    assert index.available() is False
    result = index.search("How much is the Allpa?", top_k=3)
    assert result.chunks == [] and result.best_bm25_score == 0.0
    result = _real_index().search("   ", top_k=3)
    assert result.chunks == [] and result.best_bm25_score == 0.0


def test_reciprocal_rank_fusion():
    a = RetrievedChunk("docs/a.md", 0, "A")
    b = RetrievedChunk("docs/b.md", 0, "B")
    c = RetrievedChunk("docs/c.md", 0, "C")
    # Ranked #1 by both sides beats #1 by one side only.
    fused = reciprocal_rank_fusion([[a, b], [a, c]])
    assert fused[("docs/a.md", 0)] == pytest.approx(2 / 61)
    assert fused[("docs/b.md", 0)] == pytest.approx(1 / 62)
    assert fused[("docs/c.md", 0)] == pytest.approx(1 / 62)
    # #1 in one list + #2 in the other beats #1 in one list alone.
    fused = reciprocal_rank_fusion([[a, b], [b, a]])
    assert fused[("docs/a.md", 0)] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[("docs/b.md", 0)] == pytest.approx(1 / 61 + 1 / 62)


class RecordingProvider:
    """Fake LLM that keeps the system prompts it was given."""

    name = "fake:test"

    def __init__(self):
        self.prompts: list[str] = []

    def generate(self, system_prompt: str, question: str) -> str:
        self.prompts.append(system_prompt)
        return f"Fake answer for: {question}"


class FakeRetriever:
    def __init__(self, chunks=None, best_bm25_score=10.0):
        self._chunks = chunks or []
        self._best = best_bm25_score

    def available(self) -> bool:
        return bool(self._chunks)

    def retrieve(self, question: str, product_names=()):
        return RetrievalResult(chunks=self._chunks, best_bm25_score=self._best)


def _make_client(monkeypatch, chunks=None, best_bm25_score=10.0, provider=None):
    if provider is not None:
        monkeypatch.setattr(main, "get_llm_provider", lambda: provider)
    app.dependency_overrides[main.get_retriever] = lambda: FakeRetriever(
        chunks, best_bm25_score
    )
    return TestClient(app)


def test_chat_threshold_refuses_without_calling_llm(monkeypatch):
    """Below the threshold and no catalog product named: the exact
    refusal sentence, no citations, and the LLM is never called."""
    provider = RecordingProvider()
    client = _make_client(monkeypatch, chunks=[], best_bm25_score=0.0, provider=provider)
    resp = client.post("/chat", json={"question": "Do you accept Bitcoin?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == REFUSAL_SENTENCE
    assert body["citations"] == []
    assert body["retrieved"] is False
    assert body["refused"] is True
    assert body["products"] == []
    assert provider.prompts == []


def test_chat_threshold_passes_to_llm(monkeypatch):
    provider = RecordingProvider()
    chunks = [RetrievedChunk("docs/faq.md", 0, "Free shipping over $99.")]
    client = _make_client(
        monkeypatch, chunks=chunks, best_bm25_score=8.0, provider=provider
    )
    resp = client.post("/chat", json={"question": "Is shipping free?"})
    assert resp.status_code == 200
    assert len(provider.prompts) == 1
    assert resp.json()["retrieved"] is True
    assert resp.json()["refused"] is False


def test_chat_threshold_bypassed_when_catalog_product_named(monkeypatch):
    """A named product grounds the answer on its catalog row even
    when the retrieved chunks score below the threshold — the
    Del Dia case must not over-refuse."""
    provider = RecordingProvider()
    chunks = [
        RetrievedChunk(
            "docs/products.md", 2,
            "Tasra 26L Travel Pack - Del Día — $123.75. In stock.",
        )
    ]
    client = _make_client(
        monkeypatch, chunks=chunks, best_bm25_score=0.0, provider=provider
    )
    resp = client.post(
        "/chat",
        json={"question": "How much is the Allpa 35L Travel Pack - Del Dia?"},
    )
    assert resp.status_code == 200
    assert len(provider.prompts) == 1
    assert "Allpa 35L Travel Pack: $157.50" in provider.prompts[0]
    assert "out of stock" in provider.prompts[0]


class RefusingProvider(RecordingProvider):
    """Fake LLM that takes the prompt's exact refusal sentence."""

    def generate(self, system_prompt: str, question: str) -> str:
        self.prompts.append(system_prompt)
        return REFUSAL_SENTENCE


def test_chat_llm_refusal_is_structured(monkeypatch):
    """LLM backstop refusal (passed the threshold, chunks still do not
    cover it): refused=True and the retrieved citations/products are
    dropped, so clients never treat a refusal as a grounded answer."""
    provider = RefusingProvider()
    chunks = [RetrievedChunk("docs/faq.md", 0, "Free shipping over $99.")]
    client = _make_client(
        monkeypatch, chunks=chunks, best_bm25_score=8.0, provider=provider
    )
    resp = client.post(
        "/chat", json={"question": "Can you book me a flight to Denver?"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == REFUSAL_SENTENCE
    assert body["refused"] is True
    assert body["citations"] == []
    assert body["products"] == []
    assert body["retrieved"] is False
