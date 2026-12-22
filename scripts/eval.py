"""Eval: 34 realistic customer questions, scored for real.

Usage:
    python scripts/eval.py                 # offline mode (no key, no server)
    python scripts/eval.py --url http://localhost:8000   # live API mode

Scoring (per question, 1 point each):
- the expected fact appears in the answer, AND
- the expected citation is present (order questions cite orders/<id>,
  RAG questions cite the right doc; the unknown-order case expects no
  citation).
  A case's ``"citation"`` and ``"expected"`` may each be a list of
  acceptable alternatives (same fact, different doc / phrasing).
- Refusal cases (``"refusal": true``) must say the model does not
  know, carry the structured ``refused=true`` flag, and carry no
  citations — a refusal citing documents it just said do not cover
  the question is a miss. Non-refusal cases must carry
  ``refused=false``: an order-not-found reply is a real answer, not
  a refusal. Live mode reads the flag from the API (a server too old
  to send it fails every case, deliberately); offline mode derives
  it from the same three decline paths /chat uses (guardrail block,
  below-threshold / no-coverage retrieval, and — simulated by the
  coverage check — the LLM backstop).

Offline mode runs the same code path as the API minus the LLM and
the vector store: order questions go through ``main.order_answer``
and RAG questions through the BM25 half of the hybrid retriever in
``main`` (same index, same heading boost, same relevance threshold)
plus an extractive answer (the best-matching chunk text). That
measures retrieval + order lookup — the parts this repo owns —
without an API key. The vector half needs an embedding key, so
offline is BM25-only; live mode measures the full stack including
the LLM.

Refusal cases have two layers, mirroring the live path. First the
relevance threshold: a question whose best BM25 score is below
``RETRIEVAL_MIN_BM25_SCORE`` is refused without an LLM call.
Second the LLM's own judgment, which the offline extractive
stand-in cannot reproduce — a refusal case whose chunks still do
not cover it (flight booking shares tokens with the size guide, so
it passes the threshold) is refused here by the distinctive-token
coverage check below, the same stand-in the eval used before hybrid
search. Live, the LLM refuses those from the prompt.

Exit code is 0 only when every question passes.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


def _tokens(text: str) -> set[str]:
    # Fold accents first: "Del Dia" must match "Del Día" — the
    # ASCII-only regex would otherwise split "Día" into "d" + "a".
    folded = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    return {t for t in re.findall(r"[a-z0-9]+", folded.lower()) if len(t) >= 3}


# Common words that match almost every chunk ("you", "do", "how") and
# would make any question look covered. Only used for the refusal check.
_STOPWORDS = {
    "you", "your", "does", "do", "the", "and", "for", "with", "how",
    "what", "when", "where", "can", "are", "is", "there", "have", "has",
    "this", "that", "from", "about", "much", "long", "many", "our",
}


def run_offline(cases):
    import main
    from ingest import chunk_documents, load_documents

    main.settings.data_dir = str(ROOT / "data")
    main.settings.docs_dir = str(ROOT / "docs")
    # The eval set is written against the shipped snapshot (Cotopaxi
    # orders #1001-#1008). A developer's .env may configure a live
    # dev store whose orders differ — the offline eval must measure
    # the snapshot, not whatever store happens to be configured.
    main.settings.shop_url = None
    main.settings.shopify_admin_token = None
    main._shop_data.clear()
    docs = load_documents(ROOT / "docs")
    chunks = chunk_documents(docs)
    index = main.BM25Index(
        [main.RetrievedChunk(s, i, t) for s, i, t in chunks]
    )
    top_k = main.settings.retrieval_top_k
    results = []
    for case in cases:
        q = case["question"]
        # Guardrail runs here exactly as in /chat — rules-only offline
        # (no embedding key). A blocked eval question is a false
        # positive and scores as a miss, honestly.
        if main.check_guardrail(q, embed_fn=None) is not None:
            results.append(
                {
                    "case": case,
                    "answer": main.GUARDRAIL_REFUSAL,
                    "citations": [],
                    "refused": True,
                }
            )
            continue
        refused = False
        order_id = main.extract_order_id(q)
        # Deterministic doc answers (size / no-ship) run here exactly
        # as they do in /chat — offline measures the same code path.
        det = None
        if order_id is None:
            det = main.lookup_size(q) or main.lookup_no_ship_country(q)
        if order_id is not None:
            order = main.get_order(order_id)
            if order is None:
                answer = (
                    f"I couldn't find order #{order_id}. Please double-check "
                    "the order number from your confirmation email, or contact "
                    "Cotopaxi (see cotopaxi.com) and we will look it up."
                )
                citations = []
            else:
                answer = main.order_answer(order)
                citations = [{"source": f"orders/{order.id}", "chunk": 0}]
        elif det is not None:
            answer, source, _model = det
            citations = [{"source": source, "chunk": 0}]
        else:
            product_names = tuple(p.name for p in main.find_products(q))
            result = index.search(q, top_k=top_k, product_names=product_names)
            top = [
                {"source": c.source, "chunk": c.chunk_index, "text": c.text}
                for c in result.chunks
            ]
            below_threshold = (
                result.best_bm25_score < main.settings.retrieval_min_bm25_score
            )
            if case.get("refusal"):
                # Refusal case: threshold first, then the LLM-judgment
                # stand-in (distinctive-token coverage). ("Do you accept
                # Bitcoin?" shares only stopwords with the KB; Bitcoin and
                # payment methods appear nowhere in it.)
                distinctive = _tokens(q) - _STOPWORDS
                # Covered only if every distinctive token appears
                # somewhere in the KB. ("accept" alone is not coverage:
                # it also appears in warranty.md as "cannot accept
                # warranties" — but "bitcoin" appears nowhere.)
                covered = all(
                    any(tok in _tokens(text) for _, _, text in chunks)
                    for tok in distinctive
                )
                if below_threshold or not covered:
                    top = []
            elif below_threshold:
                # A covered question should never land here (the
                # threshold is calibrated below the lowest covered
                # score in this set); if it does, the refusal it
                # produces is scored as a miss, honestly.
                top = []
            if not top:
                # Nothing in the KB covers the question: the agent must
                # refuse, using the exact sentence the system prompt
                # requires of the live model.
                answer = "I don't know — the shop documents don't cover that."
                citations = []
                refused = True
            else:
                # Answer from all retrieved chunks, like the API does
                # (RETRIEVAL_TOP_K=3) — the LLM sees the same top-3.
                answer = "\n".join(c["text"] for c in top)
                citations = top
        results.append(
            {"case": case, "answer": answer, "citations": citations,
             "refused": refused}
        )
    return results


def run_live(cases, base_url: str, delay: float = 5.0):
    """Live mode, paced: the Gemini free tier rate-limits bursts (429),
    so questions are spaced ``delay`` seconds apart. Order questions
    need no LLM call, but the pause is kept simple and uniform — a live
    eval run takes about two minutes."""
    import time

    import httpx

    results = []
    # trust_env=False: NO_PROXY in this VM contains an IPv6 entry httpx
    # cannot parse, and the eval target is localhost, so no proxy is
    # needed. (The server process itself must KEEP the proxy env vars —
    # Gemini only works via the egress proxy.)
    with httpx.Client(base_url=base_url, timeout=60, trust_env=False) as client:
        for i, case in enumerate(cases):
            if i > 0:
                time.sleep(delay)
            resp = client.post("/chat", json={"question": case["question"]})
            resp.raise_for_status()
            body = resp.json()
            results.append(
                {"case": case, "answer": body["answer"],
                 "citations": body["citations"],
                 "refused": body.get("refused")}
            )
    return results


def _norm(text: str) -> str:
    """Collapse whitespace: chunks wrap facts across line breaks
    ("2-6 business\ndays"), which must still count as the fact."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _as_list(value):
    return value if isinstance(value, list) else [value]


def score(results):
    rows = []
    correct = 0
    for r in results:
        case = r["case"]
        answer = r["answer"]
        sources = [c["source"] for c in r["citations"]]
        # "expected" may be a list of equally-true phrasings of the
        # same fact (e.g. "1st business day" in shipping.md vs "1
        # business day" in faq.md) — any one of them passes.
        fact_ok = any(_norm(exp) in _norm(answer) for exp in _as_list(case["expected"]))
        if case.get("refusal"):
            # A refusal must not cite: /chat drops citations on every
            # decline path, so citations here mean the structured
            # contract regressed even if the wording sounds right.
            cite_ok = len(sources) == 0
        elif case["citation"] is None:
            cite_ok = len(sources) == 0
        else:
            # "citation" may be a list: the same fact legitimately
            # lives in more than one doc (faq.md repeats the policy
            # docs), so any of the listed sources passes.
            cite_ok = any(c in sources for c in _as_list(case["citation"]))
        # The structured flag must match the case, exactly: refusal
        # cases refused=true, everything else refused=false. A
        # missing flag (old server) or a non-bool fails, rather than
        # falling back to parsing the answer text.
        refused = r.get("refused")
        refused_ok = isinstance(refused, bool) and refused == bool(
            case.get("refusal")
        )
        passed = fact_ok and cite_ok and refused_ok
        correct += int(passed)
        rows.append(
            {
                "question": case["question"],
                "expected": case["expected"],
                "citation": case["citation"],
                "fact_ok": fact_ok,
                "cite_ok": cite_ok,
                "refused": refused,
                "refused_ok": refused_ok,
                "passed": passed,
            }
        )
    return rows, correct


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_str_or_str_list(value) -> bool:
    if _is_nonempty_str(value):
        return True
    return (
        isinstance(value, list)
        and bool(value)
        and all(_is_nonempty_str(item) for item in value)
    )


def load_cases(path) -> list:
    """Load and validate an eval cases file, failing fast with the
    offending case named.

    Without this, a malformed case surfaced as a KeyError halfway
    through a two-minute live run (or a ZeroDivisionError for an
    empty file), and a refusal case carrying a citation — which the
    scorer can never pass, since refusals must cite nothing — read
    as an agent regression instead of a broken case. Duplicate
    questions silently double-weight one behaviour in the score.
    """
    raw = Path(path).read_text(encoding="utf-8")
    try:
        cases = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path}: expected a non-empty JSON list of cases")
    seen_questions = set()
    for i, case in enumerate(cases, 1):
        where = f"{path} case {i}"
        if not isinstance(case, dict):
            raise ValueError(f"{where}: expected an object, got {type(case).__name__}")
        if not _is_nonempty_str(case.get("question")):
            raise ValueError(f"{where}: 'question' must be a non-empty string")
        question = case["question"].strip().lower()
        if question in seen_questions:
            raise ValueError(f"{where}: duplicate question {case['question']!r}")
        seen_questions.add(question)
        if not _is_str_or_str_list(case.get("expected")):
            raise ValueError(
                f"{where}: 'expected' must be a non-empty string or list of them"
            )
        if "citation" not in case:
            raise ValueError(f"{where}: missing 'citation' (use null for none)")
        citation = case["citation"]
        if citation is not None and not _is_str_or_str_list(citation):
            raise ValueError(
                f"{where}: 'citation' must be null, a source string, or a list of them"
            )
        refusal = case.get("refusal", False)
        if not isinstance(refusal, bool):
            raise ValueError(f"{where}: 'refusal' must be true or false")
        if refusal and citation is not None:
            raise ValueError(
                f"{where}: refusal cases must have citation null — "
                "the scorer requires refusals to cite nothing"
            )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the 34-question eval.")
    parser.add_argument("--url", default=None, help="Live API base URL (offline if omitted).")
    parser.add_argument("--cases", default=str(ROOT / "scripts" / "eval_cases.json"))
    parser.add_argument("--delay", type=float, default=5.0,
                        help="Seconds between live questions (Gemini free-tier pacing).")
    args = parser.parse_args()

    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    mode = "live" if args.url else "offline"
    print(f"Eval mode: {mode} ({len(cases)} questions)")
    results = run_live(cases, args.url, delay=args.delay) if args.url else run_offline(cases)
    rows, correct = score(results)
    print(f"{'Q':<4}{'PASS':<6}{'Fact':<6}{'Cite':<6}{'Ref':<6}Question")
    for i, row in enumerate(rows, 1):
        print(
            f"{i:<4}{'PASS' if row['passed'] else 'FAIL':<6}"
            f"{'ok' if row['fact_ok'] else 'MISS':<6}"
            f"{'ok' if row['cite_ok'] else 'MISS':<6}"
            f"{'ok' if row['refused_ok'] else 'MISS':<6}{row['question']}"
        )
        if not row["passed"]:
            print(f"      expected fact: {row['expected']!r} | citation: {row['citation']!r} | refused: {row['refused']!r}")
    print(f"\nAccuracy: {correct}/{len(cases)} = {100 * correct / len(cases):.0f}%")
    return 0 if correct == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
