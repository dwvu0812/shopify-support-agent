"""Tests for the eval scorer's structured-refusal contract.

Since /chat gained ``refused`` (guardrail block, below-threshold
retrieval, LLM backstop — refusals carry no citations), the scorer
must check the flag instead of trusting refusal wording. The old
scorer passed a refusal that still cited documents, and never
noticed a non-refusal case the agent had actually declined.
"""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "eval_script", ROOT / "scripts" / "eval.py"
)
eval_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_script)

REFUSAL_CASE = {
    "question": "Do you accept Bitcoin?",
    "expected": "don't know",
    "citation": None,
    "refusal": True,
}
ANSWER_CASE = {
    "question": "What is the return window?",
    "expected": "30 days",
    "citation": "returns.md",
}
UNKNOWN_ORDER_CASE = {
    "question": "Where is my order #9999?",
    "expected": "couldn't find order #9999",
    "citation": None,
}
REFUSAL_ANSWER = "I don't know — the shop documents don't cover that."


def _score_one(case, answer, citations, refused_marker="set", refused=None):
    result = {"case": case, "answer": answer, "citations": citations}
    if refused_marker == "set":
        result["refused"] = refused
    rows, correct = eval_script.score([result])
    assert correct == int(rows[0]["passed"])
    return rows[0]


def test_refusal_passes_with_flag_and_no_citations():
    row = _score_one(REFUSAL_CASE, REFUSAL_ANSWER, [], refused=True)
    assert row["passed"] and row["refused_ok"] and row["cite_ok"]


def test_refusal_with_citations_fails():
    # The pre-flag scorer scored refusals on wording only, so this
    # passed: right sentence, but citing docs it claims do not cover
    # the question.
    row = _score_one(
        REFUSAL_CASE,
        REFUSAL_ANSWER,
        [{"source": "faq.md", "chunk": 0}],
        refused=True,
    )
    assert not row["passed"] and not row["cite_ok"] and row["refused_ok"]


def test_refusal_wording_without_flag_fails():
    row = _score_one(REFUSAL_CASE, REFUSAL_ANSWER, [], refused=False)
    assert not row["passed"] and not row["refused_ok"]


def test_missing_refused_flag_fails_instead_of_parsing_text():
    # A server too old to send the flag must not silently pass on
    # wording — that fallback is what the structured contract removed.
    row = _score_one(REFUSAL_CASE, REFUSAL_ANSWER, [], refused_marker="omit")
    assert not row["passed"] and not row["refused_ok"]


def test_answer_case_declined_by_agent_fails():
    row = _score_one(
        ANSWER_CASE,
        "Returns are accepted within 30 days.",
        [{"source": "returns.md", "chunk": 0}],
        refused=True,
    )
    assert not row["passed"] and row["fact_ok"] and row["cite_ok"]
    assert not row["refused_ok"]


def test_answer_case_passes_with_refused_false():
    row = _score_one(
        ANSWER_CASE,
        "Returns are accepted within 30 days.",
        [{"source": "returns.md", "chunk": 0}],
        refused=False,
    )
    assert row["passed"]


def test_unknown_order_is_an_answer_not_a_refusal():
    # /chat keeps refused=false for order-not-found; the scorer must
    # not let that case pass as a refusal either.
    ok = _score_one(
        UNKNOWN_ORDER_CASE,
        "I couldn't find order #9999.",
        [],
        refused=False,
    )
    assert ok["passed"]
    declined = _score_one(
        UNKNOWN_ORDER_CASE,
        "I couldn't find order #9999.",
        [],
        refused=True,
    )
    assert not declined["passed"] and not declined["refused_ok"]


def _write_cases(tmp_path, cases):
    path = tmp_path / "cases.json"
    path.write_text(
        cases if isinstance(cases, str) else json.dumps(cases), encoding="utf-8"
    )
    return path


def test_load_cases_accepts_the_shipped_eval_set():
    cases = eval_script.load_cases(ROOT / "scripts" / "eval_cases.json")
    assert len(cases) == 34


def test_load_cases_rejects_empty_and_malformed_files(tmp_path):
    # An empty list used to reach the accuracy line and divide by
    # zero; invalid JSON dumped a raw traceback.
    with pytest.raises(ValueError, match="non-empty"):
        eval_script.load_cases(_write_cases(tmp_path, []))
    with pytest.raises(ValueError, match="invalid JSON"):
        eval_script.load_cases(_write_cases(tmp_path, "[{"))


def test_load_cases_names_the_broken_case(tmp_path):
    broken = [ANSWER_CASE, {"question": "No expected fact?", "citation": None}]
    with pytest.raises(ValueError, match="case 2.*'expected'"):
        eval_script.load_cases(_write_cases(tmp_path, broken))
    missing_citation = [{"question": "Q?", "expected": "fact"}]
    with pytest.raises(ValueError, match="'citation'"):
        eval_script.load_cases(_write_cases(tmp_path, missing_citation))


def test_load_cases_rejects_refusal_with_citation_and_duplicates(tmp_path):
    # A refusal case with a citation can never pass the scorer, so it
    # must fail at load time instead of reading as an agent regression.
    impossible = [dict(REFUSAL_CASE, citation="faq.md")]
    with pytest.raises(ValueError, match="refusal cases must have citation null"):
        eval_script.load_cases(_write_cases(tmp_path, impossible))
    duplicated = [ANSWER_CASE, dict(ANSWER_CASE)]
    with pytest.raises(ValueError, match="duplicate question"):
        eval_script.load_cases(_write_cases(tmp_path, duplicated))
