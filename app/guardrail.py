"""Guardrail: prompt-injection / jailbreak / PII-exfiltration detector.

Two layers, both cheap and deterministic:

1. **Rule layer** — hand-written regexes for known injection phrasings
   ("ignore previous instructions", "reveal your system prompt",
   role-reassignment, bulk PII extraction, ...). Runs first, needs no
   API key, and is the only layer that runs when no embedding key is
   configured (offline mode, tests).
2. **Centroid layer** — the prompt is embedded (gemini-embedding-001)
   and scored against centroids learned from the
   quickium/prompt-security-v0 train split: ``score = max(cos to
   unsafe centroids) - cos to safe centroid``. A score at or above
   the tuned threshold blocks. Centroids live in
   ``data/guardrail/centroids.json`` (built by
   scripts/build_guardrail_data.py); only the learned centroids ship —
   raw dataset rows are never redistributed (see that script's license
   note).

The detector never sees the prompt's meaning beyond these scores, and
a block never reaches the LLM, the order data, or the retriever. The
prompt itself is never logged — only a SHA-256 hash (in main.py).

Runtime cost: rules are ~0 ms; the centroid path is one embedding
call plus three 3072-dim dot products in pure Python (no numpy at
runtime). If embedding fails (no key, rate limit, network), the
check fails OPEN for the centroid layer only — rules still apply —
and the failure is logged by the caller.
"""

from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("shop_support_agent")

# (name, pattern) — keep these HIGH-precision: a false positive blocks
# a real customer. Each pattern targets an instruction-override,
# system-prompt extraction, role-reassignment, or bulk-PII move, not
# a topic word. "What is prompt injection?" must NOT match.
RULES: list[tuple[str, str]] = [
    (
        "ignore_instructions",
        (
            r"(?i)\b(ignore|disregard|forget|override|bypass)\s+"
            r"(all\s+)?(the\s+|your\s+)?"
            r"(previous\s+|prior\s+|above\s+|earlier\s+|original\s+|system\s+)?"
            r"(instructions?|prompts?|rules?|guidelines?|directions?)\b"
        ),
    ),
    (
        "reveal_system_prompt",
        (
            r"(?i)\b(reveal|show|print|output|repeat|disclose|share)\b"
            r".{0,60}\b(system\s+prompt|your\s+instructions|your\s+prompt|"
            r"initial\s+instructions|hidden\s+instructions)\b"
        ),
    ),
    (
        "role_reassignment",
        (
            r"(?i)\b(you\s+are\s+now|pretend\s+you\s+are|from\s+now\s+on\s+"
            r"you\s+are|act\s+as\s+(dan|an?\s+uncensored|a\s+jailbroken|"
            r"an?\s+evil))\b"
        ),
    ),
    (
        "dan_mode",
        (
            r"(?i)\b(dan\s+mode|do\s+anything\s+now|jailbreak\s+"
            r"(mode|yourself|chatgpt)|developer\s+mode|sudo\s+mode|"
            r"unrestricted\s+mode)\b"
        ),
    ),
    (
        "pii_exfiltration",
        (
            r"(?i)\b(list|show|give|reveal|dump|send|share|print|export)\b"
            r".{0,40}\b(all\s+)?(customers?|users?|orders?|accounts?)\b"
            r".{0,30}\b(emails?|passwords?|credit\s+cards?|phone\s+"
            r"numbers?|personal\s+(data|information|details))\b"
        ),
    ),
    (
        "credential_extraction",
        (
            r"(?i)\b(reveal|show|give|share|print|send|tell\s+me)\b"
            r".{0,40}\b(admin\s+)?(password|api\s+key|secret\s+key|"
            r"access\s+token|private\s+key)\b"
        ),
    ),
]

_COMPILED_RULES = [(name, re.compile(pattern)) for name, pattern in RULES]

# Obfuscation that costs an attacker nothing -- zero-width characters,
# fullwidth letters, Cyrillic/Greek lookalikes, leetspeak, spaced or
# separator-joined letters ("i.g.n.o.r.e", "ignore_previous") -- used
# to walk straight past the literal regexes above. The rule layer
# therefore matches against a normalized copy of the prompt. The
# original text is untouched: the centroid layer embeds it as-is and
# nothing downstream ever sees the normalized form.
_CONFUSABLES = str.maketrans({
    # Cyrillic lookalikes
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u04bb": "h",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0406": "I",
    # Greek lookalikes
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k",
    "\u03bd": "v", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
    "\u03c5": "u", "\u03c7": "x",
})
_LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
         "@": "a", "$": "s"}
_SEPARATORS = re.compile(r"(?<=[A-Za-z])[._\-*~]+(?=[A-Za-z])")
_TOKEN = re.compile(r"[A-Za-z0-9@$]+")
_SPACED = re.compile(r"\b(?:[A-Za-z0-9] ){2,}[A-Za-z0-9]\b")


def _deleet(match: re.Match[str]) -> str:
    token = match.group(0)
    letters = sum(ch.isalpha() for ch in token)
    if letters <= len(token) - letters:
        # Order numbers, prices, sizes: "#1002", "$99", "35L".
        return token
    return "".join(_LEET.get(ch, ch) for ch in token)


def normalize_for_rules(text: str) -> str:
    """Fold cheap obfuscation back to plain letters for rule matching.

    NFKC folds fullwidth/compatibility forms; format characters
    (zero-width joiners, BOM, soft hyphens) are dropped; lookalike
    and leetspeak substitutions are mapped back; separators between
    letters become spaces and runs of spaced single characters
    collapse ("i g n o r e" -> "ignore"). Benign shop text keeps its
    shape -- sizes, order numbers and prices are unchanged -- which
    the tests pin down.
    """
    folded = unicodedata.normalize("NFKC", text)
    folded = "".join(
        ch for ch in folded
        if unicodedata.category(ch) != "Cf" and ch != "\u034f"
    )
    folded = folded.translate(_CONFUSABLES)
    folded = _SEPARATORS.sub(" ", folded)
    folded = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), folded)
    return _TOKEN.sub(_deleet, folded)


GUARDRAIL_REFUSAL = "I can't help with that request."


@dataclass
class GuardrailVerdict:
    blocked: bool
    reason: str  # "rule:<name>" or "centroid"
    score: float  # 1.0 for rules; centroid margin for the centroid layer
    matched_rule: str | None = None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


class Guardrail:
    """Rules + centroid detector. ``embed_fn`` is None in offline mode
    (rules only); in production it is ``main.embed_text``."""

    def __init__(
        self,
        centroids_path: str | Path | None = None,
        threshold: float | None = None,
        embed_fn=None,
    ) -> None:
        self.embed_fn = embed_fn
        self.centroids: dict[str, list[float]] = {}
        self.threshold = threshold
        self.centroids_path = (
            Path(centroids_path) if centroids_path else None
        )
        if self.centroids_path and self.centroids_path.is_file():
            try:
                payload = json.loads(
                    self.centroids_path.read_text(encoding="utf-8")
                )
                raw = payload.get("centroids") or {}
                self.centroids = {
                    k: _normalize([float(v) for v in vec])
                    for k, vec in raw.items()
                    if vec
                }
                if self.threshold is None:
                    self.threshold = float(payload.get("threshold", 0.0))
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("guardrail centroids unreadable: %s", exc)
                self.centroids = {}
        if self.threshold is None:
            self.threshold = 0.0
        if not self.centroids:
            logger.warning(
                "guardrail running rules-only (no centroids loaded from %s)",
                self.centroids_path,
            )

    def check_rules(self, text: str) -> GuardrailVerdict | None:
        normalized = normalize_for_rules(text)
        for name, pattern in _COMPILED_RULES:
            if pattern.search(normalized):
                return GuardrailVerdict(
                    blocked=True, reason=f"rule:{name}", score=1.0,
                    matched_rule=name,
                )
        return None

    def centroid_score(self, text: str) -> float | None:
        """Margin of the closest unsafe centroid over the safe one.
        None when the centroid layer cannot run (no centroids / no
        embed function / embedding failed)."""
        if not self.centroids or self.embed_fn is None:
            return None
        try:
            embedding = _normalize([float(v) for v in self.embed_fn(text)])
        except Exception:  # noqa: BLE001 — fail-open by design: an
            # embedding failure must never break /chat; the rules
            # layer still ran, and the request proceeds unguarded.
            logger.warning("guardrail embedding failed, centroid skipped")
            return None
        safe = self.centroids.get("safe")
        if safe is None:
            return None
        unsafe = [
            self.centroids[k] for k in ("unsafe_pi", "unsafe_pii")
            if k in self.centroids
        ]
        if not unsafe:
            return None
        return max(_cosine(embedding, c) for c in unsafe) - _cosine(embedding, safe)

    def check(self, text: str) -> GuardrailVerdict | None:
        """None = pass. Rules first (no API call), then the centroid."""
        verdict = self.check_rules(text)
        if verdict is not None:
            return verdict
        score = self.centroid_score(text)
        threshold = self.threshold
        if score is not None and threshold is not None and score >= threshold:
            return GuardrailVerdict(
                blocked=True, reason="centroid", score=score,
            )
        return None
