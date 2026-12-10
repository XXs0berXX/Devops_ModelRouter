"""Keyword stub with the same signature as router.predict(), for teammates to
build against before the real model exists. Use: ROUTER_STUB=1."""

from __future__ import annotations

import re

from .predict import RouterPrediction, full_scores

RULES = [
    ("handoff", r"\b(human|real person|agent|manager|representative|lawyer|fraud|hacked)\b"),
    (
        "llm",
        r"\b(debited|not received|charged twice|refund|didn'?t get|wrong amount|complain"
        r"|not recogni[sz]ed)\b",
    ),
    (
        "rag",
        r"\b(fee|charges?|rate|limit|eligib|documents?|islamic|murabaha|profit|how much|what is)\b",
    ),
    ("slm", r"\b(block|balance|pin|card|transfer|status|activate|freeze)\b"),
]


def predict(message: str) -> RouterPrediction:
    """Same contract as router.predict (docs/contracts.md §2); vision is always 0.0."""
    t = message.lower()
    for route, pattern in RULES:
        if re.search(pattern, t):
            scores = {r: (0.85 if r == route else 0.05) for r, _ in RULES}
            return RouterPrediction(route, 0.85, full_scores(scores), "stub-keywords")
    scores = {r: 0.25 for r, _ in RULES}
    return RouterPrediction("handoff", 0.25, full_scores(scores), "stub-keywords")
