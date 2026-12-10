"""Keyword stub with the same signature as router.predict(), for teammates to
build against before the real model exists. Use: ROUTER_STUB=1."""

from __future__ import annotations

import re

from .predict import RouteScores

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


def predict(text: str) -> RouteScores:
    t = text.lower()
    for route, pattern in RULES:
        if re.search(pattern, t):
            probs = {r: (0.85 if r == route else 0.05) for r, _ in RULES}
            return RouteScores(route, 0.85, probs, "stub-keywords")
    probs = {r: 0.25 for r, _ in RULES}
    return RouteScores("handoff", 0.25, probs, "stub-keywords")
