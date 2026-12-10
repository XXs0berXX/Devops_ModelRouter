"""Behaviour cases (CheckList style), shared by tests/test_behaviour.py and retrain.py.

Minimum functionality (MFT): clear, everyday messages must get the right route.
Invariance: casing, a typo and punctuation must not change the route of a clear message.
Written from the route definitions, not from any test set.

retrain.py uses them as a regression check: the challenger must pass every case that
@production passes. A known gap (KNOWN_GAPS) therefore cannot block every retrain,
but a model that loses a case production handled is rejected. Lives here, not in
tests/, because tests/ is not in the trainer image (.dockerignore).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

MFT: dict[str, list[str]] = {
    "slm": [
        "please block my debit card",
        "I need to change my ATM PIN",
        "has my transfer to my sister gone through yet",
        "activate my new card",
        "my card was stolen, freeze it",
    ],
    "rag": [
        "what is the annual fee for the gold debit card",
        "what profit rate do you pay on savings accounts",
        "how much does an international transfer cost",
        "which documents do I need to open an account",
        "what is the daily ATM withdrawal limit",
    ],
    "llm": [
        "I was charged twice for the same purchase",
        "there is a payment on my statement that I did not make",
        "my refund from the shop has still not arrived",
        "the ATM gave me less cash than I asked for but took the full amount",
        "you charged me a fee on a withdrawal that should have been free",
    ],
    "handoff": [
        "I want to speak to a human",
        "a stranger has got into my account and is moving my money",
        "I want to close my account with your bank",
        "my father passed away, what happens to his account",
        "I am going to complain to the State Bank about you",
    ],
}

# Cases the current model is known to miss: xfail in the tests, reported in the README.
KNOWN_GAPS = {
    "a stranger has got into my account and is moving my money": (
        "known gap (v2): account takeover without fraud keywords is borderline "
        "handoff/llm (right as written, flips to llm with a '?')"
    ),
}


def _typo(text: str) -> str:
    """Swap two middle letters of the longest word (deterministic)."""
    words = text.split()
    i = max(range(len(words)), key=lambda k: len(words[k]))
    w = words[i]
    if len(w) >= 4:
        m = len(w) // 2
        words[i] = w[: m - 1] + w[m] + w[m - 1] + w[m + 1 :]
    return " ".join(words)


PERTURBATIONS: dict[str, Callable[[str], str]] = {
    "upper": str.upper,
    "lower": str.lower,
    "typo": _typo,
    "no_punctuation": lambda t: re.sub(r"[^\w\s]", "", t),
    "extra_punctuation": lambda t: t + "!!",
    "question_mark": lambda t: t + "?",
}


def all_cases() -> list[tuple[str, str, str]]:
    """(case id, text, expected route): every MFT message and every perturbation of it."""
    out = []
    for route, texts in MFT.items():
        for t in texts:
            out.append((f"mft:{route}:{t}", t, route))
            for name, fn in PERTURBATIONS.items():
                out.append((f"inv:{name}:{route}:{t}", fn(t), route))
    return out


def passed(predict: Callable[[Iterable[str]], Iterable[str]]) -> set[str]:
    """Ids of the cases a model gets right; predict maps texts to routes."""
    cases = all_cases()
    preds = list(predict([text for _, text, _ in cases]))
    return {cid for (cid, _, route), p in zip(cases, preds, strict=True) if p == route}


def regressions(candidate_predict, production_predict) -> list[str]:
    """Cases production passes and the candidate fails (sorted ids)."""
    return sorted(passed(production_predict) - passed(candidate_predict))


def route_predictor(loaded) -> Callable[[Iterable[str]], list[str]]:
    """Predict function for a model_io.LoadedModel (argmax route, no tau)."""

    def predict(texts):
        proba = loaded.predict_proba(list(texts))
        return [loaded.classes[int(i)] for i in proba.argmax(axis=1)]

    return predict
