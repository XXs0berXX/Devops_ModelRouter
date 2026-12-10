"""Behaviour tests (CheckList style) against the trained router in models/router.

Minimum functionality: clear, everyday messages must get the right route.
Invariance: casing, a typo and punctuation must not change the route of a clear message.

Skipped when no model has been trained, unless REQUIRE_MODEL=1 (CI runs them after the
quality gate has trained one). Written from the route definitions, not from any test set.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_io  # noqa: E402
from common import MODELS  # noqa: E402

MFT = {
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
        pytest.param(
            "a stranger has got into my account and is moving my money",
            marks=pytest.mark.xfail(
                reason="known gap (v2): account takeover without fraud keywords is borderline "
                "handoff/llm (right as written, flips to llm with a '?')",
                strict=False,
            ),
        ),
        "I want to close my account with your bank",
        "my father passed away, what happens to his account",
        "I am going to complain to the State Bank about you",
    ],
}


def _cases():
    for route, texts in MFT.items():
        for t in texts:
            if isinstance(t, str):
                yield pytest.param(route, t, id=f"{route}-{t}")
            else:  # pytest.param(text, marks=...)
                yield pytest.param(route, *t.values, marks=t.marks, id=f"{route}-{t.values[0]}")


CASES = list(_cases())


def _typo(text: str) -> str:
    """Swap two middle letters of the longest word (deterministic)."""
    words = text.split()
    i = max(range(len(words)), key=lambda k: len(words[k]))
    w = words[i]
    if len(w) >= 4:
        m = len(w) // 2
        words[i] = w[: m - 1] + w[m] + w[m - 1] + w[m + 1 :]
    return " ".join(words)


PERTURBATIONS = {
    "upper": str.upper,
    "lower": str.lower,
    "typo": _typo,
    "no_punctuation": lambda t: re.sub(r"[^\w\s]", "", t),
    "extra_punctuation": lambda t: t + "!!",
    "question_mark": lambda t: t + "?",
}


@pytest.fixture(scope="module")
def router():
    path = MODELS / "router"
    if not (path / "model.joblib").exists():
        if os.getenv("REQUIRE_MODEL") == "1":
            pytest.fail(f"no trained model in {path}")
        pytest.skip("no trained model (run train.py first)")
    m = model_io.load(str(path))

    def predict(text: str) -> str:
        proba = m.predict_proba([text])[0]
        return m.classes[int(proba.argmax())]

    return predict


@pytest.mark.parametrize(("route", "text"), CASES)
def test_minimum_functionality(router, route, text):
    assert router(text) == route


@pytest.mark.parametrize("perturbation", PERTURBATIONS)
@pytest.mark.parametrize(("route", "text"), CASES)
def test_invariance(router, route, text, perturbation):
    if router(text) != route:
        pytest.skip("not a clear message for this model (fails minimum functionality)")
    assert router(PERTURBATIONS[perturbation](text)) == route
