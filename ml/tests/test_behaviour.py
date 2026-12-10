"""Behaviour tests (CheckList style) against the trained router in models/router.
The cases are in behaviour.py (retrain.py uses them too).

Minimum functionality: clear, everyday messages must get the right route.
Invariance: casing, a typo, punctuation, a greeting or a polite/urgent suffix must not
change the route of a clear message.

Skipped when no model has been trained, unless REQUIRE_MODEL=1 (CI runs them after the
quality gate has trained one). Written from the route definitions, not from any test set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_io  # noqa: E402
from behaviour import KNOWN_GAPS, MFT, PERTURBATIONS  # noqa: E402
from common import MODELS  # noqa: E402


def _cases():
    for route, texts in MFT.items():
        for t in texts:
            marks = (
                [pytest.mark.xfail(reason=KNOWN_GAPS[t], strict=False)] if t in KNOWN_GAPS else []
            )
            yield pytest.param(route, t, marks=marks, id=f"{route}-{t}")


CASES = list(_cases())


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
