"""Unit tests for retrain.py's label screening and the behaviour regression check."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import behaviour  # noqa: E402
import gate  # noqa: E402
import retrain  # noqa: E402

CLASSES = ["handoff", "llm", "rag", "slm"]


class FakeModel:
    """LoadedModel stand-in: route and confidence looked up by text; others -> slm 0.5."""

    classes = CLASSES

    def __init__(self, answers: dict[str, tuple[str, float]] | None = None, default="slm"):
        self.answers = answers or {}
        self.default = default

    def predict_proba(self, texts):
        rows = []
        for t in texts:
            route, conf = self.answers.get(t, (self.default, 0.5))
            p = np.full(len(CLASSES), (1 - conf) / (len(CLASSES) - 1))
            p[CLASSES.index(route)] = conf
            rows.append(p)
        return np.array(rows)


def test_screen_holds_confident_disagreements_only():
    new = pd.DataFrame(
        {
            "text": ["sure and agrees", "sure and disagrees", "unsure and disagrees"],
            "route": ["rag", "llm", "llm"],
        }
    )
    prod = FakeModel(
        {
            "sure and agrees": ("rag", 0.97),
            "sure and disagrees": ("slm", 0.95),
            "unsure and disagrees": ("slm", 0.60),
        }
    )
    keep, review = retrain.screen_labels(new, prod, 0.9)
    assert list(keep["text"]) == ["sure and agrees", "unsure and disagrees"]
    assert list(review["text"]) == ["sure and disagrees"]
    assert review.iloc[0]["production_route"] == "slm"
    assert review.iloc[0]["production_confidence"] == 0.95


def test_screen_is_off_without_production_or_threshold():
    new = pd.DataFrame({"text": ["a"], "route": ["llm"]})
    for prod, conf in ((None, 0.9), (FakeModel({"a": ("slm", 0.99)}), None)):
        keep, review = retrain.screen_labels(new, prod, conf)
        assert len(keep) == 1 and review.empty


def _perfect() -> FakeModel:
    return FakeModel({text: (route, 0.9) for _, text, route in behaviour.all_cases()})


def test_behaviour_regression_only_counts_cases_production_passes():
    perfect = _perfect()
    assert gate.behaviour_regressions(perfect, None) == []
    assert gate.behaviour_regressions(perfect, perfect) == []
    # candidate loses one message -> its MFT case and the perturbations that leave the
    # text unchanged (lower, no_punctuation) regress; the other perturbations still pass
    text = "please block my debit card"
    broken = _perfect()
    broken.answers[text] = ("rag", 0.9)
    assert gate.behaviour_regressions(broken, perfect) == [
        f"inv:lower:slm:{text}",
        f"inv:no_punctuation:slm:{text}",
        f"mft:slm:{text}",
    ]
    # a case production already fails (a known gap) cannot block the candidate
    assert gate.behaviour_regressions(broken, broken) == []
    assert gate.behaviour_regressions(perfect, broken) == []


def test_all_cases_cover_mft_and_every_perturbation():
    n_mft = sum(len(v) for v in behaviour.MFT.values())
    assert len(behaviour.all_cases()) == n_mft * (1 + len(behaviour.PERTURBATIONS))
    assert set(behaviour.KNOWN_GAPS) <= {t for v in behaviour.MFT.values() for t in v}
