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

    def __init__(self, answers: dict[str, tuple[str, float]] | None = None, default="slm", tau=0.7):
        self.answers = answers or {}
        self.default = default
        self.meta = {"tau": str(tau)}  # registry tags are strings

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


def test_screen_threshold_tau_uses_production_tau():
    prod = FakeModel(tau=0.76)
    assert retrain.screen_threshold("tau", prod) == 0.76
    assert retrain.screen_threshold(0.9, prod) == 0.9
    assert retrain.screen_threshold(None, prod) is None
    assert retrain.screen_threshold("tau", None) is None
    new = pd.DataFrame({"text": ["at tau", "below tau"], "route": ["llm", "llm"]})
    prod.answers = {"at tau": ("slm", 0.76), "below tau": ("slm", 0.75)}
    keep, review = retrain.screen_labels(new, prod, retrain.screen_threshold("tau", prod))
    assert list(review["text"]) == ["at tau"]  # production would auto-route it: >= tau
    assert list(keep["text"]) == ["below tau"]  # production would ask to clarify


def test_screen_is_off_without_production_or_threshold():
    new = pd.DataFrame({"text": ["a"], "route": ["llm"]})
    for prod, conf in ((None, 0.9), (FakeModel({"a": ("slm", 0.99)}), None)):
        keep, review = retrain.screen_labels(new, prod, conf)
        assert len(keep) == 1 and review.empty


def _perfect() -> FakeModel:
    return FakeModel({text: (route, 0.9) for _, text, route in behaviour.all_cases()})


def _lost(candidate, production) -> list[str]:
    return gate.behaviour_regressions(candidate, production)["regressions"]


TEXT = "please block my debit card"
SAME_TEXT = [f"inv:lower:slm:{TEXT}", f"inv:no_punctuation:slm:{TEXT}", f"mft:slm:{TEXT}"]


def _with(route: str, conf: float, tau: float = 0.7) -> FakeModel:
    m = _perfect()
    m.meta = {"tau": str(tau)}
    m.answers[TEXT] = (route, conf)
    return m


def test_behaviour_no_production_or_identical_model():
    perfect = _perfect()
    n = len(behaviour.all_cases())
    assert gate.behaviour_regressions(perfect, None)["regressions"] == []
    r = gate.behaviour_regressions(perfect, perfect)
    assert r["regressions"] == [] and r["counted_confident"] == n and r["counted_unclear"] == 0


def test_behaviour_a_counts_cases_production_auto_routes_right():
    # production right at 0.9 >= tau; candidate wrong, confident or not -> (a)
    # (only the MFT case and the perturbations that leave the text unchanged move)
    for conf in (0.9, 0.3):
        r = gate.behaviour_regressions(_with("rag", conf), _perfect())
        assert r["lost_confident"] == SAME_TEXT
        assert r["new_confident_errors"] == []
        assert r["regressions"] == SAME_TEXT


def test_behaviour_b_counts_new_confident_errors_only():
    unsure = _with("slm", 0.42)  # production right but below its tau: would clarify
    # candidate wrong but also below its tau: both clarify -> not counted
    r = gate.behaviour_regressions(_with("rag", 0.3), unsure)
    assert r["regressions"] == [] and r["counted_unclear"] == 3
    # candidate wrong with confidence >= its own tau -> (b)
    r = gate.behaviour_regressions(_with("rag", 0.9), unsure)
    assert r["lost_confident"] == [] and r["new_confident_errors"] == SAME_TEXT
    # production wrong but unsure (clarifies) -> candidate auto-routing wrongly is (b)
    r = gate.behaviour_regressions(_with("rag", 0.9), _with("llm", 0.4))
    assert r["new_confident_errors"] == SAME_TEXT
    # the candidate's OWN tau decides: 0.9 < 0.95 -> it would clarify, not counted
    r = gate.behaviour_regressions(_with("rag", 0.9, tau=0.95), unsure)
    assert r["regressions"] == []


def test_behaviour_known_gaps_do_not_count():
    # production already auto-routes it wrongly: nothing the candidate does counts
    prod_wrong = _with("rag", 0.9)
    for cand in (_with("rag", 0.9), _with("llm", 0.9), _perfect()):
        assert _lost(cand, prod_wrong) == []


def test_all_cases_cover_mft_and_every_perturbation():
    n_mft = sum(len(v) for v in behaviour.MFT.values())
    assert len(behaviour.all_cases()) == n_mft * (1 + len(behaviour.PERTURBATIONS))
    assert set(behaviour.KNOWN_GAPS) <= {t for v in behaviour.MFT.values() for t in v}
