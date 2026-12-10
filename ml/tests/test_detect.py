"""detect.py: online accuracy and drift decisions, from CSV exports (no DB, no MLflow)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detect  # noqa: E402

REF = {"tau": 0.6, "ref_below_tau_rate": 0.15, "ref_mean_confidence": 0.85}


NOW = datetime.now(UTC)


def _ts(i: int) -> str:
    """Recent timestamps; a higher i is newer."""
    return (NOW - timedelta(minutes=1000 - i)).isoformat()


def _feedback(n_right: int, n_wrong: int, n_thumbs_up: int = 0, conf: float = 0.85):
    rows = []
    for i in range(n_right):  # agent confirmed the predicted route
        rows.append(("block my card", "slm", "slm", None, conf, _ts(i)))
    for i in range(n_wrong):  # agent corrected it
        rows.append(("I gave my code to a caller", "slm", "handoff", None, conf, _ts(100 + i)))
    for i in range(n_thumbs_up):
        rows.append(("annual fee?", "rag", None, "up", conf, _ts(200 + i)))
    rows.append(("??", "rag", None, "down", conf, _ts(300)))  # thumbs-down only: skipped
    return pd.DataFrame(
        rows,
        columns=[
            "text",
            "predicted_route",
            "corrected_route",
            "thumbs",
            "confidence",
            "created_at",
        ],
    )


def _run(tmp_path, fb: pd.DataFrame) -> tuple[int, dict]:
    csv, ref, out = tmp_path / "fb.csv", tmp_path / "meta.json", tmp_path / "detection.json"
    fb.to_csv(csv, index=False)
    ref.write_text(json.dumps(REF))
    code = detect.main(["--feedback-csv", str(csv), "--reference", str(ref), "--output", str(out)])
    return code, json.loads(out.read_text())


def test_reviewed_accuracy_counts_corrections_and_thumbs_up():
    acc, n = detect.reviewed_accuracy(_feedback(6, 2, n_thumbs_up=2), window=200)
    assert n == 10  # the thumbs-down row is not reviewed
    assert acc == pytest.approx(0.8)


def test_window_keeps_the_most_recent_reviews():
    fb = _feedback(50, 50)  # the wrong ones are newer (higher created_at)
    acc, n = detect.reviewed_accuracy(fb, window=40)
    assert n == 40 and acc == 0.0


def test_healthy_feedback_exits_0(tmp_path):
    code, out = _run(tmp_path, _feedback(150, 10, n_thumbs_up=20))
    assert code == detect.EXIT_HEALTHY
    assert out["retrain"] is False and out["reasons"] == []


def test_relative_drop_below_production_baseline_exits_10(tmp_path):
    # 0.875 is above the 0.85 floor but 0.075 below a 0.95 baseline (max drop 0.05)
    ref = REF | {"ref_accuracy": 0.95}
    out = detect.decide(_feedback(140, 20), _feedback(140, 20), ref, _cfg())
    assert out["retrain"] and out["accuracy_baseline"] == 0.95
    assert out["accuracy_drop"] == pytest.approx(0.075, abs=1e-3)
    assert len(out["reasons"]) == 1 and "below the production baseline" in out["reasons"][0]


def test_small_drop_or_no_baseline_is_healthy():
    fb = _feedback(140, 20)  # 0.875
    assert not detect.decide(fb, fb, REF | {"ref_accuracy": 0.91}, _cfg())["retrain"]  # -0.035
    assert not detect.decide(fb, fb, REF, _cfg())["retrain"]  # older model: floor only


def test_floor_applies_even_when_baseline_is_low():
    fb = _feedback(80, 20)  # 0.80 < 0.85 floor, but only 0.02 below a 0.82 baseline
    out = detect.decide(fb, fb, REF | {"ref_accuracy": 0.82}, _cfg())
    assert out["retrain"] and len(out["reasons"]) == 1 and "< 0.85" in out["reasons"][0]


def _cfg() -> dict:
    cfg = dict(detect.load_params()["detect"])
    cfg["min_traffic"] = 10**9  # accuracy checks only
    return cfg


def test_low_online_accuracy_exits_10(tmp_path):
    code, out = _run(tmp_path, _feedback(60, 40))
    assert code == detect.EXIT_RETRAIN
    assert any("online accuracy" in r for r in out["reasons"])


def test_confidence_drift_exits_10(tmp_path):
    code, out = _run(tmp_path, _feedback(150, 5, conf=0.55))  # all below tau 0.6
    assert code == detect.EXIT_RETRAIN
    assert any("below-tau rate" in r for r in out["reasons"])
    assert any("mean confidence" in r for r in out["reasons"])


def test_too_few_reviews_does_not_trigger(tmp_path):
    code, out = _run(tmp_path, _feedback(5, 10))  # 33% accuracy, but only 15 reviewed
    assert code == detect.EXIT_HEALTHY
    assert out["n_reviewed"] == 15
