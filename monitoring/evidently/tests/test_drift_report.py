"""Tests for drift_report.py. Need its own requirements (evidently, pandas, sqlalchemy):
pip install -r monitoring/evidently/requirements.txt pytest
pytest monitoring/evidently
"""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("evidently")
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import drift_report as dr  # noqa: E402


@pytest.fixture(scope="module")
def reference():
    return dr.load_reference(dr.SNAPSHOT_REFERENCE)


def test_snapshot_reference_has_the_training_columns(reference):
    assert list(reference.columns) == dr.COLUMNS
    assert len(reference) > 500
    assert set(reference["predicted_route"]) <= set(dr.TEXT_ROUTES)


def test_reference_defaults_to_snapshot_without_a_training_run(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "TRAINING_REFERENCE", tmp_path / "missing.csv")
    assert dr.reference_path() == dr.SNAPSHOT_REFERENCE
    real = tmp_path / "reference.csv"
    real.write_text("x")
    monkeypatch.setattr(dr, "TRAINING_REFERENCE", real)
    assert dr.reference_path() == real
    assert dr.reference_path("other.csv") == Path("other.csv")


def test_prepare_accepts_an_audit_export():
    raw = pd.DataFrame(
        {
            "route": ["slm", "vision", "llm", "rag"],
            "confidence": [0.9, 0.99, None, 0.8],
            "message_text": ["What is my balance?", "photo", "x", "Fees for [ACCOUNT]?"],
        }
    )
    out = dr.prepare(raw)
    # vision (hard rule) and rows without a confidence are dropped
    assert out["predicted_route"].tolist() == ["slm", "rag"]
    assert out["text_length"].tolist() == [19, 19]


def test_prepare_rejects_missing_columns():
    with pytest.raises(ValueError, match="confidence"):
        dr.prepare(pd.DataFrame({"route": ["slm"], "text_length": [3]}))


def test_stats(reference):
    s = dr.stats(reference, 0.76)
    assert s["rows"] == len(reference)
    assert 0.8 < s["mean_confidence"] < 1
    assert 0 < s["below_tau_rate"] < 0.3
    assert abs(sum(s["route_share"].values()) - 1) < 1e-6


def test_normal_traffic_does_not_drift(reference):
    snap = dr.run_report(reference, dr.demo_traffic(reference, "normal"), "t")
    assert not any(c["drifted"] for c in dr.drift_by_column(snap).values())


def test_drifted_traffic_is_caught(reference):
    snap = dr.run_report(reference, dr.demo_traffic(reference, "drifted"), "t")
    cols = dr.drift_by_column(snap)
    assert set(cols) == set(dr.COLUMNS)
    assert cols["confidence"]["drifted"] and cols["text_length"]["drifted"]


def test_database_query_matches_the_audit_log(tmp_path, reference):
    """TRAFFIC_SQL against a real (SQLite) audit_log with the §7.1 columns."""
    from sqlalchemy import create_engine, text

    db = tmp_path / "audit.db"
    engine = create_engine(f"sqlite:///{db}")
    rows = [
        {
            "message_id": f"m-{i}",
            "session_id": "s-1",
            "message_text": "x" * int(r.text_length),
            "route": r.predicted_route,
            "confidence": r.confidence,
            "router_version": "v3",
            "created_at": "2999-01-01 00:00:00",
        }
        for i, r in enumerate(reference.head(80).itertuples())
    ]
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE audit_log (message_id TEXT PRIMARY KEY, session_id TEXT, "
                "message_text TEXT, route TEXT, confidence REAL, router_version TEXT, "
                "created_at TIMESTAMP)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO audit_log VALUES (:message_id, :session_id, :message_text, "
                ":route, :confidence, :router_version, :created_at)"
            ),
            rows,
        )
    got = dr.from_database(f"sqlite:///{db}", since_days=7, limit=1000)
    assert len(got) == 80
    assert sorted(got["text_length"]) == sorted(reference.head(80)["text_length"])


def test_cli_writes_html_and_summary(tmp_path):
    assert dr.main(["--demo", "drifted", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "drift_report.html").stat().st_size > 100_000
    summary = json.loads((tmp_path / "drift_summary.json").read_text())
    assert summary["drift_detected"] is True
    assert summary["source"] == "synthetic (drifted)"
    assert summary["current_stats"]["below_tau_rate"] > summary["reference_stats"]["below_tau_rate"]


def test_cli_without_traffic_explains(monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert dr.main([]) == 2
    assert "DATABASE_URL" in capsys.readouterr().err


def test_cli_refuses_too_little_traffic(tmp_path, reference):
    small = tmp_path / "small.csv"
    reference.head(10).to_csv(small, index=False)
    assert dr.main(["--current", str(small), "--out", str(tmp_path)]) == dr.EXIT_NO_DATA


def status(folder: Path) -> dict:
    return json.loads((folder / "drift_status.json").read_text())


def test_status_after_a_report(tmp_path):
    assert dr.main(["--demo", "normal", "--out", str(tmp_path)]) == 0
    s = status(tmp_path)
    assert s["status"] == "ok"
    assert s["message"] == "no drift"
    assert s["source"] == "synthetic (normal)"


def test_missing_audit_log_is_no_data_not_an_error(tmp_path):
    """Today on the VM: Postgres exists, but the gateway hasn't created audit_log."""
    db = tmp_path / "empty.db"
    out = tmp_path / "out"
    code = dr.main(["--database-url", f"sqlite:///{db}", "--out", str(out)])
    assert code == dr.EXIT_NO_DATA
    s = status(out)
    assert s["status"] == "no_data"
    assert "audit_log" in s["message"]
    assert not (out / "drift_summary.json").exists()


def test_too_little_traffic_is_recorded(tmp_path, reference):
    small = tmp_path / "small.csv"
    reference.head(10).to_csv(small, index=False)
    assert dr.main(["--current", str(small), "--out", str(tmp_path)]) == dr.EXIT_NO_DATA
    assert "Only 10 text messages" in status(tmp_path)["message"]


def test_other_failures_are_recorded_and_raised(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("nothing,useful\n1,2\n")
    with pytest.raises(ValueError):
        dr.main(["--current", str(bad), "--out", str(tmp_path)])
    s = status(tmp_path)
    assert s["status"] == "error"
    assert "ValueError" in s["message"]


def test_out_folder_comes_from_the_environment(monkeypatch, tmp_path):
    import importlib

    monkeypatch.setenv("DRIFT_OUT", str(tmp_path / "vol"))
    try:
        reloaded = importlib.reload(dr)
        out = reloaded.OUT
        assert out == tmp_path / "vol"
    finally:
        monkeypatch.delenv("DRIFT_OUT")
        importlib.reload(dr)
