import json
from pathlib import Path

import streamlit as st
from app import drift
from app.config import LOCAL_DRIFT_DIR, get_settings
from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parents[1] / "Home.py")

SUMMARY = {
    "generated_at": "2026-12-11T14:43:42+00:00",
    "source": "audit_log, last 7 days",
    "reference": "monitoring/evidently/reference.csv",
    "tau": 0.76,
    "drift_detected": True,
    "drifted_columns": ["confidence", "text_length"],
    "columns": {
        "text_length": {"p_value": 0.0001, "method": "K-S p_value", "drifted": True},
        "confidence": {"p_value": 0.0, "method": "K-S p_value", "drifted": True},
        "predicted_route": {"p_value": 0.62, "method": "chi-square p_value", "drifted": False},
    },
    "reference_stats": {
        "rows": 766,
        "mean_confidence": 0.9105,
        "below_tau_rate": 0.1371,
        "median_text_length": 47.0,
        "route_share": {"slm": 0.4256, "rag": 0.2898, "llm": 0.1593, "handoff": 0.1253},
    },
    "current_stats": {
        "rows": 300,
        "mean_confidence": 0.7284,
        "below_tau_rate": 0.4733,
        "median_text_length": 75.0,
        "route_share": {"slm": 0.43, "rag": 0.28, "llm": 0.16, "handoff": 0.13},
    },
}
OK = {"ran_at": "2026-12-11T14:43:42+00:00", "status": "ok", "message": "DRIFT", "source": "x"}
NO_DATA = {
    "ran_at": "2026-12-11T14:43:08+00:00",
    "status": "no_data",
    "message": "The gateway has not created the audit_log table yet.",
    "source": "audit_log",
}


def write(folder: Path, status=None, summary=None, html=None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    if status is not None:
        (folder / "drift_status.json").write_text(json.dumps(status))
    if summary is not None:
        (folder / "drift_summary.json").write_text(json.dumps(summary))
    if html is not None:
        (folder / "drift_report.html").write_text(html)
    return folder


# ---------------------------------------------------------------- pure helpers
def test_drift_dir_defaults_to_the_local_report_folder(env):
    env.delenv("DRIFT_DIR", raising=False)
    assert get_settings().drift_dir == str(LOCAL_DRIFT_DIR)
    assert LOCAL_DRIFT_DIR.parts[-3:] == ("monitoring", "evidently", "reports")
    env.setenv("DRIFT_DIR", "/drift")
    assert get_settings().drift_dir == "/drift"


def test_load_an_empty_folder(tmp_path):
    files = drift.load(tmp_path / "missing")
    assert files == drift.DriftFiles(status=None, summary=None, html_path=None)


def test_load_ignores_a_broken_file(tmp_path):
    (tmp_path / "drift_summary.json").write_text("{not json")
    assert drift.load(tmp_path).summary is None


def test_load_everything(tmp_path):
    write(tmp_path, OK, SUMMARY, "<html>report</html>")
    files = drift.load(tmp_path)
    assert files.status["status"] == "ok"
    assert files.summary["drift_detected"] is True
    assert files.html_path == tmp_path / "drift_report.html"


def test_column_rows_put_drifted_first_with_plain_names():
    rows = drift.column_rows(SUMMARY)
    assert [r["What"] for r in rows] == ["Message length", "Router confidence", "Route chosen"]
    assert [r["Drift"] for r in rows] == ["Detected", "Detected", "No"]
    assert rows[2]["p-value"] == 0.62


def test_route_rows_compare_training_and_recent():
    rows = drift.route_rows(SUMMARY)
    assert [r["Route"] for r in rows] == ["SLM", "Bank docs", "Cloud LLM", "Human agent"]
    assert rows[0] == {"Route": "SLM", "Training data": "43%", "Recent traffic": "43%"}


def test_verdict():
    assert drift.verdict(SUMMARY) == "Drift detected in router confidence, message length."
    calm = {**SUMMARY, "drifted_columns": [], "drift_detected": False}
    assert drift.verdict(calm).startswith("No drift")


# ---------------------------------------------------------------- the Admin tab
def admin(env, folder: Path) -> AppTest:
    env.setenv("DRIFT_DIR", str(folder))
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(HOME, default_timeout=30)
    app.session_state["customer"] = "admin"  # only the admin persona has the Admin page
    app.run()
    app.switch_page("views/admin.py").run()
    assert not app.exception
    return app


def html_text(app) -> str:
    return " ".join(h.proto.body for h in app.get("html"))


def test_drift_tab_before_any_report(env, tmp_path):
    app = admin(env, tmp_path / "nothing")
    assert "No drift report yet" in html_text(app)


def test_drift_tab_when_the_gateway_has_no_audit_log(env, tmp_path):
    app = admin(env, write(tmp_path, NO_DATA))
    info = [i.value for i in app.info]
    assert any("Nothing to compare yet" in v and "audit_log" in v for v in info)
    assert not app.warning and not app.success


def test_drift_tab_after_a_failed_run(env, tmp_path):
    failed = {**NO_DATA, "status": "error", "message": "OperationalError: connection refused"}
    app = admin(env, write(tmp_path, failed))
    assert "connection refused" in app.error[0].value


def test_drift_tab_with_a_report(env, tmp_path):
    app = admin(env, write(tmp_path, OK, SUMMARY, "<html><body>full report</body></html>"))
    assert app.warning[0].value == "Drift detected in router confidence, message length."
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Mean confidence"] == "0.73"
    assert metrics["Below threshold (τ 0.76)"] == "47%"
    assert metrics["Median message length"] == "75 chars"
    assert metrics["Messages compared"] == "300"
    tables = [len(d.value) for d in app.dataframe]
    assert 3 in tables and 4 in tables  # per-column and route-mix tables
    assert app.toggle(key="drift-show").value is False
    app.toggle(key="drift-show").set_value(True).run()
    assert not app.exception


def test_synthetic_reports_say_so(env, tmp_path):
    demo = {**SUMMARY, "source": "synthetic (drifted)"}
    app = admin(env, write(tmp_path, OK, demo))
    assert any("laptop demo" in c.value for c in app.caption)


def test_drift_tab_without_drift_is_green(env, tmp_path):
    calm = {**SUMMARY, "drifted_columns": [], "drift_detected": False}
    app = admin(env, write(tmp_path, OK, calm))
    assert app.success[0].value.startswith("No drift")
