"""feedback_io's SQL runs against the tables proposed in docs/contracts.md §7.

The schema below is copied from that section: if one changes, change the other.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feedback_io import FEEDBACK_SQL, SHADOW_SQL, TRAFFIC_SQL, read  # noqa: E402

SCHEMA = [
    """CREATE TABLE audit_log (message_id TEXT PRIMARY KEY, session_id TEXT,
       message_text TEXT, route TEXT, confidence REAL, router_version TEXT,
       created_at TEXT)""",
    """CREATE TABLE feedback (message_id TEXT, session_id TEXT, rating TEXT,
       corrected_route TEXT, created_at TEXT)""",
    """CREATE TABLE shadow_predictions (message_id TEXT, challenger_route TEXT,
       challenger_version TEXT, created_at TEXT)""",
]
ROWS = [
    "INSERT INTO audit_log VALUES ('m1','s1','block my card','slm',0.91,'r:v1','2026-12-01')",
    "INSERT INTO audit_log VALUES ('m2','s1','gave OTP to caller','llm',0.55,'r:v1','2026-12-02')",
    "INSERT INTO audit_log VALUES ('m3','s2','annual fee?','rag',0.88,'r:v1','2026-12-03')",
    "INSERT INTO feedback VALUES ('m1','s1','up',NULL,'2026-12-01')",
    "INSERT INTO feedback VALUES ('m2','s1','down','handoff','2026-12-02')",
    "INSERT INTO shadow_predictions VALUES ('m1','slm','r:v2','2026-12-01')",
    "INSERT INTO shadow_predictions VALUES ('m2','handoff','r:v2','2026-12-02')",
    "INSERT INTO shadow_predictions VALUES ('m3','rag','r:v2','2026-12-03')",
]


@pytest.fixture
def db(tmp_path, monkeypatch):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    url = f"sqlite:///{(tmp_path / 'gw.db').as_posix()}"
    with sqlalchemy.create_engine(url).begin() as conn:
        for stmt in SCHEMA + ROWS:
            conn.execute(sqlalchemy.text(stmt))
    monkeypatch.setenv("DATABASE_URL", url)


def test_feedback_query(db):
    fb = read(FEEDBACK_SQL, {"since": "1970-01-01"}, None).sort_values("text")
    assert list(fb.columns) == [
        "text",
        "predicted_route",
        "corrected_route",
        "thumbs",
        "created_at",
    ]
    assert fb["thumbs"].tolist() == ["up", "down"]
    assert fb["corrected_route"].tolist()[1] == "handoff"


def test_traffic_query(db):
    t = read(TRAFFIC_SQL, {"since": "2026-12-01T12", "limit": 10}, None)
    assert len(t) == 2 and set(t.columns) == {"created_at", "predicted_route", "confidence"}


def test_shadow_query_labels(db):
    s = read(SHADOW_SQL, {"version": "r:v2"}, None).set_index("text")
    # thumbs up -> production's route; correction -> the corrected route; none -> no label
    assert s.loc["block my card", "label"] == "slm"
    assert s.loc["gave OTP to caller", "label"] == "handoff"
    assert s["label"].isna().sum() == 1
