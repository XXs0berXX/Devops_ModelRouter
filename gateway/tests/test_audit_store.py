"""The audit store against a real Postgres.

Skipped unless DATABASE_URL points at one, so CI and laptops stay green without a
database. Run it against the compose stack, or any Postgres:

    DATABASE_URL=postgresql://modelroute@127.0.0.1:5432/modelroute pytest tests/test_audit_store.py

The last test is the one that matters most: it runs Rejaa's own queries from
ml/feedback_io.py against the schema this gateway writes. If a column name ever
drifts apart, that test fails here rather than silently returning no training data.
"""

from __future__ import annotations

import os
import uuid

import pytest
from app import audit
from app.main import app
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"), reason="no DATABASE_URL; the audit store is a no-op"
)

c = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def schema():
    audit.init()
    assert audit.store.enabled, "DATABASE_URL is set but the store did not come up"


def test_a_chat_writes_one_masked_audit_row():
    body = c.post(
        "/v1/chat",
        json={
            "message": "I am Imran Qureshi, CNIC 61750-1810111-2, the ATM ate my cash",
            "customer_id": "C0001",
            "session_id": "s-audit",
        },
    ).json()
    rows = c.get("/v1/audit", params={"limit": 50}).json()
    row = next(r for r in rows if r["message_id"] == body["message_id"])

    assert row["route"] == body["route"]
    assert row["session_id"] == "s-audit"
    assert row["created_at"]
    # The whole point: what is written down is masked, for every route.
    assert "Imran Qureshi" not in row["message_text"]
    assert "61750-1810111-2" not in row["message_text"]
    assert "<CNIC_1>" in row["message_text"]


def test_an_on_prem_route_is_also_stored_masked():
    """slm never leaves the bank, but its audit row must still be masked."""
    body = c.post(
        "/v1/chat",
        json={"message": "block the card for CNIC 42101-1234567-2", "customer_id": "C0001"},
    ).json()
    rows = c.get("/v1/audit", params={"limit": 50}).json()
    row = next(r for r in rows if r["message_id"] == body["message_id"])
    assert "42101-1234567-2" not in row["message_text"]


def test_the_audit_filters_work():
    c.post("/v1/chat", json={"message": "what is the annual fee", "customer_id": "C0001"})
    rag_only = c.get("/v1/audit", params={"route": "rag", "limit": 50}).json()
    assert rag_only, "expected at least one rag row"
    assert {r["route"] for r in rag_only} == {"rag"}


def test_a_handoff_appears_in_the_queue_then_leaves_it_once_corrected():
    """The agent's correction is also the resolve action: no second endpoint."""
    body = c.post(
        "/v1/chat",
        json={"message": "let me talk to a real person", "customer_id": "C0001"},
    ).json()
    message_id = body["message_id"]
    assert body["route"] == "handoff"

    queued = [h["message_id"] for h in c.get("/v1/handoffs").json()]
    assert message_id in queued

    assert (
        c.post(
            "/v1/feedback", json={"message_id": message_id, "corrected_route": "llm"}
        ).status_code
        == 204
    )

    still_queued = [h["message_id"] for h in c.get("/v1/handoffs").json()]
    assert message_id not in still_queued


def test_a_rating_alone_does_not_resolve_a_handoff():
    """A thumbs-down with no correction is not a resolution (§7.6's accuracy rule)."""
    body = c.post(
        "/v1/chat", json={"message": "I want a human agent", "customer_id": "C0001"}
    ).json()
    c.post("/v1/feedback", json={"message_id": body["message_id"], "rating": "down"})
    queued = [h["message_id"] for h in c.get("/v1/handoffs").json()]
    assert body["message_id"] in queued


def test_rejaas_training_queries_run_against_this_schema():
    """ml/feedback_io.py's three queries, run on the gateway's own tables."""
    pytest.importorskip("pandas")
    sqlalchemy = pytest.importorskip("sqlalchemy")
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml"))
    from feedback_io import FEEDBACK_SQL, SHADOW_SQL, TRAFFIC_SQL

    # A shadow row, so the shadow query has something to join on.
    message_id = f"m-{uuid.uuid4().hex[:12]}"
    audit.store.write(audit.AuditEntry(message_id=message_id, route="slm", message_text="x"))
    audit.store.write(
        audit.ShadowEntry(
            message_id=message_id, challenger_route="rag", challenger_version="router:v2"
        )
    )
    audit.store.write(audit.FeedbackEntry(message_id=message_id, rating="up"))

    url = os.environ["DATABASE_URL"]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    engine = sqlalchemy.create_engine(url)

    with engine.connect() as conn:
        feedback = (
            conn.execute(sqlalchemy.text(FEEDBACK_SQL), {"since": "1970-01-01"}).mappings().all()
        )
        traffic = (
            conn.execute(sqlalchemy.text(TRAFFIC_SQL), {"since": "1970-01-01", "limit": 10})
            .mappings()
            .all()
        )
        shadow = (
            conn.execute(sqlalchemy.text(SHADOW_SQL), {"version": "router:v2"}).mappings().all()
        )

    assert feedback and set(feedback[0]) == {
        "text",
        "predicted_route",
        "corrected_route",
        "thumbs",
        "created_at",
    }
    assert traffic and set(traffic[0]) == {"created_at", "predicted_route", "confidence"}
    assert shadow and set(shadow[0]) == {
        "text",
        "production_route",
        "challenger_route",
        "label",
    }
    # A thumbs-up means the route the router chose was right: that is the label.
    assert next(r for r in shadow if r["challenger_route"] == "rag")["label"] == "slm"
