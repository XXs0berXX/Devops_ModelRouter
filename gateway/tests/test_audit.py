"""The audit log, feedback and handoff queue (docs/contracts.md §1 and §7).

Each test gets its own SQLite file. The gateway uses the same SQLAlchemy code on
Postgres in compose.
"""

from datetime import UTC, datetime, timedelta

import pytest
from app import main, store
from app.main import app
from app.masking import MaskingFailed
from app.store import Store, set_store
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy import text

c = TestClient(app)

CARD = "Please block my debit card"
FEE = "What is the annual fee on my debit card?"
PERSON = "Let me talk to a real person"
UNSURE = "hmm"
CNIC = "61750-1810111-2"
PHONE = "0309-6037344"


@pytest.fixture
def db(tmp_path):
    s = Store(f"sqlite:///{(tmp_path / 'audit.db').as_posix()}")
    set_store(s)
    yield s
    set_store(None)


def chat(message: str, **extra) -> dict:
    r = c.post("/v1/chat", json={"message": message, **extra})
    assert r.status_code == 200
    return r.json()


def rows(db: Store, sql: str) -> list[dict]:
    with db.engine.connect() as conn:
        return [dict(r) for r in conn.execute(text(sql)).mappings()]


def metric(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


# ------------------------------------------------------------------ the audit row
def test_every_chat_message_gets_an_id_and_one_audit_row(db):
    body = chat(CARD, customer_id="C0001", session_id="s-1")
    assert body["message_id"].startswith("m-")

    (row,) = rows(db, "SELECT * FROM audit_log")
    assert row["message_id"] == body["message_id"]
    assert row["session_id"] == "s-1"
    assert row["customer_id"] == "C0001"
    assert row["route"] == body["route"] == "slm"
    assert row["confidence"] == pytest.approx(body["confidence"])
    assert row["reason"] == body["decision"]["reason"]
    assert row["router_version"] == body["decision"]["router_version"]
    assert row["policy_version"] == body["decision"]["policy_version"]
    assert row["latency_ms"] == body["decision"]["latency_ms"]
    assert row["backend"] == body["decision"]["backend"]
    assert row["model"] == body["decision"]["model"]


def test_each_message_gets_its_own_id(db):
    ids = {chat(CARD)["message_id"] for _ in range(3)}
    assert len(ids) == 3


def test_the_audit_log_never_holds_raw_customer_data(db):
    chat(f"Please block my card, my CNIC is {CNIC} and phone {PHONE}")
    (row,) = rows(db, "SELECT message_text FROM audit_log")
    assert "<CNIC_1>" in row["message_text"]
    for raw in (CNIC, PHONE, "1810111"):
        assert raw not in row["message_text"]


def test_text_that_cannot_be_masked_is_withheld(db, monkeypatch):
    def fail(_):
        raise MaskingFailed("value still present")

    monkeypatch.setattr(store, "mask", fail)
    chat(f"block my card {CNIC}")
    (row,) = rows(db, "SELECT message_text FROM audit_log")
    assert row["message_text"] == store.WITHHELD


def test_a_database_outage_never_reaches_the_customer(db, monkeypatch):
    def down(_row):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(db, "record", down)
    before = metric("modelroute_audit_write_errors_total")
    body = chat(CARD)
    assert body["reply"] and body["message_id"]
    assert metric("modelroute_audit_write_errors_total") == before + 1


def test_route_explain_is_a_dry_run(db):
    c.post("/v1/route/explain", json={"message": CARD})
    assert db.audit() == []


def test_without_a_database_chat_works_and_the_console_says_so():
    set_store(None)
    assert chat(CARD)["message_id"]
    for method, path, kw in (
        ("GET", "/v1/audit", {}),
        ("GET", "/v1/handoffs", {}),
        ("POST", "/v1/feedback", {"json": {"message_id": "m-1", "rating": "up"}}),
    ):
        assert c.request(method, path, **kw).status_code == 503


# ------------------------------------------------------------------ GET /v1/audit
def test_audit_lists_newest_first_and_filters(db):
    first = chat(CARD)["message_id"]
    second = chat(FEE)["message_id"]
    third = chat(f"My CNIC {CNIC}, block my card")["message_id"]

    listed = c.get("/v1/audit").json()
    assert [r["message_id"] for r in listed] == [third, second, first]
    assert set(listed[0]) == set(store.AUDIT_FIELDS)
    assert listed[0]["created_at"].endswith("Z")

    assert [r["message_id"] for r in c.get("/v1/audit", params={"route": "rag"}).json()] == [second]
    assert len(c.get("/v1/audit", params={"limit": 2}).json()) == 2

    future = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    assert c.get("/v1/audit", params={"since": future}).json() == []
    past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    assert len(c.get("/v1/audit", params={"since": past}).json()) == 3


def test_audit_filters_on_masked(db):
    db.record(
        {
            "message_id": "m-a",
            "message_text": "<PERSON_1> complaint",
            "route": "llm",
            "masked": True,
        }
    )
    db.record({"message_id": "m-b", "message_text": "fee?", "route": "rag", "masked": False})
    got = c.get("/v1/audit", params={"masked": "true"}).json()
    assert [r["message_id"] for r in got] == ["m-a"]
    got = c.get("/v1/audit", params={"masked": "false"}).json()
    assert [r["message_id"] for r in got] == ["m-b"]


def test_audit_limit_is_capped(db):
    assert c.get("/v1/audit", params={"limit": 1000}).status_code == 200
    assert c.get("/v1/audit", params={"limit": 1001}).status_code == 422
    assert c.get("/v1/audit", params={"limit": 0}).status_code == 422


# ------------------------------------------------------------------ POST /v1/feedback
def test_a_customer_rating_is_stored_and_counted(db):
    mid = chat(CARD, session_id="s-1")["message_id"]
    before = metric("modelroute_feedback_total", {"rating": "up"})
    r = c.post("/v1/feedback", json={"session_id": "s-1", "message_id": mid, "rating": "up"})
    assert r.status_code == 200 and r.json() == {"status": "stored"}
    assert metric("modelroute_feedback_total", {"rating": "up"}) == before + 1
    (row,) = rows(db, "SELECT * FROM feedback")
    assert (row["message_id"], row["rating"], row["corrected_route"]) == (mid, "up", None)


def test_feedback_is_append_only(db):
    mid = chat(UNSURE)["message_id"]
    c.post("/v1/feedback", json={"message_id": mid, "rating": "down"})
    c.post("/v1/feedback", json={"message_id": mid, "corrected_route": "rag"})
    got = rows(db, "SELECT rating, corrected_route FROM feedback ORDER BY id")
    assert got == [
        {"rating": "down", "corrected_route": None},
        {"rating": None, "corrected_route": "rag"},
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"rating": "up"},  # no message_id
        {"message_id": "M"},  # neither rating nor correction
        {"message_id": "M", "rating": "meh"},
        {"message_id": "M", "corrected_route": "vision"},  # photos use the hard rule
        {"message_id": "M", "corrected_route": "cloud"},
    ],
)
def test_bad_feedback_is_rejected(db, body):
    mid = chat(CARD)["message_id"]
    if "message_id" in body:
        body = {**body, "message_id": mid}
    assert c.post("/v1/feedback", json=body).status_code == 422
    assert rows(db, "SELECT * FROM feedback") == []


def test_feedback_for_an_unknown_message_is_rejected(db):
    r = c.post("/v1/feedback", json={"message_id": "m-nope", "rating": "up"})
    assert r.status_code == 422


# ------------------------------------------------------------------ GET /v1/handoffs
def test_handoff_queue_is_oldest_first_and_leaves_on_correction(db):
    chat(CARD)  # answered, never queued
    first = chat(UNSURE, customer_id="C0002", session_id="s-2")["message_id"]
    second = chat(PERSON)["message_id"]

    queue = c.get("/v1/handoffs", params={"status": "open"}).json()
    assert [h["message_id"] for h in queue] == [first, second]
    assert set(queue[0]) == set(store.HANDOFF_FIELDS)
    assert queue[0]["customer_id"] == "C0002"
    assert queue[0]["reason"].startswith("low_confidence")

    # A customer's thumbs-down does not resolve it; an agent's correction does.
    c.post("/v1/feedback", json={"message_id": first, "rating": "down"})
    assert len(c.get("/v1/handoffs").json()) == 2
    c.post("/v1/feedback", json={"message_id": first, "corrected_route": "slm"})
    assert [h["message_id"] for h in c.get("/v1/handoffs").json()] == [second]


def test_only_open_handoffs_are_listed(db):
    assert c.get("/v1/handoffs", params={"status": "closed"}).status_code == 422


# ------------------------------------------------------------------ readers outside the gateway
# Copies of the queries other teams run against these tables. If a column they read
# is renamed here, this fails before their nightly job does.
FEEDBACK_SQL = """
SELECT a.message_text AS text, a.route AS predicted_route,
       f.corrected_route, f.rating AS thumbs, f.created_at
FROM audit_log a JOIN feedback f ON f.message_id = a.message_id
WHERE f.created_at > :since
"""  # ml/feedback_io.py
DRIFT_SQL = """
SELECT a.created_at, a.route AS predicted_route, a.confidence,
       LENGTH(a.message_text) AS text_length
FROM audit_log a
WHERE a.created_at > :since AND a.confidence IS NOT NULL
ORDER BY a.created_at DESC
LIMIT :limit
"""  # monitoring/evidently/drift_report.py (ml/feedback_io.py TRAFFIC_SQL is a subset)


def test_retrain_and_drift_queries_run_on_the_gateway_schema(db):
    mid = chat(UNSURE)["message_id"]
    c.post("/v1/feedback", json={"message_id": mid, "corrected_route": "rag"})
    since = datetime.now(UTC) - timedelta(days=1)
    with db.engine.connect() as conn:
        fb = conn.execute(text(FEEDBACK_SQL), {"since": since}).mappings().all()
        drift = conn.execute(text(DRIFT_SQL), {"since": since, "limit": 10}).mappings().all()
    assert [(r["predicted_route"], r["corrected_route"]) for r in fb] == [("handoff", "rag")]
    assert drift[0]["text_length"] == len(UNSURE)


def test_postgres_urls_use_psycopg_3():
    assert store.engine_url("postgresql://u:p@postgres:5432/db").startswith("postgresql+psycopg://")
    assert store.engine_url("sqlite:///x.db") == "sqlite:///x.db"


def test_the_store_comes_from_database_url(monkeypatch, tmp_path):
    set_store(None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert store.get_store() is None
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'env.db').as_posix()}")
    try:
        assert store.get_store() is store.get_store() is not None
    finally:
        set_store(None)


def test_main_uses_the_shared_store(db):
    assert main.get_store() is db
