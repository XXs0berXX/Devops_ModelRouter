"""The console read endpoints (contracts §1, "Console (admin)").

Ammara's pages parse these. The two that need no database answer immediately; the
two that read audit_log return [] until Postgres is there, which is what her lenient
parsing expects.
"""

import os

import pytest
from app.main import app
from fastapi.testclient import TestClient

c = TestClient(app)


def test_policy_reports_the_threshold_actually_in_force():
    body = c.get("/v1/policy").json()
    assert body["confidence_threshold"] == 0.70
    # effective_threshold = max(policy, model tau). With the stub there is no tau,
    # so the policy's own number stands.
    assert body["effective_threshold"] >= body["confidence_threshold"]
    assert body["version"] >= 1
    assert "routes" in body


def test_policy_exposes_the_hard_rules_for_an_auditor():
    rules = c.get("/v1/policy").json()["hard_rules"]
    assert {r["then"] for r in rules} == {"vision", "handoff"}


def test_models_is_empty_on_the_stub_rather_than_invented():
    assert c.get("/v1/models").json() == []


def test_handoffs_only_supports_the_open_queue():
    assert c.get("/v1/handoffs", params={"status": "open"}).status_code == 200
    assert c.get("/v1/handoffs", params={"status": "closed"}).status_code == 400


def test_audit_limit_is_bounded():
    assert c.get("/v1/audit", params={"limit": 1001}).status_code == 422
    assert c.get("/v1/audit", params={"limit": 0}).status_code == 422
    assert c.get("/v1/audit", params={"limit": 100}).status_code == 200


@pytest.mark.skipif(
    bool(os.getenv("DATABASE_URL")), reason="a database is configured, so rows exist"
)
def test_the_console_endpoints_work_without_a_database():
    """A missing Postgres must not 500 the console; it shows an empty list."""
    assert c.get("/v1/audit").json() == []
    assert c.get("/v1/handoffs").json() == []


def test_metrics_lists_every_name_the_dashboards_read():
    text = c.get("/metrics").text
    for name in (
        "modelroute_requests_total",
        "modelroute_latency_seconds",
        "modelroute_pii_entities_masked_total",
        "modelroute_cloud_calls_total",
        "modelroute_leak_blocked_total",
        "modelroute_handoffs_total",
        "modelroute_feedback_total",
        "modelroute_llm_tokens_total",
        "modelroute_router_confidence",
        "modelroute_router_below_threshold_total",
    ):
        assert name in text, f"{name} is missing from /metrics"


def test_a_designed_handoff_is_not_counted_as_an_error():
    """Ammara's error-spike alert fires on outcome="error". A low-confidence or
    router-chosen handoff is the system working, so it must count as ok."""
    before = c.get("/metrics").text
    c.post("/v1/chat", json={"message": "let me talk to a real person"})
    after = c.get("/metrics").text

    def value(line_start: str, text: str) -> float:
        for line in text.splitlines():
            if line.startswith(line_start):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    ok = 'modelroute_requests_total{outcome="ok",route="handoff"}'
    err = 'modelroute_requests_total{outcome="error",route="handoff"}'
    assert value(ok, after) == value(ok, before) + 1
    assert value(err, after) == value(err, before)


def test_a_backend_failure_with_no_fallback_left_is_an_error(monkeypatch):
    import app.dispatch as dispatch_mod

    from backends.base import BackendError

    class Broken:
        name = "broken"

        async def generate(self, request):
            raise BackendError("down")

    monkeypatch.setitem(dispatch_mod._backends, "vision", Broken())
    body = c.post("/v1/chat", json={"message": "here is my cnic", "has_image": True}).json()
    assert body["route"] == "handoff"
    assert 'modelroute_requests_total{outcome="error",route="handoff"}' in c.get("/metrics").text
