"""Contract tests the real gateway must keep passing (deploy relies on them)."""

from app.main import app, route
from fastapi.testclient import TestClient


def test_health_contract():
    body = TestClient(app).get("/health").json()
    assert body["status"] == "ok"


def test_metrics_endpoint():
    assert TestClient(app).get("/metrics").status_code == 200


def test_stub_routes():
    assert route("Please block my debit card", False)[0] == "slm"
    assert route("What is the annual fee on my debit card?", False)[0] == "rag"
    assert route("The ATM gave no cash but my account was debited", False)[0] == "llm"
    assert route("Let me talk to a real person", False)[0] == "handoff"
    assert route("anything", True)[0] == "vision"
