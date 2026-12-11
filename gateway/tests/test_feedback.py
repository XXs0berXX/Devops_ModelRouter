"""message_id and /v1/feedback (contracts §1 and §7.2).

These run with no database: audit.record is a no-op when DATABASE_URL is unset, so
the endpoint contract is tested here and the storage is tested in test_audit_store.
"""

from app.main import app
from fastapi.testclient import TestClient

c = TestClient(app)


def chat(message="Please block my debit card"):
    return c.post("/v1/chat", json={"message": message, "customer_id": "C0001"}).json()


def test_every_chat_response_carries_a_message_id():
    """Ammara's console and Rejaa's retraining loop are both keyed on this."""
    body = chat()
    assert body["message_id"]
    assert body["message_id"].startswith("m-")


def test_message_ids_are_unique_per_message():
    assert chat()["message_id"] != chat()["message_id"]


def test_a_rating_is_accepted():
    r = c.post("/v1/feedback", json={"message_id": "m-1", "session_id": "s-1", "rating": "up"})
    assert r.status_code == 204


def test_an_agent_correction_is_accepted_without_a_rating():
    r = c.post("/v1/feedback", json={"message_id": "m-1", "corrected_route": "handoff"})
    assert r.status_code == 204


def test_vision_is_not_a_correctable_route():
    """Photos are routed by the hard rule, so the text model cannot learn 'vision'."""
    r = c.post("/v1/feedback", json={"message_id": "m-1", "corrected_route": "vision"})
    assert r.status_code == 422


def test_a_nonsense_rating_is_rejected():
    r = c.post("/v1/feedback", json={"message_id": "m-1", "rating": "excellent"})
    assert r.status_code == 422


def test_at_least_one_of_rating_and_corrected_route_is_required():
    r = c.post("/v1/feedback", json={"message_id": "m-1", "session_id": "s-1"})
    assert r.status_code == 422


def test_message_id_is_required():
    assert c.post("/v1/feedback", json={"rating": "up"}).status_code == 422
