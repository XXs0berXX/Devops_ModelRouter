from app.main import app
from fastapi.testclient import TestClient

c = TestClient(app)


def test_chat_returns_decision():
    body = c.post(
        "/v1/chat", json={"message": "Please block my debit card", "customer_id": "C0001"}
    ).json()
    assert body["route"] == "slm"
    assert body["decision"]["reason"]


def test_image_routes_vision():
    assert c.post("/v1/chat", json={"message": "x", "has_image": True}).json()["route"] == "vision"
