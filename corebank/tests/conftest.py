import pytest
from fastapi.testclient import TestClient

API_KEY = "test-key"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("COREBANK_DB_PATH", str(tmp_path / "corebank.db"))
    monkeypatch.setenv("COREBANK_API_KEY", API_KEY)
    monkeypatch.setenv("COREBANK_DEMO_MODE", "true")
    monkeypatch.setenv("COREBANK_SEED_CUSTOMERS", "20")
    from app.main import app

    with TestClient(app, headers={"X-API-Key": API_KEY}) as c:
        yield c


@pytest.fixture
def ayesha(client):
    """Client acting for demo customer C0001 (as the gateway would)."""
    client.headers["X-Customer-Id"] = "C0001"
    return client
