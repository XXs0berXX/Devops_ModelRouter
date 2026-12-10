import pytest


@pytest.fixture
def env(monkeypatch):
    """A clean, offline environment. Port 9 (discard) refuses connections at once."""
    monkeypatch.setenv("GATEWAY_MODE", "mock")
    monkeypatch.setenv("GATEWAY_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("COREBANK_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("COREBANK_API_KEY", "test-key")
    return monkeypatch
