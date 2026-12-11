from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backends.config import Settings  # noqa: E402
from backends.ollama import OllamaClient  # noqa: E402

API_KEY = "test-key"


def fake_ollama(
    chat: Callable[[dict[str, Any]], Any] | None = None,
    embed: Callable[[list[str]], list[list[float]]] | None = None,
    fail: bool = False,
) -> OllamaClient:
    """OllamaClient backed by an in-memory transport.

    chat(body) returns the assistant content: a dict (sent as JSON) or a string.
    fail=True makes every call a 500, like Ollama being down.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if fail:
            return httpx.Response(500, json={"error": "model not loaded"})
        body = json.loads(request.content)
        if request.url.path == "/api/chat":
            content = chat(body) if chat else "{}"
            if not isinstance(content, str):
                content = json.dumps(content)
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": content},
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                },
            )
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": embed(body["input"])})
        return httpx.Response(404)

    return OllamaClient("http://ollama", transport=httpx.MockTransport(handler))


@pytest.fixture
def settings(monkeypatch) -> Settings:
    monkeypatch.setenv("COREBANK_URL", "http://corebank")
    monkeypatch.setenv("COREBANK_API_KEY", API_KEY)
    return Settings()


@pytest.fixture
def corebank_transport(tmp_path, monkeypatch):
    """The real mock core-banking app, in-process (skipped if fastapi is missing)."""
    pytest.importorskip("fastapi")
    monkeypatch.setenv("COREBANK_DB_PATH", str(tmp_path / "corebank.db"))
    monkeypatch.setenv("COREBANK_API_KEY", API_KEY)
    monkeypatch.setenv("COREBANK_DEMO_MODE", "true")
    monkeypatch.setenv("COREBANK_SEED_CUSTOMERS", "10")
    sys.path.insert(0, str(ROOT / "corebank"))
    try:
        from app.config import get_settings
        from app.db import connect
        from app.main import app
        from app.seed import ensure_seeded
    finally:
        sys.path.remove(str(ROOT / "corebank"))
    s = get_settings()
    conn = connect(s.db_path)
    ensure_seeded(conn, s.seed_customers, s.seed)
    conn.close()
    return httpx.ASGITransport(app=app)


@pytest.fixture
def anyio_backend():
    return "asyncio"
