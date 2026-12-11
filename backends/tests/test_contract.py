"""docs/contracts.md §3: every backend has .name and async generate(BackendRequest)."""

from __future__ import annotations

import pytest

from backends import Backend, BackendRequest, BackendResponse, FakeBackend, get_backend
from backends.llm import LLMBackend
from backends.rag import RAGBackend
from backends.slm import SLMBackend
from backends.vision import VisionBackend

pytestmark = pytest.mark.anyio  # async tests run on asyncio (anyio comes with httpx)


@pytest.mark.parametrize(
    ("route", "cls"),
    [("slm", SLMBackend), ("rag", RAGBackend), ("vision", VisionBackend), ("llm", LLMBackend)],
)
def test_registry_returns_real_backends(route, cls, monkeypatch):
    monkeypatch.delenv("BACKENDS_FAKE", raising=False)
    b = get_backend(route)
    assert isinstance(b, cls)
    assert isinstance(b, Backend)
    assert b.name == route


def test_fake_all_and_fake_some(monkeypatch):
    monkeypatch.setenv("BACKENDS_FAKE", "1")
    assert isinstance(get_backend("slm"), FakeBackend)
    monkeypatch.setenv("BACKENDS_FAKE", "vision,llm")
    assert isinstance(get_backend("vision"), FakeBackend)
    assert not isinstance(get_backend("rag"), FakeBackend)


def test_handoff_has_no_backend():
    with pytest.raises(ValueError):
        get_backend("handoff")


@pytest.mark.parametrize("route", ["slm", "rag", "vision", "llm"])
async def test_fake_backend_matches_contract(route):
    resp = await FakeBackend(route).generate(BackendRequest(message="hi", customer_id="C0001"))
    assert isinstance(resp, BackendResponse)
    d = resp.model_dump()
    for key in ("text", "citations", "tokens_in", "tokens_out", "model"):
        assert key in d
    if route == "rag":
        assert resp.citations


def test_response_defaults_are_contract_compatible():
    d = BackendResponse(text="x").model_dump()
    assert d["citations"] == [] and d["action"] is None and d["data"] == {}
