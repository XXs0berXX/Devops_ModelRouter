"""A backend going down must degrade, not 500."""

import asyncio

import app.dispatch as dispatch_mod
from app.dispatch import FALLBACK, dispatch

from backends.base import BackendError, BackendResponse


class Broken:
    """A backend that is down, the way BackendError is meant to be raised."""

    name = "broken"

    async def generate(self, request):
        raise BackendError("model is down")


def test_fallback_table_ends_at_handoff():
    """Following any route's fallbacks must terminate, never loop."""
    for route in ("slm", "rag", "llm", "vision"):
        seen, current = set(), route
        while current and current != "handoff":
            assert current not in seen, f"fallback loop starting at {route}"
            seen.add(current)
            current = FALLBACK.get(current)
        assert current == "handoff"


def test_a_working_backend_answers():
    resp, used = asyncio.run(dispatch("slm", "what is my balance"))
    assert used == "slm"
    assert isinstance(resp, BackendResponse)
    assert resp.text


def test_llm_failure_falls_back_to_the_on_prem_slm(monkeypatch):
    """The cloud being down must not lose the customer: the SLM answers instead."""
    monkeypatch.setitem(dispatch_mod._backends, "llm", Broken())
    resp, used = asyncio.run(dispatch("llm", "the ATM ate my cash"))
    assert used == "slm"
    assert resp is not None


def test_vision_failure_hands_off():
    """Nothing on-prem can read a photo, so a human does."""
    original = dispatch_mod._backends.get("vision")
    dispatch_mod._backends["vision"] = Broken()
    try:
        resp, used = asyncio.run(dispatch("vision", "here is my CNIC", image=b"notanimage"))
    finally:
        if original is None:
            dispatch_mod._backends.pop("vision", None)
        else:
            dispatch_mod._backends["vision"] = original
    assert used == "handoff"
    assert resp is None
