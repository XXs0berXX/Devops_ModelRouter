from __future__ import annotations

import json

import httpx
import pytest

from backends.base import BackendError, BackendRequest
from backends.config import Settings
from backends.llm import LLMBackend

pytestmark = pytest.mark.anyio  # async tests run on asyncio (anyio comes with httpx)

MASKED = (
    "My name is <PERSON_1>, CNIC <CNIC_1>. The ATM debited 20,000 from account "
    "<ACCOUNT_1> but gave no cash."
)


def _backend(monkeypatch, reply: dict, captured: list, status: int = 200):
    monkeypatch.setenv("LLM_BASE_URL", "http://capture.test/v1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if status != 200:
            return httpx.Response(status, json={"error": "down"})
        return httpx.Response(
            200,
            json={
                "model": "llama-3.3-70b-versatile",
                "choices": [{"message": {"content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            },
        )

    return LLMBackend(Settings(), transport=httpx.MockTransport(handler))


async def test_uses_llm_base_url_and_sends_only_masked_text(monkeypatch):
    captured: list[httpx.Request] = []
    llm = _backend(
        monkeypatch,
        {
            "reply": "Sorry <PERSON_1>, we've logged this. Reversal within 10 working days.",
            "category": "atm_cash_not_dispensed",
            "severity": "medium",
            "summary": "ATM debit without cash for <ACCOUNT_1>.",
        },
        captured,
    )
    resp = await llm.generate(BackendRequest(message=MASKED, customer_id="C0001"))

    [req] = captured
    assert str(req.url) == "http://capture.test/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer test-key"
    body = json.loads(req.content)
    assert body["messages"][-1]["content"] == MASKED
    assert "C0001" not in req.content.decode()  # customer id never leaves
    assert resp.text.startswith("Sorry <PERSON_1>")
    assert resp.tokens_in == 120 and resp.tokens_out == 45
    assert resp.data["category"] == "atm_cash_not_dispensed"
    assert resp.data["provider"] == "groq"


async def test_drops_tokens_the_model_invented(monkeypatch):
    llm = _backend(monkeypatch, {"reply": "We will call <PHONE_1> and <PERSON_1>."}, [])
    resp = await llm.generate(BackendRequest(message=MASKED))
    assert "<PHONE_1>" not in resp.text
    assert "<PERSON_1>" in resp.text
    assert resp.data["invented_tokens_dropped"] == ["<PHONE_1>"]


async def test_cloud_down_raises_backend_error(monkeypatch):
    llm = _backend(monkeypatch, {}, [], status=503)
    with pytest.raises(BackendError):
        await llm.generate(BackendRequest(message=MASKED))


async def test_no_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(BackendError, match="no cloud LLM key"):
        await LLMBackend(Settings()).generate(BackendRequest(message="x"))


def test_gemini_used_when_only_gemini_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    llm = LLMBackend(Settings())
    assert llm.provider == "gemini"
    assert llm.base_url.startswith("https://generativelanguage.googleapis.com")


async def test_non_json_reply_still_answers(monkeypatch):
    def handler(request):
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Plain text reply."}}]}
        )

    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLMBackend(Settings(), transport=httpx.MockTransport(handler))
    resp = await llm.generate(BackendRequest(message="hello"))
    assert resp.text == "Plain text reply."
