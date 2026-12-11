"""LLM route: complaint triage and credit summaries on Groq or Gemini.

The gateway masks the message before calling this (Presidio, Zarmeen). This adapter
only ever sees masked text and keeps the PII tokens (<CNIC_1>, <PERSON_1>, ...)
exactly as they are, so the gateway can put the real values back on-prem.

One OpenAI-compatible client serves both providers. The base URL comes from
LLM_BASE_URL when set (the red-team capture server relies on it), otherwise from
the provider. HTTPS_PROXY is honoured, so in Compose the call goes through the
allow-listing egress proxy.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from .base import BackendError, BackendRequest, BackendResponse
from .config import PROVIDERS, Settings

log = logging.getLogger(__name__)

TOKEN = re.compile(r"<[A-Z_]+_\d+>")

TASKS = {
    "complaint": """You are a complaints officer at Rahbar Bank, a bank in Pakistan.
The customer message has personal data replaced by tokens like <PERSON_1>, <CNIC_1>,
<ACCOUNT_1>, <CARD_1>, <PHONE_1>. Copy any token you need EXACTLY; never invent,
expand or guess the real values.

Return JSON with:
- "reply": an empathetic reply to the customer, under 90 words, in plain English. Say
  what happens next and a realistic timeline. Do not promise a refund that depends on
  an investigation; say it will be reviewed.
- "category": one of atm_cash_not_dispensed, unauthorized_transaction, card_issue,
  transfer_issue, service, other
- "severity": one of low, medium, high (high = possible fraud or large loss)
- "summary": one sentence for the agent, keeping tokens as they are.""",
    "credit_summary": """You are a credit analyst assistant at Rahbar Bank. You get a
loan applicant's (masked) profile and transactions. Personal data appears as tokens
like <PERSON_1>; keep them exactly.

Return JSON with:
- "reply": a summary for the loan officer, under 150 words: income pattern, regular
  obligations, red flags. State facts from the input only.
- "category": "credit_summary"
- "severity": "low", "medium" or "high" for credit risk
- "summary": one sentence.""",
}


def _provider(s: Settings) -> tuple[str, str, str, str]:
    """(provider, base_url, model, api_key)"""
    provider = s.llm_provider if s.llm_provider in PROVIDERS else "groq"
    if provider == "groq" and not s.groq_api_key and s.gemini_api_key:
        provider = "gemini"
    default_url, default_model = PROVIDERS[provider]
    key = s.groq_api_key if provider == "groq" else s.gemini_api_key
    return provider, s.llm_base_url or default_url, s.llm_model or default_model, key


class LLMBackend:
    name = "llm"

    def __init__(
        self, settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.s = settings or Settings()
        self._transport = transport
        self.provider, self.base_url, self.model, self._key = _provider(self.s)

    async def generate(self, request: BackendRequest) -> BackendResponse:
        task = request.context.get("task", "complaint")
        if task not in TASKS:
            task = "complaint"
        if not self._key:
            raise BackendError("no cloud LLM key (GROQ_API_KEY / GEMINI_API_KEY)")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": TASKS[task]},
                {"role": "user", "content": request.message},
            ],
            "temperature": 0.2,
            "max_tokens": 400,
            "response_format": {"type": "json_object"},
        }
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url.rstrip("/"),
                timeout=self.s.llm_timeout,
                transport=self._transport,
                headers={"Authorization": f"Bearer {self._key}"},
            ) as c:
                r = await c.post("/chat/completions", json=body)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as e:
            raise BackendError(f"cloud LLM ({self.provider}) failed: {e}") from e

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected cloud LLM response: {str(data)[:200]}") from e
        parsed = _parse(content)
        reply = parsed.get("reply") or content
        # Tokens the model made up (not in the masked input) could be unmasked into
        # nothing or into the wrong value: drop them.
        allowed = set(TOKEN.findall(request.message))
        invented = set(TOKEN.findall(reply)) - allowed
        for tok in invented:
            reply = reply.replace(tok, "")
        usage = data.get("usage") or {}
        return BackendResponse(
            text=reply.strip(),
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            model=data.get("model", self.model),
            reason=f"llm: {task}, provider={self.provider}",
            data={
                "provider": self.provider,
                "task": task,
                "category": parsed.get("category"),
                "severity": parsed.get("severity"),
                "summary": parsed.get("summary"),
                "invented_tokens_dropped": sorted(invented),
            },
        )


def _parse(content: str) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            return {}
        try:
            value = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}
