"""Minimal async client for the on-prem Ollama server (/api/chat, /api/embed)."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

import httpx

from .base import BackendError


@dataclass
class ChatResult:
    content: str
    tokens_in: int
    tokens_out: int
    model: str

    def json(self) -> dict[str, Any]:
        try:
            value = json.loads(self.content)
        except json.JSONDecodeError as e:
            raise BackendError(f"model returned invalid JSON: {self.content[:200]!r}") from e
        if not isinstance(value, dict):
            raise BackendError("model returned JSON that is not an object")
        return value


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        # trust_env=False: Ollama is on the internal network, never via the egress proxy.
        return httpx.AsyncClient(
            base_url=self._base,
            timeout=self._timeout,
            transport=self._transport,
            trust_env=False,
        )

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        schema: dict[str, Any] | None = None,
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        num_predict: int | None = None,
    ) -> ChatResult:
        msgs = [dict(m) for m in messages]
        if images:
            msgs[-1]["images"] = [base64.b64encode(b).decode() for b in images]
        body: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if num_predict:
            body["options"]["num_predict"] = num_predict
        if schema is not None:
            body["format"] = schema  # structured output: Ollama constrains to this schema
        try:
            async with self._client() as c:
                r = await c.post("/api/chat", json=body)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPError as e:
            raise BackendError(f"ollama chat failed ({model}): {e}") from e
        return ChatResult(
            content=data.get("message", {}).get("content", ""),
            tokens_in=int(data.get("prompt_eval_count") or 0),
            tokens_out=int(data.get("eval_count") or 0),
            model=data.get("model", model),
        )

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        try:
            async with self._client() as c:
                r = await c.post("/api/embed", json={"model": model, "input": texts})
                r.raise_for_status()
                vectors = r.json()["embeddings"]
        except (httpx.HTTPError, KeyError) as e:
            raise BackendError(f"ollama embed failed ({model}): {e}") from e
        if len(vectors) != len(texts):
            raise BackendError("ollama returned a different number of embeddings")
        return vectors
