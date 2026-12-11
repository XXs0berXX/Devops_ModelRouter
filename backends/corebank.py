"""Async client for the mock core-banking API (corebank/README.md)."""

from __future__ import annotations

from typing import Any

import httpx

from .base import BackendError


class CorebankError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


class CorebankClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        customer_id: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"X-API-Key": api_key, "X-Customer-Id": customer_id},
            timeout=5.0,
            transport=transport,
            trust_env=False,  # internal network only
        )
        self.customer_id = customer_id

    async def __aenter__(self) -> CorebankClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._client.aclose()

    async def _call(self, method: str, path: str, **kw: Any) -> tuple[int, Any]:
        try:
            r = await self._client.request(method, path, **kw)
        except httpx.HTTPError as e:
            raise BackendError(f"corebank unreachable: {e}") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise CorebankError(r.status_code, str(detail))
        return r.status_code, r.json()

    async def get(self, path: str, **params: Any) -> Any:
        return (await self._call("GET", path, params=params or None))[1]

    async def post(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        return await self._call("POST", path, json=body)

    # convenience
    async def accounts(self) -> list[dict]:
        return await self.get(f"/v1/customers/{self.customer_id}/accounts")

    async def cards(self) -> list[dict]:
        return await self.get(f"/v1/customers/{self.customer_id}/cards")

    async def transfers(self, limit: int = 5) -> list[dict]:
        return await self.get(f"/v1/customers/{self.customer_id}/transfers", limit=limit)
