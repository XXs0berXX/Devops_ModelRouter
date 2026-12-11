"""Talking to the gateway: one interface, a real HTTP client and a factory.

`HttpGateway` is used everywhere except on a laptop with GATEWAY_MODE=mock, where
`MockGateway` (app/mock_gateway.py) answers instead. An endpoint the gateway doesn't
have yet raises `NotAvailable`, which the pages turn into a "waiting for ..." notice.
"""

from __future__ import annotations

import base64
from typing import Any, Protocol

import httpx

from .config import Settings, get_settings
from .models import (
    CORRECTABLE_ROUTES,
    AuditRow,
    ChatResponse,
    Handoff,
    ModelVersion,
    Policy,
)

MAX_IMAGE_BYTES = 4 * 1024 * 1024  # contract §1: at most 4 MB before encoding


class GatewayError(Exception):
    """The gateway could not answer. The message is safe to show to the user."""


class NotAvailable(GatewayError):
    """The gateway doesn't offer this endpoint yet (HTTP 404 or 405)."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        super().__init__(f"Waiting for the gateway to add {endpoint}.")


class GatewayClient(Protocol):
    def chat(
        self,
        message: str,
        customer_id: str | None,
        session_id: str | None = None,
        image: bytes | None = None,
    ) -> ChatResponse: ...

    def feedback(
        self,
        session_id: str | None,
        message_id: str,
        rating: str | None = None,
        corrected_route: str | None = None,
    ) -> None: ...

    def handoffs(self) -> list[Handoff]: ...

    def audit(
        self,
        route: str | None = None,
        masked: bool | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[AuditRow]: ...

    def policy(self) -> Policy: ...

    def models(self) -> list[ModelVersion]: ...


def check_image(image: bytes | None) -> None:
    if image is not None and len(image) > MAX_IMAGE_BYTES:
        raise GatewayError("The photo is larger than 4 MB. Please send a smaller one.")


def feedback_body(
    session_id: str | None,
    message_id: str,
    rating: str | None,
    corrected_route: str | None,
) -> dict[str, Any]:
    """Validate and build a /v1/feedback body (contract §1 and §7.2)."""
    if rating is None and corrected_route is None:
        raise ValueError("feedback needs a rating, a corrected_route, or both")
    if rating is not None and rating not in ("up", "down"):
        raise ValueError(f"rating must be 'up' or 'down', not {rating!r}")
    if corrected_route is not None and corrected_route not in CORRECTABLE_ROUTES:
        raise ValueError(f"corrected_route must be one of {CORRECTABLE_ROUTES}")
    body: dict[str, Any] = {"session_id": session_id, "message_id": message_id}
    if rating is not None:
        body["rating"] = rating
    if corrected_route is not None:
        body["corrected_route"] = corrected_route
    return body


class HttpGateway:
    def __init__(
        self,
        base_url: str,
        timeout: float = 60,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            r = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as e:
            raise GatewayError("The gateway took too long to answer. Please try again.") from e
        except httpx.HTTPError as e:
            raise GatewayError(f"Could not reach the gateway ({type(e).__name__}).") from e
        if r.status_code in (404, 405):
            raise NotAvailable(f"{method} {path}")
        if r.status_code >= 400:
            raise GatewayError(f"The gateway answered HTTP {r.status_code}.")
        if not r.content:
            return None
        try:
            return r.json()
        except ValueError as e:
            raise GatewayError("The gateway sent a reply that is not JSON.") from e

    def chat(
        self,
        message: str,
        customer_id: str | None,
        session_id: str | None = None,
        image: bytes | None = None,
    ) -> ChatResponse:
        check_image(image)
        body: dict[str, Any] = {
            "message": message,
            "customer_id": customer_id,
            # Today's placeholder only reads has_image, so photos still route to vision.
            "has_image": image is not None,
        }
        if session_id is not None:
            body["session_id"] = session_id
        if image is not None:
            body["image_b64"] = base64.b64encode(image).decode("ascii")
        data = self._request("POST", "/v1/chat", json=body)
        try:
            return ChatResponse.from_json(data)
        except (KeyError, TypeError, ValueError) as e:
            raise GatewayError("The gateway sent a chat reply in an unexpected shape.") from e

    def feedback(
        self,
        session_id: str | None,
        message_id: str,
        rating: str | None = None,
        corrected_route: str | None = None,
    ) -> None:
        body = feedback_body(session_id, message_id, rating, corrected_route)
        self._request("POST", "/v1/feedback", json=body)

    def handoffs(self) -> list[Handoff]:
        data = self._request("GET", "/v1/handoffs", params={"status": "open"})
        return [Handoff.from_json(d) for d in data or []]

    def audit(
        self,
        route: str | None = None,
        masked: bool | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[AuditRow]:
        params: dict[str, Any] = {"limit": limit}
        if route is not None:
            params["route"] = route
        if masked is not None:
            params["masked"] = "true" if masked else "false"
        if since is not None:
            params["since"] = since
        data = self._request("GET", "/v1/audit", params=params)
        return [AuditRow.from_json(d) for d in data or []]

    def policy(self) -> Policy:
        return Policy.from_json(self._request("GET", "/v1/policy") or {})

    def models(self) -> list[ModelVersion]:
        data = self._request("GET", "/v1/models")
        return [ModelVersion.from_json(d) for d in data or []]


def get_gateway(settings: Settings | None = None) -> GatewayClient:
    settings = settings or get_settings()
    if settings.gateway_mode == "mock":
        from .corebank import CorebankClient
        from .mock_gateway import MockGateway

        corebank = CorebankClient(settings.corebank_url, settings.corebank_api_key, timeout=10)
        mock = MockGateway(corebank=corebank)
        mock.seed_demo()
        return mock
    return HttpGateway(settings.gateway_url, timeout=settings.timeout_seconds)
