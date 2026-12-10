"""The corebank calls the frontend makes itself (contract §1, "OTP verify").

Customer names for the persona picker, OTP verification, and the demo SMS inbox.
Every call sends X-API-Key, and X-Customer-Id so corebank only shows that customer's data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class CorebankError(Exception):
    """Corebank could not answer. The message is safe to show to the user."""


class OtpRejected(CorebankError):
    """Corebank refused the code: wrong (400), expired (410), locked (423), already used (409)."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


@dataclass(frozen=True)
class CustomerInfo:
    id: str
    full_name: str
    phone: str


class CorebankClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 10,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_key = api_key
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def _headers(self, customer_id: str) -> dict[str, str]:
        headers = {"X-Customer-Id": customer_id}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        return headers

    def _request(self, method: str, path: str, customer_id: str, **kwargs: Any) -> httpx.Response:
        try:
            return self._client.request(method, path, headers=self._headers(customer_id), **kwargs)
        except httpx.HTTPError as e:
            raise CorebankError(f"Could not reach the bank ({type(e).__name__}).") from e

    @staticmethod
    def _detail(r: httpx.Response) -> str:
        try:
            return str(r.json().get("detail", r.text))
        except ValueError:
            return r.text or f"HTTP {r.status_code}"

    def customer(self, customer_id: str) -> CustomerInfo:
        # Short timeout: the persona picker calls this on page load.
        r = self._request("GET", f"/v1/customers/{customer_id}", customer_id, timeout=3)
        if r.status_code != 200:
            raise CorebankError(f"Customer lookup failed: {self._detail(r)}")
        data = r.json()
        return CustomerInfo(id=data["id"], full_name=data["full_name"], phone=data["phone"])

    def verify_otp(self, challenge_id: str, code: str, customer_id: str) -> dict[str, Any]:
        """Confirm a pending action. Returns corebank's ActionResult on success."""
        r = self._request(
            "POST", f"/v1/otp/{challenge_id}/verify", customer_id, json={"code": code.strip()}
        )
        if r.status_code == 200:
            return r.json()
        if r.status_code == 422:
            raise OtpRejected(422, "The code must be 6 digits.")
        if r.status_code in (400, 404, 409, 410, 423):
            raise OtpRejected(r.status_code, self._detail(r))
        raise CorebankError(f"OTP check failed: {self._detail(r)}")

    # The two calls below are what the real gateway does for "block my card". The
    # frontend never calls them on the live site: only MockGateway uses them, so the
    # OTP flow on a laptop is a real corebank OTP, end to end.
    def cards(self, customer_id: str) -> list[dict[str, Any]]:
        r = self._request("GET", f"/v1/customers/{customer_id}/cards", customer_id)
        if r.status_code != 200:
            raise CorebankError(f"Card list failed: {self._detail(r)}")
        return r.json()

    def block_card(
        self, card_id: str, customer_id: str, reason: str = "customer_request"
    ) -> dict[str, Any]:
        """Start a card block. Corebank answers 202 with an OTP challenge."""
        r = self._request(
            "POST", f"/v1/cards/{card_id}/block", customer_id, json={"reason": reason}
        )
        if r.status_code != 202:
            raise CorebankError(f"Card block failed: {self._detail(r)}")
        return r.json()

    def sms_inbox(self, phone: str, customer_id: str, limit: int = 5) -> list[dict[str, Any]]:
        """Demo SMS messages sent to this phone, newest first. Empty when demo mode is off."""
        r = self._request(
            "GET", "/v1/dev/sms", customer_id, params={"phone": phone, "limit": limit}
        )
        if r.status_code == 404:
            return []
        if r.status_code != 200:
            raise CorebankError(f"SMS inbox failed: {self._detail(r)}")
        return r.json()
