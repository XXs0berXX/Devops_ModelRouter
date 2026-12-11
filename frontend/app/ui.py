"""Streamlit glue shared by all pages: cached clients, persona names, the threshold."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import streamlit as st

from .config import get_settings
from .corebank import CorebankClient, CorebankError, CustomerInfo
from .gateway import GatewayClient, GatewayError, get_gateway

# Demo customers seeded by corebank. Corebank has no "list customers" endpoint.
PERSONAS: tuple[str, ...] = ("C0001", "C0002", "C0003")
# The demo staff login: the only persona that sees the Agent console and Admin pages.
# Not a corebank customer, so it never reaches corebank or the chat. This is a demo
# persona switch, not authentication.
ADMIN = "admin"
PKT = timezone(timedelta(hours=5), "PKT")  # Pakistan has no daylight saving


@st.cache_resource
def gateway() -> GatewayClient:
    # One per process, so MockGateway's in-memory data is shared by all pages.
    return get_gateway()


@st.cache_resource
def corebank() -> CorebankClient:
    s = get_settings()
    return CorebankClient(s.corebank_url, s.corebank_api_key, timeout=10)


def is_mock() -> bool:
    return get_settings().gateway_mode == "mock"


@st.cache_data(ttl=600, show_spinner=False)
def _customer(customer_id: str) -> CustomerInfo:
    # Raises on failure; Streamlit doesn't cache exceptions, so the next run retries.
    return corebank().customer(customer_id)


def persona(customer_id: str) -> CustomerInfo | None:
    try:
        return _customer(customer_id)
    except CorebankError:
        return None


def is_admin(user: str) -> bool:
    return user == ADMIN


def persona_name(customer_id: str) -> str | None:
    if is_admin(customer_id):
        return None
    info = persona(customer_id)
    return info.full_name if info else None


def sms_inbox(customer_id: str) -> list[dict]:
    """Demo SMS sent to this customer's phone (empty when corebank's demo mode is off)."""
    info = persona(customer_id)
    if info is None:
        return []
    try:
        return corebank().sms_inbox(info.phone, customer_id)
    except CorebankError:
        return []


def persona_label(customer_id: str) -> str:
    if is_admin(customer_id):
        return "Admin (staff)"
    name = persona_name(customer_id)
    return f"{name} ({customer_id})" if name else customer_id


@st.cache_data(ttl=300, show_spinner=False)
def effective_threshold() -> float | None:
    """The routing threshold (contract §7.5), or None while /v1/policy doesn't exist."""
    try:
        return gateway().policy().effective_threshold
    except GatewayError:
        return None


def greeting(name: str | None, now: datetime | None = None) -> str:
    hour = (now or datetime.now(UTC)).astimezone(PKT).hour
    part = "morning" if 5 <= hour < 12 else "afternoon" if 12 <= hour < 17 else "evening"
    first = name.split()[0] if name else None
    return f"Good {part}, {first}" if first else f"Good {part}"
