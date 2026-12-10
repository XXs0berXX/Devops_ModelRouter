"""Streamlit glue shared by all pages: one cached client per process, persona names."""

from __future__ import annotations

import streamlit as st

from .config import get_settings
from .corebank import CorebankClient, CorebankError
from .gateway import GatewayClient, get_gateway

# Demo customers seeded by corebank. Corebank has no "list customers" endpoint.
PERSONAS: tuple[str, ...] = ("C0001", "C0002", "C0003")


@st.cache_resource
def gateway() -> GatewayClient:
    # One per process, so MockGateway's in-memory data is shared by all pages.
    return get_gateway()


@st.cache_resource
def corebank() -> CorebankClient:
    s = get_settings()
    return CorebankClient(s.corebank_url, s.corebank_api_key, timeout=10)


@st.cache_data(ttl=600, show_spinner=False)
def _customer_name(customer_id: str) -> str:
    # Raises on failure; Streamlit doesn't cache exceptions, so the next run retries.
    return corebank().customer(customer_id).full_name


def persona_label(customer_id: str) -> str:
    try:
        return f"{_customer_name(customer_id)} ({customer_id})"
    except CorebankError:
        return customer_id


def mode_badge() -> None:
    """Make it obvious in the sidebar when the data is fake."""
    if get_settings().gateway_mode == "mock":
        st.sidebar.warning("Mock gateway: laptop demo data only.", icon=":material/science:")
