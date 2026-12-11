"""Agent console: messages handed off to a person, and the route correction."""

import streamlit as st
from app import console
from app.gateway import GatewayError, NotAvailable
from app.models import Handoff
from app.ui import gateway, persona_label

console.page_header("Agent console", "Customers waiting for a person. Text is masked.")


def resolve(h: Handoff) -> None:
    """Record the agent's route correction (contract §7.2). The item then leaves the queue."""
    route = st.session_state.get(f"route-{h.message_id}")
    try:
        gateway().feedback(h.session_id, h.message_id, corrected_route=route)
    except NotAvailable as e:
        st.session_state.toast = str(e)
        return
    except GatewayError as e:
        st.session_state.toast = f"Couldn't save the correction. {e}"
        return
    st.session_state.toast = f"Resolved: the right route was {route}."


try:
    queue = gateway().handoffs()
except NotAvailable as e:
    console.waiting(e)
    st.stop()
except GatewayError as e:
    st.error(str(e), icon=":material/error:")
    st.stop()

if not queue:
    st.html('<div class="empty-note">No one is waiting. Handoffs appear here.</div>')
    st.stop()

# The audit log gives the earlier messages of each chat; optional until the gateway has it.
try:
    audit = gateway().audit(limit=1000)
except GatewayError:
    audit = None

st.caption(f"{len(queue)} waiting · oldest first")
for h in queue:
    customer = persona_label(h.customer_id) if h.customer_id else "Guest"
    history = console.conversation(audit, h.session_id) if audit is not None else None
    console.handoff_card(h, customer, history, resolve)
