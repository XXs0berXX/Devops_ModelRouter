"""Rahbar Bank customer chat (entry page).

Run locally: see frontend/README.md.
Keep for deploy: Streamlit on port 8501, health at /_stcore/health.
"""

import uuid

import streamlit as st
from app import components as c
from app.gateway import GatewayError
from app.theme import inject_css
from app.ui import (
    PERSONAS,
    effective_threshold,
    gateway,
    greeting,
    is_mock,
    persona_label,
    persona_name,
)

st.set_page_config(page_title="Rahbar Bank", page_icon=":material/account_balance:")
inject_css()

state = st.session_state
state.setdefault("customer", PERSONAS[0])
chats: dict = state.setdefault("chats", {})


def new_session() -> dict:
    return {"session_id": str(uuid.uuid4()), "history": []}


def switch_customer(customer_id: str) -> None:
    state.customer = customer_id


def new_chat() -> None:
    chats[state.customer] = new_session()


def send(text: str) -> None:
    state.pending = text


customer: str = state.customer
chat = chats.setdefault(customer, new_session())  # one conversation per customer

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    c.brand(mock=is_mock())
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)
    c.account_menu(PERSONAS, customer, persona_label, switch_customer)

# ---------------------------------------------------------------- conversation
prompt = st.chat_input("Message Rahbar")
prompt = prompt or state.pop("pending", None)
history: list[dict] = chat["history"]

if not history and not prompt:
    c.empty_state(greeting(persona_name(customer)), send)

threshold = effective_threshold()
source = (
    "From the mock gateway (laptop only): keyword routing, not the real router."
    if is_mock()
    else "Reported by the gateway for this message."
)
animate_index = state.pop("animate", None)  # only the newest reply animates
for i, entry in enumerate(history):
    if entry["role"] == "user":
        c.user_message(i, entry["text"])
    else:
        c.bot_message(i, entry, threshold, animate=i == animate_index, source=source)

if prompt:
    history.append({"role": "user", "text": prompt})
    c.user_message(len(history) - 1, prompt)
    placeholder = st.empty()
    with placeholder:
        c.thinking()
    try:
        resp = gateway().chat(prompt, customer_id=customer, session_id=chat["session_id"])
        history.append({"role": "bot", "text": resp.reply, "resp": resp})
    except GatewayError as e:
        history.append({"role": "bot", "text": f"Sorry, something went wrong. {e}", "resp": None})
    state.animate = len(history) - 1
    st.rerun()
