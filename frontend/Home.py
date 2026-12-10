"""Rahbar Bank customer chat (entry page).

Run locally: see frontend/README.md.
Keep for deploy: Streamlit on port 8501, health at /_stcore/health.
"""

import uuid

import streamlit as st
from app import components as c
from app.corebank import CorebankError, OtpRejected
from app.gateway import GatewayError, NotAvailable
from app.theme import inject_css
from app.ui import (
    PERSONAS,
    corebank,
    effective_threshold,
    gateway,
    greeting,
    is_mock,
    persona_label,
    persona_name,
    sms_inbox,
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


def entry_at(i: int) -> dict:
    return chats[state.customer]["history"][i]


def vote(i: int, rating: str) -> None:
    resp = entry_at(i)["resp"]
    try:
        gateway().feedback(chats[state.customer]["session_id"], resp.message_id, rating=rating)
    except NotAvailable as e:
        state.toast = str(e)
        return
    except GatewayError as e:
        state.toast = f"Couldn't send your feedback. {e}"
        return
    entry_at(i)["rating"] = rating


def verify(i: int, code: str) -> None:
    """Check the OTP with corebank directly (the frontend's own corebank call)."""
    entry = entry_at(i)
    action = entry["resp"].action
    try:
        result = corebank().verify_otp(action.challenge_id, code, state.customer)
    except OtpRejected as e:
        final = e.status_code in c.OTP_FINAL
        entry["otp"] = {"status": "failed", "message": str(e)} if final else {"error": str(e)}
        return
    except CorebankError as e:
        entry["otp"] = {"error": str(e)}
        return
    entry["otp"] = {"status": "done", "message": result.get("message")}


customer: str = state.customer
chat = chats.setdefault(customer, new_session())  # one conversation per customer

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    c.brand(mock=is_mock())
    st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)
    c.account_menu(PERSONAS, customer, persona_label, switch_customer)

# ---------------------------------------------------------------- conversation
if "toast" in state:
    st.toast(state.pop("toast"), icon=":material/info:")

raw = st.chat_input(
    "Message Rahbar",
    accept_file=True,
    file_type=["jpg", "jpeg", "png"],
    max_upload_size=4,  # MB, the contract's limit for image_b64
)
prompt = c.split_prompt(raw) or c.split_prompt(state.pop("pending", None))
history: list[dict] = chat["history"]
actions = c.ReplyActions(on_vote=vote, on_verify=verify, sms_inbox=lambda: sms_inbox(customer))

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
        c.user_message(i, entry["text"], entry.get("image"))
    else:
        c.bot_message(i, entry, threshold, i == animate_index, source, actions)

if prompt:
    text, image = prompt
    history.append({"role": "user", "text": text, "image": image})
    c.user_message(len(history) - 1, text, image)
    placeholder = st.empty()
    with placeholder:
        c.thinking()
    try:
        resp = gateway().chat(
            text, customer_id=customer, session_id=chat["session_id"], image=image
        )
        history.append({"role": "bot", "text": resp.reply, "resp": resp})
    except GatewayError as e:
        history.append({"role": "bot", "text": f"Sorry, something went wrong. {e}", "resp": None})
    state.animate = len(history) - 1
    st.rerun()
