"""Rahbar Bank customer chat (entry page; the console pages live in pages/).

Run locally: see frontend/README.md.
Keep for deploy: Streamlit on port 8501, health at /_stcore/health.
"""

import uuid

import streamlit as st
from app.gateway import GatewayError
from app.ui import PERSONAS, gateway, mode_badge, persona_label

st.set_page_config(page_title="Rahbar Bank", page_icon=":material/account_balance:")
st.title("Rahbar Bank support")
st.caption("Demo bank with synthetic customers only.")
mode_badge()

customer = st.sidebar.selectbox("Log in as", PERSONAS, format_func=persona_label)

# One conversation per persona, so switching customers doesn't mix histories.
chats: dict = st.session_state.setdefault("chats", {})
chat = chats.setdefault(customer, {"session_id": str(uuid.uuid4()), "history": []})

for role, text in chat["history"]:
    st.chat_message(role).markdown(text)

if prompt := st.chat_input("How can we help?"):
    chat["history"].append(("user", prompt))
    st.chat_message("user").markdown(prompt)
    try:
        resp = gateway().chat(prompt, customer_id=customer, session_id=chat["session_id"])
        answer = f"{resp.reply}\n\n_route: {resp.route} ({resp.confidence:.0%})_"
    except GatewayError as e:
        answer = f"Sorry, something went wrong: {e}"
    chat["history"].append(("assistant", answer))
    st.chat_message("assistant").markdown(answer)
