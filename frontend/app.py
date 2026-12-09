"""PLACEHOLDER customer chat (platform stub). Ali Hamza replaces this file.

Keep: Streamlit on port 8501, GATEWAY_URL env var for the gateway address.
"""

import os

import httpx
import streamlit as st

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://gateway:8000")

st.set_page_config(page_title="Rahbar Bank", page_icon="🏦")
st.title("Rahbar Bank support")
st.caption("Demo bank with synthetic customers only.")

customer = st.sidebar.selectbox("Log in as", ["C0001", "C0002", "C0003"])
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if prompt := st.chat_input("How can we help?"):
    st.session_state.history.append(("user", prompt))
    st.chat_message("user").write(prompt)
    try:
        r = httpx.post(
            f"{GATEWAY_URL}/v1/chat", json={"message": prompt, "customer_id": customer}, timeout=60
        )
        data = r.json()
        answer = f"{data['reply']}\n\n_route: {data['route']} ({data['confidence']:.0%})_"
    except (httpx.HTTPError, KeyError, ValueError) as e:
        answer = f"Gateway error: {e}"
    st.session_state.history.append(("assistant", answer))
    st.chat_message("assistant").write(answer)
