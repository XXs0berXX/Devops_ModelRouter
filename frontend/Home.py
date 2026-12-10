"""Rahbar Bank frontend: the entry point and shared shell for every page.

Sets the theme, the sidebar (brand + links) and shows queued toasts, then runs the
chosen page from views/. Run locally: see frontend/README.md.
Keep for deploy: Streamlit on port 8501, health at /_stcore/health.
"""

import streamlit as st
from app import components as c
from app.theme import inject_css
from app.ui import is_mock

st.set_page_config(
    page_title="Rahbar Bank", page_icon=":material/account_balance:", layout="wide"
)  # width capped in styles.css
inject_css()

chat = st.Page("views/chat.py", title="Chat", icon=":material/chat:", default=True)
console = st.Page(
    "views/agent_console.py",
    title="Agent console",
    icon=":material/support_agent:",
    url_path="agent",
)
admin = st.Page(
    "views/admin.py", title="Admin", icon=":material/admin_panel_settings:", url_path="admin"
)
page = st.navigation([chat, console, admin], position="hidden")  # our own links below

with st.sidebar:
    c.brand(mock=is_mock())
    with st.container(key="nav"):
        st.page_link(chat)
        st.caption("Staff")
        st.page_link(console)
        st.page_link(admin)

if "toast" in st.session_state:  # queued by a button callback
    st.toast(st.session_state.pop("toast"), icon=":material/info:")

page.run()
