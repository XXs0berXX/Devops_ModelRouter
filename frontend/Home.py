"""Rahbar Bank frontend: the entry point and shared shell for every page.

Sets the theme, the sidebar (brand, links, account menu) and shows queued toasts, then
runs the chosen page from views/. Customers only get the chat; the admin persona only
gets the staff pages. Pages a persona can't see aren't registered, so their URLs fall
back to that persona's default page. Run locally: see frontend/README.md.
Keep for deploy: Streamlit on port 8501, health at /_stcore/health.
"""

import streamlit as st
from app import components as c
from app.theme import inject_css
from app.ui import ADMIN, PERSONAS, is_admin, is_mock, persona_label

st.set_page_config(
    page_title="Rahbar Bank", page_icon=":material/account_balance:", layout="wide"
)  # width capped in styles.css
inject_css()

state = st.session_state
state.setdefault("customer", PERSONAS[0])  # the logged-in persona: a customer or ADMIN
staff = is_admin(state.customer)


def switch_user(user: str) -> None:
    state.customer = user


if staff:
    pages = [
        st.Page(
            "views/agent_console.py",
            title="Agent console",
            icon=":material/support_agent:",
            url_path="agent",
            default=True,
        ),
        st.Page(
            "views/admin.py",
            title="Admin",
            icon=":material/admin_panel_settings:",
            url_path="admin",
        ),
    ]
else:
    pages = [st.Page("views/chat.py", title="Chat", icon=":material/chat:", default=True)]
page = st.navigation(pages, position="hidden")  # our own links below

with st.sidebar:
    c.brand(mock=is_mock())
    with st.container(key="nav"):
        if staff:
            st.caption("Staff")
        for p in pages:
            st.page_link(p)
    c.account_menu(PERSONAS, state.customer, persona_label, switch_user, staff=(ADMIN,))

if "toast" in st.session_state:  # queued by a button callback
    st.toast(st.session_state.pop("toast"), icon=":material/info:")

page.run()
