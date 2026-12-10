from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parents[1] / "Home.py")


@pytest.fixture
def app(env):
    st.cache_resource.clear()  # a fresh MockGateway per test
    st.cache_data.clear()
    at = AppTest.from_file(HOME, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def html_blocks(at: AppTest) -> list[str]:
    """The st.html elements, without the page stylesheet."""
    return [h.value for h in at.html if not h.value.startswith("<style>")]


def html_text(at: AppTest) -> str:
    return " ".join(html_blocks(at))


def history(at: AppTest) -> list[dict]:
    return at.session_state["chats"][at.session_state["customer"]]["history"]


def test_page_loads_with_brand_greeting_and_suggestions(app):
    text = html_text(app)
    assert "Rahbar Chatbot" in text
    assert "Mock gateway" in text
    # Corebank is unreachable in tests, so there is no first name.
    assert "Good morning" in text or "Good afternoon" in text or "Good evening" in text
    assert app.button(key="suggest-0").label == "Check my balance"
    assert app.session_state["customer"] == "C0001"


def test_sending_a_message_shows_bubble_reply_and_trail(app):
    app.chat_input[0].set_value("What is my balance?").run()
    assert not app.exception
    msgs = history(app)
    assert [m["role"] for m in msgs] == ["user", "bot"]
    assert msgs[1]["resp"].route == "slm"
    assert app.get_by_key("msg-user-0") is not None
    assert app.get_by_key("msg-bot-1") is not None
    text = html_text(app)
    assert '<div class="bubble-user">What is my balance?</div>' in text
    assert "From the mock gateway" in text  # the details say where the data came from
    assert "SLM" in text
    assert "rt-anim" in text  # the newest reply animates
    assert "τ 0.76" in text  # threshold from MockGateway's policy
    assert "How can Rahbar help" not in text  # the empty state is gone


def test_only_the_newest_reply_animates(app):
    app.chat_input[0].set_value("What is my balance?").run()
    app.chat_input[0].set_value("fees please").run()
    trails = [h for h in html_blocks(app) if "rt-steps" in h]
    assert len(trails) == 2
    assert "rt-anim" not in trails[0]
    assert "rt-anim" in trails[1]


def test_suggestion_sends_its_text(app):
    app.button(key="suggest-3").click().run()
    assert not app.exception
    msgs = history(app)
    assert msgs[0]["text"] == "I want to talk to a person"
    assert msgs[1]["resp"].route == "handoff"


def test_account_menu_switches_customer_and_keeps_histories_apart(app):
    app.chat_input[0].set_value("hello").run()
    app.button(key="persona-C0002").click().run()
    assert app.session_state["customer"] == "C0002"
    assert history(app) == []
    app.button(key="persona-C0001").click().run()
    assert len(history(app)) == 2
    assert app.button(key="persona-C0001").disabled  # the current customer


def test_new_chat_clears_history_and_session(app):
    app.chat_input[0].set_value("hello").run()
    old_session = app.session_state["chats"]["C0001"]["session_id"]
    new_chat = next(b for b in app.sidebar.button if b.label == "New chat")
    new_chat.click().run()
    assert history(app) == []
    assert app.session_state["chats"]["C0001"]["session_id"] != old_session


def test_gateway_down_shows_a_friendly_error(env, app):
    env.setenv("GATEWAY_MODE", "http")  # GATEWAY_URL points at a closed port
    st.cache_resource.clear()
    st.cache_data.clear()
    app.chat_input[0].set_value("hi").run()
    assert not app.exception
    msgs = history(app)
    assert msgs[1]["resp"] is None
    assert "Could not reach the gateway" in msgs[1]["text"]
    assert app.get_by_key("msg-error-1") is not None
