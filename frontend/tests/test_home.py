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
    return at


def test_page_loads_in_mock_mode(app):
    assert not app.exception
    assert app.title[0].value == "Rahbar Bank support"
    assert "Mock gateway" in app.sidebar.warning[0].value
    # Corebank is unreachable in tests, so personas fall back to their ids.
    assert app.sidebar.selectbox[0].options == ["C0001", "C0002", "C0003"]


def test_chat_shows_the_route(app):
    app.chat_input[0].set_value("What is my balance?").run()
    assert not app.exception
    messages = app.chat_message
    assert len(messages) == 2
    assert "route: slm" in messages[1].markdown[0].value


def test_each_persona_has_its_own_history(app):
    app.chat_input[0].set_value("hello").run()
    app.sidebar.selectbox[0].set_value("C0002").run()
    assert len(app.chat_message) == 0
    app.sidebar.selectbox[0].set_value("C0001").run()
    assert len(app.chat_message) == 2


def test_gateway_down_shows_a_friendly_error(env, app):
    env.setenv("GATEWAY_MODE", "http")  # GATEWAY_URL points at a closed port
    st.cache_resource.clear()
    app.chat_input[0].set_value("hi").run()
    assert not app.exception
    assert "Could not reach the gateway" in app.chat_message[1].markdown[0].value
