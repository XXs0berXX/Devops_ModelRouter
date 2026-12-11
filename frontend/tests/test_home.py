from pathlib import Path

import pytest
import streamlit as st
from app.corebank import CorebankClient, CustomerInfo, OtpRejected
from app.models import ChatResponse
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


def test_bank_document_reply_shows_its_sources(app):
    app.chat_input[0].set_value("What is my balance?").run()
    assert "Sources" not in html_text(app)
    app.chat_input[0].set_value("Fees for an Islamic account").run()
    assert not app.exception
    text = html_text(app)
    assert '<div class="src">' in text
    assert "Islamic Banking Products" in text
    assert "· Rahbar Islamic Savings Account (Mudarabah)" in text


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


# ---------------------------------------------------------------- M3: feedback, OTP


def inject(app, resp: ChatResponse):
    app.session_state["chats"] = {
        "C0001": {
            "session_id": "s-1",
            "history": [
                {"role": "user", "text": "hi", "image": None},
                {"role": "bot", "text": resp.reply, "resp": resp},
            ],
        }
    }
    app.run()
    assert not app.exception


def test_thumbs_send_feedback_and_lock_the_choice(app):
    app.chat_input[0].set_value("What is my balance?").run()
    app.button(key="fb-up-1").click().run()
    assert not app.exception
    assert history(app)[1]["rating"] == "up"
    assert app.button(key="fb-up-1").disabled
    assert not app.button(key="fb-down-1").disabled  # a customer can change their mind
    assert any("Thanks for the feedback" in c.value for c in app.caption)


def test_thumbs_disabled_without_message_id(app):
    inject(app, ChatResponse(reply="[stub]", route="slm", confidence=0.9))
    assert app.button(key="fb-up-1").disabled
    assert app.button(key="fb-down-1").disabled


def test_feedback_failure_shows_a_toast_and_keeps_no_rating(env, app):
    inject(app, ChatResponse(reply="r", route="slm", confidence=0.9, message_id="m-1"))
    env.setenv("GATEWAY_MODE", "http")  # closed port: the gateway can't be reached
    st.cache_resource.clear()
    app.button(key="fb-down-1").click().run()
    assert not app.exception
    assert "rating" not in history(app)[1]
    assert "Couldn't send your feedback" in app.toast[0].value


@pytest.fixture
def bank(monkeypatch):
    """Fake corebank at the class level, so the page's own client uses it."""
    calls = {"verify": []}
    monkeypatch.setattr(
        CorebankClient,
        "customer",
        lambda self, cid: CustomerInfo(id=cid, full_name="Ayesha Khan", phone="+923001234567"),
    )
    monkeypatch.setattr(
        CorebankClient,
        "cards",
        lambda self, cid: [{"id": "K1", "last4": "4417", "status": "active"}],
    )
    monkeypatch.setattr(
        CorebankClient,
        "block_card",
        lambda self, card, cid: {
            "status": "otp_required",
            "challenge_id": "ch-1",
            "sent_to": "+92******4567",
            "expires_at": "2026-12-10T12:05:00+00:00",
            "demo_code": "123456",
        },
    )
    monkeypatch.setattr(
        CorebankClient,
        "sms_inbox",
        lambda self, phone, cid, limit=5: [
            {"phone": phone, "message": "Your OTP is 123456", "created_at": "12:00"}
        ],
    )

    def verify(self, challenge_id, code, cid):
        calls["verify"].append((challenge_id, code, cid))
        if code == "123456":
            return {"status": "completed", "message": "Card ending 4417 is now blocked."}
        if code == "999999":
            raise OtpRejected(410, "The code has expired.")
        raise OtpRejected(400, "Wrong code. 4 attempts left.")

    monkeypatch.setattr(CorebankClient, "verify_otp", verify)
    return calls


def otp_flow(app):
    app.chat_input[0].set_value("Please block my card").run()
    assert not app.exception
    assert history(app)[1]["resp"].action.challenge_id == "ch-1"
    return app


def test_otp_happy_path(bank, app):
    otp_flow(app)
    assert any("17:05" in c.value for c in app.caption)  # expiry in Pakistan time
    assert "Your OTP is 123456" in html_text(app)  # demo SMS inbox
    app.text_input(key="otp-code-1").input("123456")
    app.button(key="FormSubmitter:otp-form-1-Confirm").click().run()
    assert not app.exception
    assert bank["verify"] == [("ch-1", "123456", "C0001")]
    assert history(app)[1]["otp"]["status"] == "done"
    assert any("Card ending 4417 is now blocked" in m.value for m in app.markdown)


def test_wrong_code_can_retry_but_expired_code_cannot(bank, app):
    otp_flow(app)
    app.text_input(key="otp-code-1").input("000000")
    app.button(key="FormSubmitter:otp-form-1-Confirm").click().run()
    assert history(app)[1]["otp"] == {"error": "Wrong code. 4 attempts left."}
    assert any("Wrong code" in c.value for c in app.caption)
    app.text_input(key="otp-code-1").input("999999")
    app.button(key="FormSubmitter:otp-form-1-Confirm").click().run()
    assert history(app)[1]["otp"]["status"] == "failed"
    assert any("expired" in m.value for m in app.markdown)
