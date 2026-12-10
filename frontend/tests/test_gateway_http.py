import base64

import httpx
import pytest
from app.config import get_settings
from app.gateway import (
    MAX_IMAGE_BYTES,
    GatewayError,
    HttpGateway,
    NotAvailable,
    get_gateway,
)
from app.mock_gateway import MockGateway

from .fakes import Recorder
from .test_config_models import CONTRACT_REPLY, PLACEHOLDER_REPLY


def make(routes) -> tuple[HttpGateway, Recorder]:
    rec = Recorder(routes)
    return HttpGateway("http://gw", transport=rec.transport), rec


def test_chat_against_todays_placeholder():
    gw, rec = make({("POST", "/v1/chat"): httpx.Response(200, json=PLACEHOLDER_REPLY)})
    r = gw.chat("what is my balance", customer_id="C0001", session_id="s-1")
    assert r.route == "slm"
    assert r.message_id is None  # feedback buttons stay disabled on today's live site
    assert rec.last_json() == {
        "message": "what is my balance",
        "customer_id": "C0001",
        "has_image": False,
        "session_id": "s-1",
    }


def test_chat_with_full_contract_reply():
    gw, _ = make({("POST", "/v1/chat"): httpx.Response(200, json=CONTRACT_REPLY)})
    r = gw.chat("block my card", customer_id="C0001")
    assert r.action is not None
    assert r.action.challenge_id == "ch-789"


def test_chat_sends_photo_as_base64_and_keeps_has_image():
    gw, rec = make({("POST", "/v1/chat"): httpx.Response(200, json=PLACEHOLDER_REPLY)})
    gw.chat("here is my CNIC", customer_id="C0002", image=b"\x89PNG fake")
    body = rec.last_json()
    assert body["has_image"] is True
    assert base64.b64decode(body["image_b64"]) == b"\x89PNG fake"
    assert "session_id" not in body


def test_chat_refuses_oversized_photo_without_calling_the_gateway():
    gw, rec = make({})
    with pytest.raises(GatewayError, match="4 MB"):
        gw.chat("photo", customer_id=None, image=b"x" * (MAX_IMAGE_BYTES + 1))
    assert rec.requests == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx.Response(500, json={"detail": "boom"}), "HTTP 500"),
        (httpx.Response(200, text="<html>"), "not JSON"),
        (httpx.Response(200, json={"reply": "no route"}), "unexpected shape"),
        (httpx.ConnectError("refused"), "Could not reach"),
        (httpx.ReadTimeout("slow"), "too long"),
    ],
)
def test_chat_failures_become_gateway_errors(answer, message):
    gw, _ = make({("POST", "/v1/chat"): answer})
    with pytest.raises(GatewayError, match=message):
        gw.chat("hi", customer_id=None)


@pytest.mark.parametrize("status", [404, 405])
def test_missing_endpoint_is_not_available(status):
    gw, _ = make({("GET", "/v1/handoffs"): httpx.Response(status)})
    with pytest.raises(NotAvailable) as exc:
        gw.handoffs()
    assert exc.value.endpoint == "GET /v1/handoffs"
    assert "Waiting for the gateway" in str(exc.value)


def test_every_console_endpoint_is_not_available_on_the_placeholder():
    gw, _ = make({})  # the placeholder has none of these: all 404
    for call in (gw.handoffs, gw.audit, gw.policy, gw.models):
        with pytest.raises(NotAvailable):
            call()
    with pytest.raises(NotAvailable):
        gw.feedback("s-1", "m-1", rating="up")


def test_feedback_body_follows_the_contract():
    gw, rec = make({("POST", "/v1/feedback"): httpx.Response(204)})
    gw.feedback("s-1", "m-1", rating="down")
    assert rec.last_json() == {"session_id": "s-1", "message_id": "m-1", "rating": "down"}
    gw.feedback("s-1", "m-2", corrected_route="rag")
    assert rec.last_json() == {"session_id": "s-1", "message_id": "m-2", "corrected_route": "rag"}


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"rating": "meh"}, {"corrected_route": "vision"}, {"corrected_route": "nowhere"}],
)
def test_invalid_feedback_is_refused_before_sending(kwargs):
    gw, rec = make({})
    with pytest.raises(ValueError):
        gw.feedback("s-1", "m-1", **kwargs)
    assert rec.requests == []


def test_console_endpoints_parse_and_send_filters():
    gw, rec = make(
        {
            ("GET", "/v1/handoffs"): httpx.Response(
                200, json=[{"message_id": "m-1", "reason": "low_confidence"}]
            ),
            ("GET", "/v1/audit"): httpx.Response(200, json=[{"message_id": "m-1", "route": "llm"}]),
            ("GET", "/v1/policy"): httpx.Response(
                200, json={"version": 1, "confidence_threshold": 0.7, "effective_threshold": 0.76}
            ),
            ("GET", "/v1/models"): httpx.Response(
                200, json=[{"alias": "production", "version": "3", "tau": 0.76}]
            ),
        }
    )
    assert gw.handoffs()[0].reason == "low_confidence"
    assert rec.requests[-1].url.params["status"] == "open"
    assert gw.audit(route="llm", masked=True, since="2026-12-01")[0].route == "llm"
    assert dict(rec.requests[-1].url.params) == {
        "limit": "100",
        "route": "llm",
        "masked": "true",
        "since": "2026-12-01",
    }
    assert gw.policy().effective_threshold == 0.76
    assert gw.models()[0].alias == "production"


def test_factory_picks_client_from_mode(env):
    assert isinstance(get_gateway(), MockGateway)
    env.setenv("GATEWAY_MODE", "http")
    assert isinstance(get_gateway(get_settings()), HttpGateway)
