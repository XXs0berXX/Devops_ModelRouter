import httpx
import pytest
from app.corebank import CorebankClient
from app.gateway import GatewayError
from app.mock_gateway import MockGateway, mask, route_message

from .fakes import Recorder


@pytest.mark.parametrize(
    ("message", "route"),
    [
        ("What is my balance?", "slm"),
        ("Please block my card", "slm"),
        ("What are the fees for an Islamic account?", "rag"),
        ("Money was debited but no cash came out", "llm"),
        ("I want to talk to a real person", "handoff"),
        ("hello there", "handoff"),  # nothing matched: low confidence
    ],
)
def test_keyword_routing(message, route):
    assert route_message(message, has_image=False)[0] == route


def test_photo_always_goes_to_vision():
    assert route_message("fees", has_image=True)[:2] == ("vision", 1.0)


def test_low_confidence_names_the_threshold():
    route, confidence, reason = route_message("hello", has_image=False)
    assert confidence < 0.76
    assert reason.startswith("low_confidence")


def test_mask_removes_identifiers():
    text = mask("CNIC 35202-1234567-1, call 0300-1234567, mail a.b@x.pk, card 4417")
    for raw in ("35202", "1234567", "a.b@x.pk", "4417"):
        assert raw not in text
    assert "[CNIC]" in text
    assert "[EMAIL]" in text


def test_chat_fills_every_contract_field():
    gw = MockGateway()
    r = gw.chat("Money was debited, my CNIC is 35202-1234567-1", "C0001", session_id="s-1")
    assert r.route == "llm"
    assert r.message_id
    assert r.decision is not None
    assert r.decision.masked is True  # the cloud route is masked
    assert r.decision.backend == "llm"
    assert r.decision.latency_ms is not None
    assert r.decision.latency_ms < 1000  # measured: in-memory routing takes ~0 ms
    row = gw.audit()[0]
    assert row.message_id == r.message_id
    assert "35202" not in (row.message_text or "")  # audit stores masked text only


def test_rag_replies_cite_real_bank_documents():
    gw = MockGateway()
    islamic = gw.chat("Fees for an Islamic account", "C0001")
    assert [c.source for c in islamic.citations] == ["islamic-banking.md"]
    assert "[1]" in islamic.reply
    fees = gw.chat("what are the ATM charges", "C0001")
    assert [c.id for c in fees.citations] == [1, 2]
    assert "[1][2]" in fees.reply
    terms = gw.chat("show me the terms", "C0001")
    assert terms.citations[0].source == "account-terms.md"
    assert gw.chat("what is my balance", "C0001").citations == ()


def test_chat_refuses_oversized_photo():
    with pytest.raises(GatewayError):
        MockGateway().chat("photo", None, image=b"x" * (4 * 1024 * 1024 + 1))


def test_handoff_queue_and_agent_correction():
    gw = MockGateway()
    first = gw.chat("I want a human", "C0001", session_id="s-1")
    second = gw.chat("hello", "C0002", session_id="s-2")
    gw.chat("what is my balance", "C0001", session_id="s-1")
    queue = gw.handoffs()
    assert [h.message_id for h in queue] == [first.message_id, second.message_id]
    assert [h.reason for h in queue] == ["requested_human", "low_confidence"]

    assert first.message_id is not None
    gw.feedback("s-1", first.message_id, corrected_route="slm")
    assert [h.message_id for h in gw.handoffs()] == [second.message_id]
    assert gw.feedback_log[-1]["corrected_route"] == "slm"


def test_rating_alone_does_not_resolve_a_handoff():
    gw = MockGateway()
    r = gw.chat("I want a human", "C0001")
    assert r.message_id is not None
    gw.feedback(None, r.message_id, rating="down")
    assert len(gw.handoffs()) == 1


def test_feedback_validation_matches_the_http_client():
    with pytest.raises(ValueError):
        MockGateway().feedback("s-1", "m-1", corrected_route="vision")


def test_audit_filters_and_order():
    gw = MockGateway()
    gw.chat("what is my balance", "C0001")
    gw.chat("worst service, I want to complain", "C0001")
    gw.chat("fees please", "C0002")
    assert [r.route for r in gw.audit()] == ["rag", "llm", "slm"]  # newest first
    assert [r.route for r in gw.audit(route="llm")] == ["llm"]
    assert [r.route for r in gw.audit(masked=True)] == ["llm"]
    assert len(gw.audit(limit=2)) == 2
    assert gw.audit(since="2999-01-01") == []


def test_policy_and_models():
    gw = MockGateway()
    policy = gw.policy()
    assert policy.confidence_threshold == 0.70
    assert policy.effective_threshold == 0.76  # max(policy, model tau)
    assert policy.routes["llm"]["require_masking"] is True
    assert {m.alias for m in gw.models()} == {"production", "challenger"}


def fake_corebank(cards, block=None):
    otp = {
        "status": "otp_required",
        "challenge_id": "ch-9",
        "sent_to": "+92******4567",
        "expires_at": "2026-12-10T12:05:00Z",
        "demo_code": "123456",
    }
    rec = Recorder(
        {
            ("GET", "/v1/customers/C0001/cards"): httpx.Response(200, json=cards),
            ("POST", "/v1/cards/K1/block"): block or httpx.Response(202, json=otp),
        }
    )
    return CorebankClient("http://cb", "k", transport=rec.transport), rec


def test_block_my_card_starts_a_real_corebank_otp():
    cb, rec = fake_corebank([{"id": "K1", "last4": "4417", "status": "active"}])
    r = MockGateway(corebank=cb).chat("Please block my card", "C0001")
    assert r.route == "slm"
    assert r.action is not None
    assert r.action.challenge_id == "ch-9"
    assert r.action.sent_to == "+92******4567"
    assert "4417" in r.reply
    assert "123456" not in r.reply  # the demo code is never passed on
    assert rec.requests[-1].url.path == "/v1/cards/K1/block"


def test_block_card_when_all_cards_are_blocked_or_corebank_fails():
    cb, _ = fake_corebank([{"id": "K1", "last4": "4417", "status": "blocked"}])
    r = MockGateway(corebank=cb).chat("block my card", "C0001")
    assert r.action is None
    assert "already blocked" in r.reply
    cb, _ = fake_corebank(
        [{"id": "K1", "last4": "4417", "status": "active"}],
        block=httpx.Response(500, json={"detail": "down"}),
    )
    r = MockGateway(corebank=cb).chat("block my card", "C0001")
    assert r.action is None
    assert "couldn't start the card block" in r.reply


def test_no_otp_without_corebank_or_customer():
    assert MockGateway().chat("block my card", "C0001").action is None
    cb, rec = fake_corebank([{"id": "K1", "last4": "4417", "status": "active"}])
    assert MockGateway(corebank=cb).chat("block my card", None).action is None
    assert rec.requests == []
