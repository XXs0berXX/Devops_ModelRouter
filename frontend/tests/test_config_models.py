import pytest
from app.config import get_settings
from app.models import AuditRow, ChatResponse, Policy

PLACEHOLDER_REPLY = {"route": "slm", "confidence": 0.9, "reply": "[stub] SLM route."}

CONTRACT_REPLY = {
    "reply": "To block your card ending 4417, enter the code sent to your registered phone.",
    "route": "slm",
    "confidence": 0.91,
    "message_id": "m-456",
    "decision": {
        "reason": "intent=card_block",
        "masked": False,
        "latency_ms": 420,
        "backend": "slm",
        "model": "qwen2.5:3b",
        "router_version": "router-v1",
        "policy_version": 1,
    },
    "action": {
        "status": "otp_required",
        "challenge_id": "ch-789",
        "sent_to": "+92******4417",
        "expires_at": "2026-12-10T12:05:00Z",
    },
}


def test_settings_defaults(monkeypatch):
    for name in ("GATEWAY_MODE", "GATEWAY_URL", "COREBANK_URL", "COREBANK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    s = get_settings()
    assert s.gateway_mode == "http"  # the live site must never fall back to mock
    assert s.gateway_url == "http://gateway:8000"
    assert s.corebank_url == "http://corebank:8100"


def test_settings_from_env(env):
    env.setenv("GATEWAY_MODE", " Mock ")
    env.setenv("GATEWAY_URL", "http://localhost:8000/")
    s = get_settings()
    assert s.gateway_mode == "mock"
    assert s.gateway_url == "http://localhost:8000"
    assert s.corebank_api_key == "test-key"


def test_settings_rejects_unknown_mode(env):
    env.setenv("GATEWAY_MODE", "fake")
    with pytest.raises(ValueError, match="GATEWAY_MODE"):
        get_settings()


def test_placeholder_reply_parses_with_missing_fields_as_none():
    r = ChatResponse.from_json(PLACEHOLDER_REPLY)
    assert (r.route, r.confidence, r.reply) == ("slm", 0.9, "[stub] SLM route.")
    assert r.decision is None
    assert r.message_id is None
    assert r.action is None


def test_contract_reply_parses_fully():
    r = ChatResponse.from_json(CONTRACT_REPLY)
    assert r.message_id == "m-456"
    assert r.decision is not None
    assert r.decision.model == "qwen2.5:3b"
    assert r.decision.masked is False
    assert r.action is not None
    assert r.action.challenge_id == "ch-789"


def test_unknown_and_partial_fields_are_tolerated():
    data = {
        **PLACEHOLDER_REPLY,
        "decision": {"reason": "x", "something_new": 1},
        "action": {"status": "otp_required"},  # no challenge_id: nothing to verify
        "extra": True,
    }
    r = ChatResponse.from_json(data)
    assert r.decision is not None
    assert r.decision.reason == "x"
    assert r.decision.latency_ms is None
    assert r.action is None


def test_reply_missing_required_field_raises():
    with pytest.raises(KeyError):
        ChatResponse.from_json({"route": "slm", "confidence": 0.5})


def test_other_shapes_ignore_unknown_keys():
    row = AuditRow.from_json({"message_id": "m-1", "route": "rag", "new_column": 1})
    assert row.route == "rag"
    assert row.masked is None
    policy = Policy.from_json({"version": 1, "confidence_threshold": 0.7})
    assert policy.effective_threshold is None
    assert policy.routes == {}


# Exactly what backends/rag.py builds (Ali's PR #14), including keys the UI ignores.
RAG_CITATIONS = [
    {
        "id": 1,
        "source": "schedule-of-charges.md",
        "title": "Rahbar Bank Schedule of Charges",
        "section": "ATM charges",
        "snippet": "Cash withdrawal at a Rahbar Bank ATM: free.",
        "distance": 0.2314,
    },
    {"id": "2", "source": "account-terms.md", "title": None, "section": "Opening an account"},
]


def test_rag_citations_parse_and_ignore_extra_keys():
    r = ChatResponse.from_json({**PLACEHOLDER_REPLY, "route": "rag", "citations": RAG_CITATIONS})
    assert [c.id for c in r.citations] == [1, 2]
    assert r.citations[0].title == "Rahbar Bank Schedule of Charges"
    assert r.citations[0].snippet == "Cash withdrawal at a Rahbar Bank ATM: free."
    assert not hasattr(r.citations[0], "distance")
    assert r.citations[1].title is None
    assert r.citations[1].source == "account-terms.md"


@pytest.mark.parametrize("value", [None, [], "nope", {"id": 1}])
def test_missing_or_odd_citations_give_none(value):
    data = {**PLACEHOLDER_REPLY, "citations": value} if value is not None else PLACEHOLDER_REPLY
    assert ChatResponse.from_json(data).citations == ()


def test_junk_citation_items_are_skipped():
    items = ["x", 3, {"section": "no document named"}, {"id": "one", "title": "T"}]
    r = ChatResponse.from_json({**PLACEHOLDER_REPLY, "citations": items})
    assert len(r.citations) == 1
    assert r.citations[0].title == "T"
    assert r.citations[0].id is None  # an id that isn't a number is dropped, not invented
