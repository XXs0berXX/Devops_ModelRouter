from datetime import UTC, datetime

import pytest
from app.components import (
    ROUTE_META,
    decision_html,
    decision_rows,
    route_trail_html,
    sources_html,
)
from app.models import ChatResponse, Citation
from app.ui import greeting

from .test_config_models import CONTRACT_REPLY, PLACEHOLDER_REPLY, RAG_CITATIONS

PLACEHOLDER = ChatResponse.from_json(PLACEHOLDER_REPLY)
FULL = ChatResponse.from_json(CONTRACT_REPLY)


def test_placeholder_reply_dims_the_steps_it_cannot_know():
    out = route_trail_html(PLACEHOLDER, threshold=None, animate=False)
    assert out.count('class="rt-step off"') == 3
    assert "Waiting for the gateway" in out
    assert "SLM" in out  # route and confidence are always real
    assert "90%" in out
    assert "rt-tick" not in out  # no /v1/policy yet: no threshold tick
    assert "rt-anim" not in out


def test_full_reply_lights_every_step():
    out = route_trail_html(FULL, threshold=0.76, animate=True)
    assert 'class="rt-step off"' not in out
    assert "No masking needed" in out
    assert "Policy v1" in out
    assert "τ 0.76" in out
    assert "left:76%" in out
    assert "rt-anim" in out


def test_cloud_route_says_masked():
    decision = {**CONTRACT_REPLY["decision"], "masked": True}
    resp = ChatResponse.from_json({**CONTRACT_REPLY, "route": "llm", "decision": decision})
    out = route_trail_html(resp, threshold=0.76, animate=False)
    assert "PII masked" in out
    assert "rt-chip rt-llm" in out
    assert "Cloud LLM" in out


def test_low_confidence_bar_and_clamping():
    low = ChatResponse(reply="r", route="handoff", confidence=0.41)
    assert "rt-fill low" in route_trail_html(low, threshold=0.76, animate=False)
    weird = ChatResponse(reply="r", route="slm", confidence=1.7)
    assert "--w:100%" in route_trail_html(weird, threshold=None, animate=False)


def test_unknown_route_is_escaped_not_trusted():
    resp = ChatResponse(reply="r", route='<img src=x onerror="alert(1)">', confidence=0.5)
    out = route_trail_html(resp, threshold=None, animate=False)
    assert "<img" not in out
    assert "rt-chip rt-other" in out


def test_every_contract_route_has_a_chip():
    assert set(ROUTE_META) == {"slm", "rag", "llm", "vision", "handoff"}


def test_details_show_na_for_missing_fields():
    rows = dict(decision_rows(PLACEHOLDER))
    assert rows["Route"] == "slm"
    assert rows["Reason"] is None
    assert rows["Message id"] is None
    out = decision_html(PLACEHOLDER, "src")
    assert '<dt>Reason</dt><dd><span class="na">n/a</span></dd>' in out


def test_details_come_from_the_reply_not_from_the_ui():
    """Change the reply and every shown value changes with it: nothing is hardcoded."""
    decision = {
        "reason": "intent=card_block",
        "masked": True,
        "latency_ms": 1234,
        "backend": "llm",
        "model": "some-model-x",
        "router_version": "router-v9",
        "policy_version": 7,
    }
    resp = ChatResponse.from_json(
        {
            "reply": "r",
            "route": "llm",
            "confidence": 0.83,
            "message_id": "m-xyz",
            "decision": decision,
        }
    )
    out = decision_html(resp, "Reported by the gateway for this message.")
    for shown in ("intent=card_block", "1234 ms", "some-model-x", "router-v9", "m-xyz", "83%"):
        assert shown in out
    assert "<dt>Masked before cloud</dt><dd>yes</dd>" in out
    assert "Reported by the gateway" in out
    trail = route_trail_html(resp, threshold=None, animate=False)
    assert "Classified · router-v9" in trail
    assert "Policy v7" in trail
    assert "PII masked" in trail


def test_details_escape_gateway_text():
    resp = ChatResponse.from_json({**CONTRACT_REPLY, "decision": {"reason": "<b>x</b>"}})
    out = decision_html(resp, "src")
    assert "<b>" not in out
    assert "&lt;b&gt;x&lt;/b&gt;" in out


@pytest.mark.parametrize(
    ("utc_hour", "expected"),
    # 22:00 UTC is 03:00 in Lahore, which still counts as evening.
    [(3, "Good morning"), (9, "Good afternoon"), (14, "Good evening"), (22, "Good evening")],
)
def test_greeting_uses_pakistan_time(utc_hour, expected):
    now = datetime(2026, 12, 10, utc_hour, tzinfo=UTC)  # PKT = UTC+5
    assert greeting("Ayesha Khan", now) == f"{expected}, Ayesha"
    assert greeting(None, now) == expected


class FakeUpload:
    def __init__(self, data: bytes):
        self.data = data

    def getvalue(self) -> bytes:
        return self.data


class FakeChatValue:
    def __init__(self, text, files):
        self.text = text
        self.files = files


def test_split_prompt():
    from app.components import split_prompt

    assert split_prompt(None) is None
    assert split_prompt("  hello ") == ("hello", None)
    assert split_prompt("   ") is None
    assert split_prompt(FakeChatValue("my CNIC", [FakeUpload(b"img")])) == ("my CNIC", b"img")
    assert split_prompt(FakeChatValue("", [FakeUpload(b"img")])) == ("", b"img")  # photo only
    assert split_prompt(FakeChatValue("", [])) is None


def test_otp_expiry_is_shown_in_pakistan_time():
    from app.components import _clock

    assert _clock("2026-12-10T12:05:00Z") == "17:05"
    assert _clock("2026-12-10T12:05:00") == "17:05"  # no zone: corebank uses UTC
    assert _clock("not a date") is None
    assert _clock(None) is None


def test_sources_are_numbered_with_document_and_section():
    resp = ChatResponse.from_json({**PLACEHOLDER_REPLY, "route": "rag", "citations": RAG_CITATIONS})
    out = sources_html(resp.citations)
    assert "Sources" in out
    assert '<span class="src-n">1</span>' in out
    assert "Schedule of Charges" in out
    assert "Rahbar Bank Schedule" not in out  # the bank name is trimmed
    assert "· ATM charges" in out
    assert 'title="Cash withdrawal at a Rahbar Bank ATM: free."' in out  # snippet on hover
    assert "account-terms.md" in out  # no title: the file name stands in
    assert "0.2314" not in out  # retrieval distance is never shown


def test_sources_escape_gateway_text():
    bad = Citation(id=1, title="<script>x</script>", section='"><b>', snippet='" onmouseover="x')
    out = sources_html((bad,))
    assert "<script>" not in out
    assert "<b>" not in out
    assert '" onmouseover' not in out


def test_no_citations_no_sources_block():
    assert sources_html(()) == ""
    assert sources_html((Citation(title="T"),)).count("src-n") == 0  # no id, no badge
