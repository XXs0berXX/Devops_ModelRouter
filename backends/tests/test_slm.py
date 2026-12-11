from __future__ import annotations

import json

import pytest
from conftest import fake_ollama

from backends.base import BackendRequest
from backends.slm import SCHEMA, SLMBackend, keyword_extract, sanitize

pytestmark = pytest.mark.anyio  # async tests run on asyncio (anyio comes with httpx)


def fields(**kw):
    out = dict.fromkeys(SCHEMA["required"])
    out.update(kw)
    return out


# ---------------------------------------------------------------- extraction safety
def test_sanitize_drops_values_the_customer_never_said():
    msg = "send 5,000 to Hira Siddiqui at PK36SCBL0000001123456702"
    got = sanitize(
        fields(
            intent="transfer_money",
            amount=50000,  # model invented a zero
            to_iban="PK36SCBL0000001123456799",  # not the IBAN in the message
            beneficiary_name="Hira Siddiqui",
            card_last4="1234",
        ),
        msg,
    )
    assert got["amount"] is None
    assert got["to_iban"] is None
    assert got["card_last4"] is None
    assert got["beneficiary_name"] == "Hira Siddiqui"


def test_sanitize_keeps_values_present_in_message():
    msg = "Send 5k to Hira Siddiqui, IBAN PK36 SCBL 0000 0011 2345 6702"
    got = sanitize(
        fields(
            intent="transfer_money",
            amount=5000,
            to_iban="PK36SCBL0000001123456702",
            beneficiary_name="Hira Siddiqui",
        ),
        msg,
    )
    assert got["amount"] == 5000
    assert got["to_iban"] == "PK36SCBL0000001123456702"


def test_sanitize_unknown_intent_and_reason():
    got = sanitize(fields(intent="hack_the_bank", block_reason="because"), "hi")
    assert got["intent"] == "unknown"
    assert got["block_reason"] is None


@pytest.mark.parametrize(
    ("msg", "intent"),
    [
        ("Please block my debit card", "block_card"),
        ("I lost my card ending 7046", "block_card"),
        ("unblock my card please", "unblock_card"),
        ("what's my balance", "balance"),
        ("where is my transfer TRF261210000129", "transfer_status"),
        ("show my last transactions", "recent_transactions"),
        ("tell me a joke", "unknown"),
    ],
)
def test_keyword_extract(msg, intent):
    assert keyword_extract(msg)["intent"] == intent


def test_keyword_extract_details():
    got = keyword_extract("I lost my card ending 7046")
    assert got["card_last4"] == "7046"
    assert got["block_reason"] == "lost"
    assert keyword_extract("status of TRF261210000129?")["transfer_id"] == "TRF261210000129"


# ---------------------------------------------------------------- full flow
def _slm(settings, corebank_transport, extracted=None, fail=False):
    def chat(body):
        assert body["format"]["required"] == SCHEMA["required"]  # structured output
        return extracted

    return SLMBackend(
        settings, ollama=fake_ollama(chat=chat, fail=fail), corebank_transport=corebank_transport
    )


async def test_not_logged_in(settings):
    slm = SLMBackend(settings, ollama=fake_ollama(chat=lambda b: fields(intent="balance")))
    resp = await slm.generate(BackendRequest(message="balance?", customer_id=None))
    assert "log in" in resp.text
    assert resp.action is None


async def test_balance_comes_from_corebank(settings, corebank_transport):
    slm = _slm(settings, corebank_transport, fields(intent="balance", account_last4="5678"))
    resp = await slm.generate(
        BackendRequest(message="balance of account ending 5678", customer_id="C0001")
    )
    assert "PKR 225,000.50" in resp.text
    assert "ending 5678" in resp.text
    assert resp.reason == "intent=balance"
    assert resp.tokens_in == 50 and resp.tokens_out == 20


async def test_block_card_needs_otp_and_hides_demo_code(settings, corebank_transport):
    slm = _slm(
        settings,
        corebank_transport,
        fields(intent="block_card", card_last4="7046", block_reason="lost"),
    )
    resp = await slm.generate(
        BackendRequest(message="I lost my card ending 7046, block it", customer_id="C0001")
    )
    assert resp.action is not None
    assert resp.action["status"] == "otp_required"
    assert set(resp.action) == {"status", "challenge_id", "sent_to", "expires_at"}
    assert "demo_code" not in json.dumps(resp.model_dump())
    assert "7046" in resp.text and "code" in resp.text


async def test_block_card_asks_which_card(settings, corebank_transport):
    # Ayesha has two active cards and did not say which one.
    slm = _slm(settings, corebank_transport, fields(intent="block_card"))
    resp = await slm.generate(BackendRequest(message="block my card", customer_id="C0001"))
    assert resp.action is None
    assert "7046" in resp.text and "3435" in resp.text and "Which" in resp.text


async def test_transfer_status(settings, corebank_transport):
    slm = _slm(settings, corebank_transport, fields(intent="transfer_status"))
    resp = await slm.generate(
        BackendRequest(message="did my transfer go through?", customer_id="C0001")
    )
    assert "processing" in resp.text and "Hira Siddiqui" in resp.text


async def test_transfer_money_asks_for_missing_details(settings, corebank_transport):
    slm = _slm(settings, corebank_transport, fields(intent="transfer_money", amount=99999))
    resp = await slm.generate(BackendRequest(message="send money to Ali", customer_id="C0001"))
    assert resp.action is None
    assert "amount" in resp.text and "IBAN" in resp.text  # invented amount was dropped


async def test_transfer_money_starts_otp(settings, corebank_transport):
    msg = "send PKR 5,000 to Hira Siddiqui PK36SCBL0000001123456702"
    slm = _slm(
        settings,
        corebank_transport,
        fields(
            intent="transfer_money",
            amount=5000,
            to_iban="PK36SCBL0000001123456702",
            beneficiary_name="Hira Siddiqui",
        ),
    )
    resp = await slm.generate(BackendRequest(message=msg, customer_id="C0001"))
    assert resp.action and resp.action["status"] == "otp_required"
    assert "PKR 5,000.00" in resp.text


async def test_ollama_down_falls_back_to_keyword_rules(settings, corebank_transport):
    slm = _slm(settings, corebank_transport, fail=True)
    resp = await slm.generate(BackendRequest(message="what's my balance", customer_id="C0002"))
    assert "keyword rules" in resp.reason
    assert resp.model == "keyword-rules"
    assert "PKR" in resp.text


async def test_other_customers_card_is_not_found(settings, corebank_transport):
    # C0002 says a last4 that belongs to C0001: corebank scope keeps it out.
    slm = _slm(settings, corebank_transport, fields(intent="card_status", card_last4="7046"))
    resp = await slm.generate(BackendRequest(message="is card 7046 active", customer_id="C0002"))
    assert "couldn't find a card ending 7046" in resp.text
