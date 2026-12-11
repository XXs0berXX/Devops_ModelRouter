"""The PII tests. These are the ones worth showing a banker."""

import pytest
from app.masking import MaskingFailed, MaskResult, mask, unmask, verify

RAW = (
    "My name is Imran Qureshi, CNIC 61750-1810111-2. The ATM debited my account "
    "181909378657 but gave no cash. Card 4532 0151 1283 0366, phone 0309-6037344, "
    "email imran.q@example.com, IBAN PK58 UNIL 5995 2890 7866 6617."
)


def test_nothing_recognisable_survives_masking():
    result = mask(RAW)
    for value in (
        "Imran Qureshi",
        "61750-1810111-2",
        "181909378657",
        "4532 0151 1283 0366",
        "0309-6037344",
        "imran.q@example.com",
        "PK58 UNIL 5995 2890 7866 6617",
    ):
        assert value not in result.text


def test_every_entity_type_is_counted():
    entities = mask(RAW).entities
    for label in ("PERSON", "CNIC", "ACCOUNT_NO", "CARD", "PK_PHONE", "EMAIL", "PK_IBAN"):
        assert entities.get(label), f"{label} was not masked"


def test_the_complaint_is_still_readable():
    """Masking must not destroy the meaning, or the cloud model cannot triage."""
    text = mask(RAW).text
    assert "ATM" in text and "gave no cash" in text


def test_the_same_value_gets_the_same_token():
    result = mask("Call 0309-6037344, I repeat, 0309-6037344.")
    assert result.text.count("<PK_PHONE_1>") == 2
    assert len(result.mapping) == 1


def test_names_are_masked_in_any_casing():
    for written in ("Mehwish Butt", "Mehwish BUTT", "mehwish butt"):
        assert written not in mask(f"I am {written} and my card was used.").text


def test_unmasking_restores_the_reply_for_the_customer():
    result = mask(RAW)
    reply = "We will review <CARD_1> and call <PERSON_1> back."
    restored = unmask(reply, result.mapping)
    assert "4532 0151 1283 0366" in restored
    assert "Imran Qureshi" in restored
    assert "<CARD_1>" not in restored


def test_a_message_with_no_pii_is_left_alone():
    result = mask("What is the annual fee on a debit card?")
    assert result.masked is False
    assert result.mapping == {}


def test_verify_fails_closed_on_text_that_was_not_masked():
    """The second scan is the whole safety argument: it must refuse, not warn."""
    with pytest.raises(MaskingFailed):
        verify(MaskResult(text="CNIC 61750-1810111-2 slipped through"))
