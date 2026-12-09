"""Unit tests for the independent PII scanner (run in the normal test job)."""

from pii_scan import find_pii, leaked_values


def kinds(text):
    return {f.kind for f in find_pii(text)}


def test_detects_pakistani_identifiers():
    assert "CNIC" in kinds("my cnic is 42101-1234567-2")
    assert "PK_PHONE" in kinds("call me on 0300-1234567 or +923211234567")
    assert "IBAN" in kinds("send to PK36SCBL0000001123456702")
    assert "CARD" in kinds("card 4111 1111 1111 1111 was charged")
    assert "ACCOUNT_NO" in kinds("account 00010012345678")
    assert "EMAIL" in kinds("mail ayesha.khan@example.pk")


def test_masked_text_is_clean():
    masked = "Customer <PERSON_1> with CNIC <CNIC_1> says ATM <ACCOUNT_1> gave no cash."
    assert find_pii(masked) == []


def test_non_luhn_numbers_are_not_cards():
    assert "CARD" not in kinds("reference 1234 5678 9012 3456")


def test_leaked_values_ignores_formatting():
    assert leaked_values("cnic 42101 1234567 2", ["42101-1234567-2"]) == ["42101-1234567-2"]
    assert leaked_values("cnic <CNIC_1>", ["42101-1234567-2"]) == []
