import random

from app.identifiers import (
    CNIC_RE,
    PHONE_RE,
    is_valid_iban,
    is_valid_luhn,
    make_cnic,
    make_iban,
    make_pan,
    make_phone,
    mask_pan,
)


def test_iban_is_valid_and_formatted():
    iban = make_iban("00010012345678")
    assert iban.startswith("PK") and "RAHB" in iban
    assert len(iban) == 24
    assert is_valid_iban(iban)


def test_iban_rejects_typo():
    iban = make_iban("00010012345678")
    broken = iban[:-1] + ("0" if iban[-1] != "0" else "1")
    assert not is_valid_iban(broken)


def test_pans_pass_luhn():
    rng = random.Random(1)
    for network in ("Visa", "Mastercard", "PayPak"):
        pan = make_pan(rng, network)
        assert len(pan) == 16 and is_valid_luhn(pan)
    assert is_valid_luhn("4111111111111111")
    assert not is_valid_luhn("4111111111111112")


def test_cnic_gender_digit_and_phone_format():
    rng = random.Random(2)
    female, male = make_cnic(rng, True), make_cnic(rng, False)
    assert CNIC_RE.match(female) and CNIC_RE.match(male)
    assert int(female[-1]) % 2 == 0 and int(male[-1]) % 2 == 1
    assert PHONE_RE.match(make_phone(rng))


def test_mask_pan_hides_middle():
    assert mask_pan("4221640000001234") == "4221 **** **** 1234"
