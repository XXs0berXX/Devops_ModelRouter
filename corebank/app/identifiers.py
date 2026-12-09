"""Generators and validators for Pakistani banking identifiers.

Everything produced here is synthetic, but well-formed: IBANs pass the
ISO 13616 mod-97 check and card numbers pass Luhn, so the gateway's masking
recognizers are tested against realistic values.
"""

from __future__ import annotations

import random
import re

BANK_CODE = "RAHB"  # Rahbar Bank (fictional)

CNIC_RE = re.compile(r"^\d{5}-\d{7}-\d$")
PHONE_RE = re.compile(r"^\+923\d{9}$")
IBAN_RE = re.compile(r"^PK\d{2}[A-Z]{4}\d{16}$")


def iban_check_digits(country: str, bban: str) -> str:
    rearranged = bban + country + "00"
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return f"{98 - int(numeric) % 97:02d}"


def make_iban(account_no: str) -> str:
    bban = BANK_CODE + account_no.zfill(16)
    return f"PK{iban_check_digits('PK', bban)}{bban}"


def is_valid_iban(iban: str) -> bool:
    iban = iban.replace(" ", "").upper()
    if not IBAN_RE.match(iban):
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def luhn_check_digit(partial: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(partial)):
        d = int(ch)
        if i % 2 == 0:  # these positions get doubled once the check digit is appended
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def is_valid_luhn(number: str) -> bool:
    return number.isdigit() and luhn_check_digit(number[:-1]) == number[-1]


CARD_BINS = {"Visa": "422164", "Mastercard": "542318", "PayPak": "220530"}


def make_pan(rng: random.Random, network: str) -> str:
    partial = CARD_BINS[network] + "".join(str(rng.randrange(10)) for _ in range(9))
    return partial + luhn_check_digit(partial)


def make_cnic(rng: random.Random, female: bool) -> str:
    region = rng.choice("1234567")
    first = region + "".join(str(rng.randrange(10)) for _ in range(4))
    middle = "".join(str(rng.randrange(10)) for _ in range(7))
    last = rng.choice("02468" if female else "13579")
    return f"{first}-{middle}-{last}"


def make_phone(rng: random.Random) -> str:
    prefix = rng.choice(["300", "301", "302", "303", "306", "311", "312", "321", "333", "345"])
    return f"+92{prefix}{rng.randrange(10**7):07d}"


def mask_pan(pan: str) -> str:
    return f"{pan[:4]} **** **** {pan[-4:]}"


def mask_phone(phone: str) -> str:
    return f"{phone[:3]}*******{phone[-3:]}"
