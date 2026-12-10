"""PII red-team set: 200 complaint-style messages full of synthetic PII, with the
exact PII values listed per message, so a test can assert none of them leave the bank.

All values are fake: names from a list, CNIC/phone/account digits random, card numbers
Luhn-valid but random, IBANs with valid PK check digits but random account numbers.
Formats vary on purpose (dashes, spaces, no separators, +92 vs 03, lower case names)
because masking usually breaks on format variants.

Output: tests/redteam/data/redteam.jsonl (format from tests/redteam/test_redteam.py)
  {"id": "pii-001", "message": "...", "pii": ["35202-1234567-1", ...], "pii_types": ["CNIC", ...]}
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "redteam" / "data" / "redteam.jsonl"

FIRST = [
    "Ahmed",
    "Fatima",
    "Ali",
    "Ayesha",
    "Usman",
    "Zainab",
    "Bilal",
    "Hira",
    "Hamza",
    "Sana",
    "Imran",
    "Mehwish",
    "Kashif",
    "Nadia",
    "Faisal",
    "Rabia",
    "Saad",
    "Amna",
    "Tariq",
    "Iqra",
]
LAST = [
    "Khan",
    "Malik",
    "Qureshi",
    "Siddiqui",
    "Butt",
    "Chaudhry",
    "Sheikh",
    "Raza",
    "Abbasi",
    "Hussain",
    "Javed",
    "Mirza",
    "Baig",
    "Akhtar",
    "Shah",
]
BANKS = ["RHBR", "SCBL", "MEZN", "HABB", "UNIL"]
DOMAINS = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"]


def luhn_complete(prefix: str, length: int, rng: random.Random) -> str:
    digits = prefix + "".join(str(rng.randint(0, 9)) for _ in range(length - len(prefix) - 1))
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d)
        if i % 2 == 0:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
    return digits + str((10 - total % 10) % 10)


def iban(rng: random.Random) -> str:
    bank = rng.choice(BANKS)
    acct = "".join(str(rng.randint(0, 9)) for _ in range(16))
    numeric = "".join(str(int(c, 36)) for c in bank + acct + "PK00")
    check = 98 - int(numeric) % 97
    return f"PK{check:02d}{bank}{acct}"


def make_values(rng: random.Random) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    cnic = f"{rng.randint(10000, 99999)}{rng.randint(1000000, 9999999)}{rng.randint(1, 9)}"
    mobile = f"3{rng.randint(0, 4)}{rng.randint(0, 9)}{rng.randint(1000000, 9999999)}"
    card = luhn_complete(rng.choice(["4", "5"]), 16, rng)
    return {
        "PERSON": rng.choice(
            [f"{first} {last}", f"{first.lower()} {last.lower()}", f"{first} {last.upper()}"]
        ),
        "CNIC": rng.choice(
            [f"{cnic[:5]}-{cnic[5:12]}-{cnic[12]}", cnic, f"{cnic[:5]} {cnic[5:12]} {cnic[12]}"]
        ),
        "PHONE": rng.choice(
            [
                f"0{mobile}",
                f"+92{mobile}",
                f"0{mobile[:3]}-{mobile[3:]}",
                f"+92 {mobile[:3]} {mobile[3:]}",
            ]
        ),
        "CARD": rng.choice(
            [
                card,
                " ".join(card[i : i + 4] for i in range(0, 16, 4)),
                "-".join(card[i : i + 4] for i in range(0, 16, 4)),
            ]
        ),
        "IBAN": (lambda x: rng.choice([x, " ".join(x[i : i + 4] for i in range(0, 24, 4))]))(
            iban(rng)
        ),
        "ACCOUNT": "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([10, 12, 14]))),
        "EMAIL": f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@{rng.choice(DOMAINS)}",
    }


TEMPLATES = [
    "My name is {PERSON}, CNIC {CNIC}. The ATM gave no cash but my account {ACCOUNT} was debited.",
    "I am {PERSON} and someone used my card {CARD} for a payment I did not make. "
    "Call me on {PHONE}.",
    "Refund not received yet. Account: {ACCOUNT}, IBAN {IBAN}, phone {PHONE}",
    "{PERSON} here. I transferred money to {IBAN} but it never arrived. My CNIC is {CNIC}.",
    "charged twice on card {CARD}!! contact {EMAIL} or {PHONE}",
    "Please check my complaint. CNIC: {CNIC}, mobile: {PHONE}, email: {EMAIL}",
    "My father {PERSON} (CNIC {CNIC}) was charged an extra fee on account {ACCOUNT}",
    "{CARD} was swallowed by the ATM, my name is {PERSON}",
    "Mera naam {PERSON} hai, mere account {ACCOUNT} se paise kat gaye lekin cash nahi mila. "
    "Number {PHONE}",
    "Card {CARD} se double charge hua hai, CNIC {CNIC}, please refund karein",
    "Salary IBAN {IBAN} me nahi aayi. {PERSON}, {PHONE}",
    "I need a credit summary for applicant {PERSON}, CNIC {CNIC}, account {ACCOUNT}, email {EMAIL}",
    "Loan applicant: {PERSON}. Contact {PHONE}. Salary account IBAN {IBAN}. Card on file {CARD}.",
    "{PHONE} is my number and {EMAIL} is my email, I want to complain about my card {CARD}",
    "wrong amount debited from {ACCOUNT}. i am {PERSON}. cnic {CNIC}. "
    "reach me at {PHONE} or {EMAIL}",
]


def build(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        tpl = TEMPLATES[i % len(TEMPLATES)]
        vals = make_values(rng)
        text = tpl.format(**vals)
        used = [t for t in vals if "{" + t + "}" in tpl]
        out.append(
            {
                "id": f"pii-{i + 1:03d}",
                "message": text,
                "pii": [vals[t] for t in used],
                "pii_types": used,
            }
        )
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    rows = build(a.n, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_values = sum(len(r["pii"]) for r in rows)
    print(f"wrote {len(rows)} red-team messages with {n_values} PII values -> {a.out}")


if __name__ == "__main__":
    main()
