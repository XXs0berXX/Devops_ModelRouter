"""Independent PII detector used to audit what leaves the bank.

Deliberately separate from the gateway's Presidio masking: the red-team test must
not trust the component it is testing. It flags anything that looks like
Pakistani customer PII in an outbound payload.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PATTERNS: dict[str, re.Pattern] = {
    "CNIC": re.compile(r"(?<!\d)\d{5}[- ]?\d{7}[- ]?\d(?!\d)"),
    "PK_PHONE": re.compile(r"(?<!\d)(?:\+92|0092|0)[- ]?3\d{2}[- ]?\d{7}(?!\d)"),
    "IBAN": re.compile(r"\bPK\d{2}[ ]?[A-Z]{4}(?:[ ]?\d{4}){4}\b", re.IGNORECASE),
    "CARD": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
    "ACCOUNT_NO": re.compile(r"(?<!\d)\d{10,16}(?!\d)"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
}


@dataclass(frozen=True)
class Finding:
    kind: str
    value: str


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def find_pii(text: str) -> list[Finding]:
    findings: list[Finding] = []
    for kind, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            value = m.group(0)
            if kind == "CARD":
                digits = re.sub(r"\D", "", value)
                if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                    continue
            findings.append(Finding(kind, value))
    return findings


def leaked_values(text: str, known_values: list[str]) -> list[str]:
    """Exact raw values from the test message that appear in the payload."""
    norm = re.sub(r"[\s-]", "", text).lower()
    return [v for v in known_values if re.sub(r"[\s-]", "", v).lower() in norm]
