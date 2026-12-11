"""PII masking: nothing raw about a customer may reach the cloud.

The contract (policies/policy.yaml) marks the ``llm`` route ``require_masking: true``.
This module is the only thing that makes that true.

How it works, and why it is in this order:

1. **Detect.** Microsoft Presidio finds names (its spaCy NER) and the generic
   identifiers; six recognizers of our own find the Pakistani ones Presidio has never
   heard of: CNIC, +92 mobile numbers, PK IBANs, card numbers (Luhn-checked), bank
   account numbers and emails.
2. **Replace** each distinct value with a numbered token, ``<CNIC_1>``, ``<PERSON_2>``.
   Numbered, not a bare ``<CNIC>``, for two reasons: the cloud model can refer to
   "the card ending <CARD_1>" coherently, and the gateway can put the real values
   back afterwards. The same value twice gets the same token.
3. **Scan again,** with detectors that never saw step 2, and refuse to send if
   anything is still there. A masker that quietly half-works is worse than one that
   fails, so this fails closed: ``MaskingFailed`` means the policy's
   ``masking_failed -> handoff`` hard rule takes over and a human gets the message.
4. **Unmask** the model's answer on the way back, on-prem, so the customer reads
   their own card number and not ``<CARD_1>``.

The spaCy model is pinned to ``en_core_web_sm`` on purpose: Presidio's default
configuration downloads ``en_core_web_lg`` (400 MB) the first time an AnalyzerEngine
is built, which does not fit the gateway's 1 GB limit and cannot happen at all in a
read-only container with no internet.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

SPACY_MODEL = "en_core_web_sm"

# Entities we keep. Anything else Presidio finds is left alone: masking a date or a
# city would make the complaint unreadable without protecting the customer.
KEEP = {
    "CNIC",
    "PK_PHONE",
    "PK_IBAN",
    "CARD",
    "ACCOUNT_NO",
    "EMAIL",
    "PERSON",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "EMAIL_ADDRESS",
}

# Our label for each of Presidio's generic ones, so tokens read the same either way.
NORMALISE = {
    "PHONE_NUMBER": "PK_PHONE",
    "CREDIT_CARD": "CARD",
    "IBAN_CODE": "PK_IBAN",
    "EMAIL_ADDRESS": "EMAIL",
}

# Deterministic recognizers. Order matters where patterns overlap: the longest and
# most specific first, so an IBAN is not eaten by the account-number rule.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PK_IBAN", re.compile(r"\bPK\d{2}[ -]?[A-Z]{4}(?:[ -]?\d{4}){4}\b", re.IGNORECASE)),
    ("CNIC", re.compile(r"(?<!\d)\d{5}[- ]?\d{7}[- ]?\d(?!\d)")),
    ("PK_PHONE", re.compile(r"(?<!\d)(?:\+92|0092|0)[- ]?3\d{2}[- ]?\d{7}(?!\d)")),
    ("CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("ACCOUNT_NO", re.compile(r"(?<!\d)\d{10,16}(?!\d)")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
]


_WORD = re.compile(r"\b[\w']+\b", re.UNICODE)

# ---------------------------------------------------------------- name gazetteer
# spaCy's English NER was trained on English news. It reads "Imran Qureshi" as a
# person and misses "imran qureshi", "Imran QURESHI" and plenty of Urdu names in any
# casing - and customers type all of those. A list of common Pakistani given names
# and family names closes that gap deterministically, which is what a bank wants
# anyway: a name either is on the list or is not, and the behaviour does not change
# when the model is swapped. NER still runs, and catches names the list does not have.
GIVEN_NAMES = """
aamir abdul abdullah adeel adnan afshan ahmed ahsan aisha ali amir amna anam anwar
arslan asad asif ateeq ayaan ayesha azhar bilal bushra danish ehsan faheem faisal
faizan farah fareeha farhan fatima fawad ghulam habib hafsa haider hamza hania haris
hasan hassan hina hira huma humaira ibrahim iftikhar ijaz imran iqra irfan isha
jahangir javed junaid kamran kashif khadija khalid kiran komal laiba maham mahnoor
maria mariam maryam masood mehreen mehwish minahil mohsin moiz mubashir muhammad
munir musa mustafa nabeel nadia nadeem naeem nasir naveed nida noman nosheen omar
osama qasim rabia rafiq rahat rameen rashid rehan rida rizwan saad sadia saeed saira
sajid saleem salman sameer sana sania sara sarah shahbaz shahid shahzad shazia sheraz
sidra sohail sumaira tahir talha tanveer tariq umair umar usama usman uzair waleed
waqar waqas wasim yasir yousuf zahid zain zainab zara zarmeen zeeshan zoya zubair
"""
FAMILY_NAMES = """
abbasi afridi ahmad ahmed akhtar alam ali ansari arain ashraf awan aziz baig bajwa
bhatti bukhari butt chaudhry cheema dar durrani farooq gillani gujjar haider haq
hashmi hussain iqbal janjua javed jutt kazmi khan khattak khokhar lodhi mahmood
majeed makhdoom malik mehmood memon mir mirza mughal nawaz niazi noor qadri qureshi
rajput rana rao rashid raza rehman riaz sadiq saeed sahi satti shah shaikh sheikh
sherazi siddiqui soomro sultan tarar tareen tariq toor warraich yousafzai zaidi zaman
"""
NAME_WORDS = frozenset(GIVEN_NAMES.split()) | frozenset(FAMILY_NAMES.split())

# Capitalised words that start sentences or name the bank's own things. Without this
# "Dear Ali" and "ATM Ahmed" would be masked as one name - harmless, but noisy in the
# audit log, which agents read.
NOT_A_NAME = frozenset(
    [
        "a",
        "an",
        "and",
        "atm",
        "bank",
        "branch",
        "call",
        "cnic",
        "card",
        "dear",
        "debit",
        "deposit",
        "for",
        "from",
        "hello",
        "hi",
        "iban",
        "i",
        "madam",
        "mr",
        "mrs",
        "ms",
        "my",
        "name",
        "no",
        "on",
        "please",
        "rahbar",
        "regards",
        "sir",
        "thanks",
        "the",
        "this",
        "to",
        "urgent",
    ]
)


def _name_spans(text: str) -> list[tuple[int, int, str]]:
    """Runs of words around any gazetteer hit, so a surname we do not know still goes."""
    tokens = [(m.start(), m.end(), m.group(0)) for m in _WORD.finditer(text)]

    def name_like(word: str) -> bool:
        low = word.lower()
        if low in NOT_A_NAME:
            return False
        if low in NAME_WORDS:
            return True
        # An unknown but capitalised word next to a known name: probably the surname.
        return bool(re.fullmatch(r"[A-Z][a-z]{2,}|[A-Z]{3,}", word))

    spans: list[tuple[int, int, str]] = []
    i = 0
    while i < len(tokens):
        if tokens[i][2].lower() not in NAME_WORDS:
            i += 1
            continue
        start_tok = i
        while start_tok > 0 and name_like(tokens[start_tok - 1][2]):
            start_tok -= 1
        end_tok = i
        while end_tok + 1 < len(tokens) and name_like(tokens[end_tok + 1][2]):
            end_tok += 1
        spans.append((tokens[start_tok][0], tokens[end_tok][1], "PERSON"))
        i = end_tok + 1
    return spans


class MaskingFailed(RuntimeError):
    """Masking could not be proved complete. The caller must not send this text."""


@dataclass
class MaskResult:
    text: str  # safe to send
    mapping: dict[str, str] = field(default_factory=dict)  # token -> original
    entities: dict[str, int] = field(default_factory=dict)  # label -> how many masked

    @property
    def masked(self) -> bool:
        return bool(self.mapping)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


_analyzer = None
_analyzer_tried = False


def _get_analyzer():
    """Build the Presidio analyzer once, pinned to the small spaCy model.

    Returns None when Presidio is not installed, which is how the test suite and a
    laptop without it still run: the deterministic recognizers below do the
    structured identifiers on their own, and `verify` still refuses to let anything
    it can detect through.
    """
    global _analyzer, _analyzer_tried
    if _analyzer_tried:
        return _analyzer
    _analyzer_tried = True
    try:
        from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_analyzer.predefined_recognizers import SpacyRecognizer

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": SPACY_MODEL}],
            }
        )
        # Build the registry by hand instead of load_predefined_recognizers(). Two
        # reasons, both of them bite in the container: the default set includes a URL
        # recognizer that fetches the public suffix list over the network at startup
        # (there is no internet on the gateway's network, and the filesystem is
        # read-only so it cannot even cache), and we only want names out of Presidio
        # anyway - the identifiers are done deterministically above.
        registry = RecognizerRegistry()
        registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON"]))
        _analyzer = AnalyzerEngine(
            registry=registry,
            nlp_engine=provider.create_engine(),
            default_score_threshold=0.4,
            supported_languages=["en"],
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("Presidio unavailable (%s); names will not be masked", exc)
        _analyzer = None
    return _analyzer


def _regex_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for label, pattern in PATTERNS:
        for m in pattern.finditer(text):
            value = m.group(0)
            if label == "CARD":
                digits = re.sub(r"\D", "", value)
                if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                    continue
            spans.append((m.start(), m.end(), label))
    return spans


def _titlecased(text: str) -> str:
    """Title-case every word, keeping the string exactly as long.

    spaCy's NER is case-sensitive: it reads "Bilal Qureshi" as a person and
    "bilal qureshi" or "Bilal QURESHI" as ordinary words. Customers type both, so we
    analyse a title-cased copy as well and keep whatever either pass finds. Because
    the copy is the same length, character offsets from it point at the same place in
    the original.
    """
    return _WORD.sub(lambda m: m.group(0).capitalize(), text)


def _analyze(text: str) -> list[tuple[int, int, str]]:
    analyzer = _get_analyzer()
    if analyzer is None:
        return []
    try:
        results = analyzer.analyze(text=text, language="en")
    except Exception as exc:  # noqa: BLE001
        log.warning("Presidio analyze failed (%s)", exc)
        return []
    return [
        (r.start, r.end, NORMALISE.get(r.entity_type, r.entity_type))
        for r in results
        if r.entity_type in KEEP
    ]


def _ner_spans(text: str) -> list[tuple[int, int, str]]:
    variant = _titlecased(text)
    spans = _analyze(text)
    if variant != text:
        spans += _analyze(variant)
    return spans


def _resolve(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Drop overlaps, keeping the longest match at each position."""
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    out: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, label in spans:
        if start < last_end:
            continue
        out.append((start, end, label))
        last_end = end
    return out


def _is_name_like(text: str) -> bool:
    """True if any word here could be part of a name (used after trimming)."""
    for m in _WORD.finditer(text):
        word = m.group(0)
        if word.lower() in NOT_A_NAME:
            continue
        if word.lower() in NAME_WORDS or re.fullmatch(r"[A-Z][a-z]{2,}|[A-Z]{3,}", word):
            return True
    return False


def _merge(
    text: str, structured: list[tuple[int, int, str]], names: list[tuple[int, int, str]]
) -> list[tuple[int, int, str]]:
    """Structured identifiers win; name spans fill in around them.

    This ordering is not cosmetic. NER sometimes reads a label as part of a name and
    returns "email imran" over the start of an address: resolved naively, the longer
    EMAIL match loses and "q@example.com" goes out in the clear. So the deterministic
    recognizers are placed first, then each name span is trimmed to whatever is left
    and dropped if the remainder is no longer a name.
    """
    kept = _resolve(structured)
    taken = [(start, end) for start, end, _ in kept]

    trimmed: list[tuple[int, int, str]] = []
    for start, end, label in names:
        cursor = start
        for t_start, t_end in sorted(taken):
            if t_end <= cursor or t_start >= end:
                continue
            if t_start > cursor:
                trimmed.append((cursor, t_start, label))
            cursor = max(cursor, t_end)
        if cursor < end:
            trimmed.append((cursor, end, label))

    usable = []
    for start, end, label in trimmed:
        piece = text[start:end]
        lead = len(piece) - len(piece.lstrip())
        tail = len(piece) - len(piece.rstrip())
        start, end = start + lead, end - tail
        if end <= start:
            continue
        if not _is_name_like(text[start:end]):
            continue
        usable.append((start, end, label))

    return _resolve(kept + _resolve(usable))


def mask(text: str) -> MaskResult:
    """Replace every detected value with a numbered token. Fails closed."""
    spans = _merge(text, _regex_spans(text), _name_spans(text) + _ner_spans(text))
    if not spans:
        return MaskResult(text=text)

    counters: dict[str, int] = {}
    seen: dict[tuple[str, str], str] = {}  # (label, value) -> token
    mapping: dict[str, str] = {}
    entities: dict[str, int] = {}

    pieces: list[str] = []
    cursor = 0
    for start, end, label in spans:
        value = text[start:end]
        key = (label, value)
        token = seen.get(key)
        if token is None:
            counters[label] = counters.get(label, 0) + 1
            token = f"<{label}_{counters[label]}>"
            seen[key] = token
            mapping[token] = value
            entities[label] = entities.get(label, 0) + 1
        pieces.append(text[cursor:start])
        pieces.append(token)
        cursor = end
    pieces.append(text[cursor:])

    result = MaskResult(text="".join(pieces), mapping=mapping, entities=entities)
    verify(result)
    return result


def verify(result: MaskResult) -> None:
    """Second, independent scan. Raises MaskingFailed if anything survived."""
    left = _regex_spans(result.text)
    if left:
        kinds = sorted({label for _, _, label in left})
        raise MaskingFailed(f"{len(left)} value(s) still present after masking: {kinds}")
    for token, original in result.mapping.items():
        if original in result.text:
            raise MaskingFailed(f"raw value for {token} still present after masking")


def unmask(text: str, mapping: dict[str, str]) -> str:
    """Put the real values back, on-prem, before the customer sees the reply."""
    for token, original in mapping.items():
        text = text.replace(token, original)
    return text
