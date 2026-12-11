"""In-memory stand-in for the gateway, for laptop development (GATEWAY_MODE=mock).

It answers every endpoint in the contract, including the ones the real gateway
doesn't have yet, so all pages can be built and tested now. Routing uses keyword
rules like the placeholder gateway. It never runs on the VM.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from .corebank import CorebankClient, CorebankError
from .gateway import check_image, feedback_body
from .models import (
    AuditRow,
    ChatResponse,
    Citation,
    Decision,
    Handoff,
    ModelVersion,
    OtpAction,
    Policy,
)

POLICY_THRESHOLD = 0.70
MODEL_TAU = 0.76  # contract §7.5: effective threshold = max(policy, model tau)
ROUTER_VERSION = "router-mock"

# (route, pattern, reason). First match wins; same idea as the placeholder gateway.
RULES: list[tuple[str, str, str]] = [
    ("handoff", r"\b(human|agent|real person|manager)\b", "requested_human"),
    ("llm", r"\b(complain|complaint|debited|fraud|no cash|angry|worst)\b", "complaint"),
    ("rag", r"\b(fees?|charges?|profit rate|islamic|terms|schedule)\b", "product_question"),
    ("slm", r"\b(balance|block|card|transfer|statement|account)\b", "account_action"),
]

# (backend, model) the real gateway would use for each route. Handoff calls no model.
BACKENDS: dict[str, tuple[str | None, str | None]] = {
    "slm": ("slm", "qwen2.5:3b"),
    "rag": ("rag", "qwen2.5:3b"),
    "llm": ("llm", "llama-3.3-70b (mock)"),
    "vision": ("vision", "qwen2.5vl:3b"),
    "handoff": (None, None),
}

REPLIES = {
    "slm": "I can help with that on your account. (mock reply from the on-prem model)",
    "rag": "Here is what our product terms say [1]. (mock reply with bank documents)",
    "llm": "I'm sorry this happened. I've noted the details for review. (mock cloud reply)",
    "vision": "Thanks, I've read the document in your photo. (mock vision reply)",
    "handoff": "I'm passing you to one of our agents, who will reply here shortly.",
}

# Citations shaped like backends/rag.py's, with real titles and sections from rag/docs,
# so the laptop demo looks like the live system. (keyword, [(source, title, section,
# snippet)]). First match wins; the empty pattern last always matches.
_RAG_SOURCES: list[tuple[str, list[tuple[str, str, str, str]]]] = [
    (
        "islamic",
        [
            (
                "islamic-banking.md",
                "Rahbar Islamic - Islamic Banking Products",
                "Rahbar Islamic Savings Account (Mudarabah)",
                "A Mudarabah-based account: profit is not fixed in advance and is paid monthly.",
            )
        ],
    ),
    (
        "fee|charge",
        [
            (
                "schedule-of-charges.md",
                "Rahbar Bank Schedule of Charges",
                "Account maintenance",
                "Rahbar Savings Account: free if the average monthly balance is PKR 50,000 "
                "or more; otherwise PKR 100 per month.",
            ),
            (
                "schedule-of-charges.md",
                "Rahbar Bank Schedule of Charges",
                "ATM charges",
                "Cash withdrawal at a Rahbar Bank ATM: free.",
            ),
        ],
    ),
    (
        "",
        [
            (
                "account-terms.md",
                "Rahbar Bank Deposit Accounts - Key Terms",
                "Rahbar Savings Account",
                "A profit-bearing conventional savings account.",
            )
        ],
    ),
]


def rag_citations(message: str) -> tuple[Citation, ...]:
    text = message.lower()
    docs = next(d for pattern, d in _RAG_SOURCES if re.search(pattern, text))
    return tuple(
        Citation(id=i, source=src, title=title, section=sec, snippet=snip)
        for i, (src, title, sec, snip) in enumerate(docs, 1)
    )


# Rough PII patterns so the mock audit log never holds raw identifiers. The real
# masking layer is the gateway's (Zarmeen); this is only good enough for fake data.
_MASKS = [
    (re.compile(r"\b\d{5}-?\d{7}-?\d\b"), "[CNIC]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"(?:\+92|0)3\d{2}[- ]?\d{7}\b"), "[PHONE]"),
    (re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"), "[IBAN]"),
    (re.compile(r"\b\d{4,}\b"), "[NUMBER]"),
]


def mask(text: str) -> str:
    for pattern, placeholder in _MASKS:
        text = pattern.sub(placeholder, text)
    return text


def route_message(message: str, has_image: bool) -> tuple[str, float, str]:
    """Return (route, confidence, reason)."""
    if has_image:
        return "vision", 1.0, "hard rule: image_present -> vision"
    text = message.lower()
    for name, pattern, reason in RULES:
        if match := re.search(pattern, text):
            return name, 0.91, f"{reason}: matched '{match.group(0)}'"
    return "handoff", 0.41, f"low_confidence: 0.41 below threshold {MODEL_TAU}"


# (minutes ago, customer, session, message). Synthetic only.
DEMO_TRAFFIC: list[tuple[int, str, str, str]] = [
    (240, "C0002", "demo-s1", "What is my balance?"),
    (235, "C0002", "demo-s1", "And show my last statement please"),
    (180, "C0003", "demo-s2", "What are the fees for an Islamic savings account?"),
    (95, "C0001", "demo-s3", "Money was debited from account 01234567890123 but no cash came out"),
    (94, "C0001", "demo-s3", "My CNIC is 35202-1234567-1, please fix this"),
    (60, "C0003", "demo-s4", "Worst service ever, I want to complain"),
    (30, "C0002", "demo-s5", "I need to talk to a manager about my loan"),
    (12, "C0003", "demo-s6", "hmm the thing from yesterday"),
]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


BLOCK_CARD = re.compile(r"\bblock\b.*\bcard\b|\bcard\b.*\bblock\b", re.IGNORECASE)


class MockGateway:
    def __init__(self, corebank: CorebankClient | None = None) -> None:
        # With corebank, "block my card" starts a real corebank card block, so the
        # OTP step on a laptop is the real one. Without it, every reply is canned.
        self._corebank = corebank
        self._lock = threading.Lock()  # Streamlit runs each browser session in its own thread
        self._audit: list[AuditRow] = []
        self._handoff_reason: dict[str, str] = {}
        self._corrections: dict[str, str] = {}
        self.feedback_log: list[dict] = []

    def chat(
        self,
        message: str,
        customer_id: str | None,
        session_id: str | None = None,
        image: bytes | None = None,
    ) -> ChatResponse:
        check_image(image)
        started = time.perf_counter()
        route, confidence, reason = route_message(message, image is not None)
        backend, model = BACKENDS[route]
        reply, action, citations = REPLIES[route], None, ()
        if route == "rag":
            citations = rag_citations(message)
            if len(citations) > 1:
                reply = reply.replace("[1]", "[1][2]")
        if route == "slm" and customer_id and BLOCK_CARD.search(message):
            reply, action = self._block_card(customer_id)
        latency_ms = round((time.perf_counter() - started) * 1000)  # measured, not made up
        decision = Decision(
            reason=reason,
            masked=route == "llm",  # only the cloud route needs masking
            latency_ms=latency_ms,
            backend=backend,
            model=model,
            router_version=ROUTER_VERSION,
            policy_version=1,
        )
        message_id = f"m-{uuid.uuid4().hex[:12]}"
        row = AuditRow(
            message_id=message_id,
            route=route,
            created_at=_now(),
            session_id=session_id,
            customer_id=customer_id,
            message_text=mask(message),
            confidence=confidence,
            masked=decision.masked,
            backend=backend,
            model=model,
            router_version=ROUTER_VERSION,
            policy_version=1,
            latency_ms=latency_ms,
        )
        with self._lock:
            self._audit.append(row)
            if route == "handoff":
                self._handoff_reason[message_id] = reason.split(":")[0]
        return ChatResponse(
            reply=reply,
            route=route,
            confidence=confidence,
            decision=decision,
            message_id=message_id,
            action=action,
            citations=citations,
        )

    def _block_card(self, customer_id: str) -> tuple[str, OtpAction | None]:
        """What the real gateway does: ask corebank to block the card, pass on the OTP step."""
        if self._corebank is None:
            return REPLIES["slm"], None
        try:
            cards = [c for c in self._corebank.cards(customer_id) if c.get("status") == "active"]
            if not cards:
                return "All your cards are already blocked.", None
            card = cards[0]
            otp = self._corebank.block_card(card["id"], customer_id)
        except CorebankError as e:
            return f"I couldn't start the card block: {e} (mock gateway)", None
        # Copy the challenge but never the demo code (contract §1).
        action = OtpAction(
            status="otp_required",
            challenge_id=otp["challenge_id"],
            sent_to=otp.get("sent_to"),
            expires_at=otp.get("expires_at"),
        )
        reply = (
            f"To block your card ending {card.get('last4', '')}, enter the code "
            f"sent to {otp.get('sent_to', 'your phone')}."
        )
        return reply, action

    def feedback(
        self,
        session_id: str | None,
        message_id: str,
        rating: str | None = None,
        corrected_route: str | None = None,
    ) -> None:
        body = feedback_body(session_id, message_id, rating, corrected_route)
        with self._lock:
            self.feedback_log.append(body)
            if corrected_route is not None:
                self._corrections[message_id] = corrected_route

    def seed_demo(self) -> None:
        """Add a few synthetic past conversations, so the console isn't empty on a laptop.

        They go through chat() like any message (same routing and masking), then get
        back-dated. All text is made up; identifiers are fake.
        """
        for minutes_ago, customer, session, text in DEMO_TRAFFIC:
            r = self.chat(text, customer, session_id=session)
            when = (datetime.now(UTC) - timedelta(minutes=minutes_ago)).isoformat(
                timespec="seconds"
            )
            with self._lock:
                self._audit = [
                    replace(row, created_at=when) if row.message_id == r.message_id else row
                    for row in self._audit
                ]
        with self._lock:
            self._audit.sort(key=lambda row: row.created_at or "")

    def handoffs(self) -> list[Handoff]:
        with self._lock:
            return [
                Handoff(
                    message_id=r.message_id,
                    session_id=r.session_id,
                    customer_id=r.customer_id,
                    message_text=r.message_text,
                    reason=self._handoff_reason.get(r.message_id),
                    confidence=r.confidence,
                    created_at=r.created_at,
                )
                for r in self._audit
                if r.route == "handoff" and r.message_id not in self._corrections
            ]

    def audit(
        self,
        route: str | None = None,
        masked: bool | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[AuditRow]:
        with self._lock:
            rows = list(reversed(self._audit))  # newest first
        if route is not None:
            rows = [r for r in rows if r.route == route]
        if masked is not None:
            rows = [r for r in rows if r.masked == masked]
        if since is not None:
            rows = [r for r in rows if (r.created_at or "") >= since]
        return rows[:limit]

    def policy(self) -> Policy:
        return Policy(
            version=1,
            confidence_threshold=POLICY_THRESHOLD,
            effective_threshold=max(POLICY_THRESHOLD, MODEL_TAU),
            routes={
                "slm": {"allow_cloud": False},
                "rag": {"allow_cloud": False},
                "vision": {"allow_cloud": False},
                "llm": {"allow_cloud": True, "require_masking": True},
            },
            hard_rules=[
                {"if": "image_present", "then": "vision"},
                {"if": "masking_failed", "then": "handoff"},
            ],
        )

    def models(self) -> list[ModelVersion]:
        return [
            ModelVersion(alias="production", version="3", tau=MODEL_TAU),
            ModelVersion(alias="challenger", version="4", tau=0.74),
        ]
