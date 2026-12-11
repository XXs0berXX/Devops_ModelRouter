"""The gateway's JSON shapes, as dataclasses (docs/contracts.md §1).

Parsing is lenient on purpose: a field the gateway doesn't send yet becomes None,
and unknown fields are ignored. So today's placeholder reply ({reply, route,
confidence}) parses as well as the full contract reply.

The gateway endpoints the live placeholder doesn't have yet (handoffs, audit, models,
policy) are in the contract since PR #9; MockGateway serves them on a laptop.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, TypeVar

Route = Literal["slm", "rag", "llm", "vision", "handoff"]
ROUTES: tuple[str, ...] = ("slm", "rag", "llm", "vision", "handoff")
# An agent may correct a route to any of these. Not vision: photos are routed by the
# hard rule, not by the text model (contract §7.2).
CORRECTABLE_ROUTES: tuple[str, ...] = ("slm", "rag", "llm", "handoff")

T = TypeVar("T")


def _pick(cls: type[T], data: dict[str, Any] | None) -> T:
    """Build a dataclass from the keys it knows; missing keys use the field default."""
    data = data or {}
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class Decision:
    """Why the gateway routed a message the way it did (the "why this route" card)."""

    reason: str | None = None
    masked: bool | None = None
    latency_ms: int | None = None
    backend: str | None = None
    model: str | None = None
    router_version: str | None = None
    policy_version: int | None = None


@dataclass(frozen=True)
class OtpAction:
    """The customer must confirm an action with a code (corebank 202 OTPRequired)."""

    status: str
    challenge_id: str
    sent_to: str | None = None
    expires_at: str | None = None


@dataclass(frozen=True)
class Citation:
    """One bank document a rag reply used. `id` is the [n] marker in the reply text."""

    id: int | None = None
    title: str | None = None
    section: str | None = None
    source: str | None = None
    snippet: str | None = None


def _citations(items: Any) -> tuple[Citation, ...]:
    """Lenient: skip anything that isn't a dict naming a document; ignore extra keys."""
    if not isinstance(items, list):
        return ()
    out = []
    for item in items:
        if isinstance(item, dict) and (item.get("title") or item.get("source")):
            c = _pick(Citation, item)
            try:
                c = replace(c, id=int(c.id)) if c.id is not None else c
            except (TypeError, ValueError):
                c = replace(c, id=None)
            out.append(c)
    return tuple(out)


@dataclass(frozen=True)
class ChatResponse:
    reply: str
    route: str
    confidence: float
    decision: Decision | None = None
    message_id: str | None = None
    action: OtpAction | None = None
    citations: tuple[Citation, ...] = ()

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ChatResponse:
        action = data.get("action")
        return cls(
            reply=str(data["reply"]),
            route=str(data["route"]),
            confidence=float(data["confidence"]),
            decision=_pick(Decision, data["decision"]) if data.get("decision") else None,
            message_id=data.get("message_id"),
            action=_pick(OtpAction, action) if action and action.get("challenge_id") else None,
            citations=_citations(data.get("citations")),
        )


@dataclass(frozen=True)
class Handoff:
    """(GET /v1/handoffs). A message waiting for an agent."""

    message_id: str
    session_id: str | None = None
    customer_id: str | None = None
    message_text: str | None = None
    reason: str | None = None
    confidence: float | None = None
    created_at: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Handoff:
        return _pick(cls, data)


@dataclass(frozen=True)
class AuditRow:
    """(GET /v1/audit). One audit_log row; message_text is always masked."""

    message_id: str
    route: str
    created_at: str | None = None
    session_id: str | None = None
    customer_id: str | None = None
    message_text: str | None = None
    confidence: float | None = None
    masked: bool | None = None
    backend: str | None = None
    model: str | None = None
    router_version: str | None = None
    policy_version: int | None = None
    latency_ms: int | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> AuditRow:
        return _pick(cls, data)


@dataclass(frozen=True)
class ModelVersion:
    """(GET /v1/models). One loaded router alias."""

    alias: str
    version: str
    tau: float | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ModelVersion:
        return _pick(cls, data)


@dataclass(frozen=True)
class Policy:
    """(GET /v1/policy). The policy file (contract §4) plus the effective threshold."""

    version: int | None = None
    confidence_threshold: float | None = None
    effective_threshold: float | None = None
    routes: dict[str, Any] = field(default_factory=dict)
    hard_rules: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Policy:
        return _pick(cls, data)
