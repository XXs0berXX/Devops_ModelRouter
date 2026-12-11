"""The backend contract (docs/contracts.md §3)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class BackendRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    message: str = Field(description="Masked text on the llm route, raw text otherwise")
    customer_id: str | None = None
    image: bytes | None = Field(default=None, description="Decoded JPEG/PNG bytes (vision)")
    context: dict[str, Any] = Field(default_factory=dict)


class BackendResponse(BaseModel):
    text: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    # Additive to the contract (optional, default None/{}):
    # action  - set when corebank answered 202 otp_required. Same shape as the
    #           ChatResponse.action in contracts §1: status, challenge_id, sent_to,
    #           expires_at. demo_code is NEVER included.
    # data    - structured output for the gateway/audit, e.g. the vision fields or the
    #           llm triage JSON. Never shown to the customer as-is.
    # reason  - short machine reason for decision.reason, e.g. "intent=card_block".
    action: dict[str, Any] | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class BackendError(RuntimeError):
    """A backend could not produce an answer (model down, timeout, bad output).

    The gateway catches this and applies its fallback (cloud down -> SLM or handoff).
    """


@runtime_checkable
class Backend(Protocol):
    name: str

    async def generate(self, request: BackendRequest) -> BackendResponse: ...
