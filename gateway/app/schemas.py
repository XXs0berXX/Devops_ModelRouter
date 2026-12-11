from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator


class ChatRequest(BaseModel):
    message: str
    customer_id: str | None = None
    has_image: bool = False
    session_id: str | None = None  # the frontend sends one UUID per chat
    image_b64: str | None = None  # base64 JPEG/PNG, at most 4 MB decoded


class Decision(BaseModel):
    route: str
    confidence: float
    reason: str
    masked: bool = False
    latency_ms: int = 0
    backend: str | None = None
    model: str | None = None
    policy_version: int = 0
    router_version: str = "stub"
    pii_entities: dict[str, int] = {}  # label -> how many values masked


class ChatResponse(BaseModel):
    reply: str
    route: str
    confidence: float
    decision: Decision
    message_id: str | None = None  # set by /v1/chat; the audit_log key
    action: dict | None = None  # OTP challenge copied from corebank
    citations: list[dict] = []  # RAG sources, for Ammara's source list


class FeedbackRequest(BaseModel):
    """POST /v1/feedback (contracts §1 and §7.2). Customers rate, agents correct."""

    message_id: str
    session_id: str | None = None
    rating: Literal["up", "down"] | None = None
    # Not "vision": photos are routed by the hard rule, not by the text model.
    corrected_route: Literal["slm", "rag", "llm", "handoff"] | None = None

    @model_validator(mode="after")
    def _needs_one(self) -> FeedbackRequest:
        if self.rating is None and self.corrected_route is None:
            raise ValueError("send a rating, a corrected_route, or both")
        return self
