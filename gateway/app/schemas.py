from __future__ import annotations

from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str
    customer_id: str | None = None
    has_image: bool = False


class Decision(BaseModel):
    route: str
    confidence: float
    reason: str
    masked: bool = False
    latency_ms: int = 0
    policy_version: int = 0
    router_version: str = "stub"


class ChatResponse(BaseModel):
    reply: str
    route: str
    confidence: float
    decision: Decision
