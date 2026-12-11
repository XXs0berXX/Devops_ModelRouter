from __future__ import annotations

from pydantic import BaseModel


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
    message_id: str | None = None  # Step 5 fills this
    action: dict | None = None  # OTP challenge copied from corebank
    citations: list[dict] = []  # RAG sources, for Ammara's source list
