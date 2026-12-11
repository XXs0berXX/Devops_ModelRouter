from __future__ import annotations

import time

from app.policy import Policy
from app.schemas import ChatRequest, ChatResponse
from router import predict as router_predict

policy = Policy()


def _placeholder_reply(route: str) -> str:
    """Temporary. Step 2 replaces this with Ali Hamza's real backends."""
    return f"[stub] This message would go to the {route.upper()} route."


async def handle(req: ChatRequest) -> ChatResponse:
    started = time.perf_counter()

    prediction = router_predict(req.message).to_dict()
    decision = policy.decide(req, prediction)

    if decision.route == "handoff":
        reply = "Let me connect you to an agent."
    else:
        reply = _placeholder_reply(decision.route)

    decision.latency_ms = int((time.perf_counter() - started) * 1000)
    return ChatResponse(
        reply=reply, route=decision.route, confidence=decision.confidence, decision=decision
    )
