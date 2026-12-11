from __future__ import annotations

import logging
import os
import time

from app.policy import Policy
from app.schemas import ChatRequest, ChatResponse

log = logging.getLogger(__name__)


def _load_router():
    """The trained router, or the keyword stub when no model is available.

    CI, laptops and the red-team suite have no trained model and no
    scikit-learn, and a registry outage must not take the gateway down, so a
    failure to load falls back to the stub instead of raising.
    """
    from router.stub import predict as stub

    if os.getenv("ROUTER_STUB") == "1":
        return stub
    try:
        from router import predict as trained

        trained("warmup")  # load the model now, not on the first customer message
        return trained
    except Exception as exc:  # noqa: BLE001 - any load failure must fall back
        log.warning("router model unavailable (%s); using the keyword stub", exc)
        return stub


router_predict = _load_router()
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
