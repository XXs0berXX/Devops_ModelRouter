"""One request, end to end: route it, apply the policy, call a backend."""

from __future__ import annotations

import base64
import logging
import os
import time

from fastapi import HTTPException

from app.dispatch import dispatch
from app.masking import MaskingFailed, mask, unmask
from app.policy import Policy
from app.schemas import ChatRequest, ChatResponse

log = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 4 * 1024 * 1024


def _load_router():
    """Rejaa's trained model, or her keyword stub when no model is reachable.

    ROUTER_STUB=1 forces the stub. Otherwise the trained model is tried once at
    import; if it cannot be loaded (no ml/models/router on this machine, MLflow
    unreachable, joblib not installed) the gateway serves on the stub instead of
    failing every request.
    """
    from router.stub import predict as stub

    if os.getenv("ROUTER_STUB") == "1":
        return stub
    try:
        from router import predict as trained

        trained("warmup")
        return trained
    except Exception as exc:  # noqa: BLE001
        log.warning("router model unavailable (%s); using the keyword stub", exc)
        return stub


router_predict = _load_router()
policy = Policy()


def _model_tau() -> float | None:
    """Rejaa's own threshold τ, or None on the stub / with no model on this machine."""
    try:
        from router import get_router

        return get_router().tau
    except Exception:  # noqa: BLE001
        return None


model_tau = _model_tau()


def _decode_image(req: ChatRequest) -> bytes | None:
    """The frontend sends the photo base64-encoded; the backend wants raw bytes."""
    if not req.image_b64:
        return None
    try:
        raw = base64.b64decode(req.image_b64, validate=True)
    except Exception:
        raise HTTPException(400, "image_b64 is not valid base64") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image larger than 4 MB")
    return raw


async def handle(req: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    image = _decode_image(req)

    prediction = router_predict(req.message).to_dict()
    decision = policy.decide(req, prediction, model_tau=model_tau)

    resp = None
    mapping: dict[str, str] = {}
    if decision.route != "handoff":
        # Hard rule 3 (policies/policy.yaml): a route that may leave the bank is
        # masked first, and masking that cannot be proved complete goes to a human.
        outbound = req.message
        if policy.requires_masking(decision.route):
            try:
                result = mask(req.message)
            except MaskingFailed as exc:
                log.error("masking failed, handing off: %s", exc)
                decision.route = "handoff"
                decision.reason = "masking_failed"
            else:
                outbound = result.text
                mapping = result.mapping
                decision.masked = result.masked
                decision.pii_entities = result.entities

    if decision.route != "handoff":
        context = {"task": "complaint"} if decision.route == "llm" else {}
        resp, used = await dispatch(
            decision.route,
            outbound,
            customer_id=req.customer_id,
            image=image,
            context=context,
        )
        if used != decision.route:  # a fallback happened
            decision.reason = f"fallback:{decision.route}->{used}"
            decision.route = used
            if not policy.requires_masking(used):
                # Fell back to an on-prem route: it can have the real text, and the
                # tokens must not survive into the reply.
                mapping = {}
                decision.masked = False

    if resp is None:
        reply, action, citations = "Let me connect you to an agent.", None, []
        decision.route = "handoff"
    else:
        reply, action, citations = resp.text, resp.action, resp.citations
        decision.backend = decision.route
        decision.model = resp.model
        if resp.reason:
            decision.reason = resp.reason  # e.g. "intent=card_block"
        if mapping:
            reply = unmask(reply, mapping)  # on-prem, after the cloud has answered

    decision.latency_ms = int((time.perf_counter() - started) * 1000)
    return ChatResponse(
        reply=reply,
        route=decision.route,
        confidence=decision.confidence,
        decision=decision,
        action=action,
        citations=citations,
    )
