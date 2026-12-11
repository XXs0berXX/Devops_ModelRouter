"""One request, end to end: route it, apply the policy, call a backend."""

from __future__ import annotations

import base64
import logging
import os
import time

from fastapi import HTTPException

from app import audit, metrics
from app.dispatch import dispatch
from app.masking import MaskingFailed, mask, unmask
from app.policy import Policy
from app.schemas import ChatRequest, ChatResponse
from app.shadow import schedule as schedule_shadow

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


def _mask_for_storage(text: str) -> tuple[str, dict[str, int]]:
    """The copy that goes into audit_log: masked for every route, not just the cloud.

    contracts §7.1 is explicit that message_text must be masked. Rejaa's trainer
    masks again, but raw customer text should never be written down in the first
    place. If masking cannot be proved complete we still write the row - an audit
    trail with a redacted message is useful, a missing row is not.
    """
    try:
        result = mask(text)
    except MaskingFailed as exc:
        log.error("masking failed for the stored copy: %s", exc)
        return "<MASKING_FAILED>", {}
    return result.text, result.entities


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
    message_id = audit.new_message_id()
    image = _decode_image(req)

    prediction = router_predict(req.message).to_dict()
    decision = policy.decide(req, prediction, model_tau=model_tau)
    metrics.observe_routing(prediction, decision, policy.effective_threshold(model_tau))
    routed_to = decision.route  # what router + policy decided, before any fallback

    resp = None
    mapping: dict[str, str] = {}
    stored_text: str | None = None
    stored_entities: dict[str, int] = {}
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
                stored_text, stored_entities = result.text, result.entities

    attempted_a_backend = False
    if decision.route != "handoff":
        attempted_a_backend = True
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

    # Masked once if the cloud route already did it, otherwise now, for storage only.
    if stored_text is None:
        stored_text, stored_entities = _mask_for_storage(req.message)

    metrics.observe_answer(
        decision,
        resp,
        stored_entities,
        backend_failed=attempted_a_backend and resp is None,
    )
    await audit.record(
        audit.AuditEntry(
            message_id=message_id,
            route=decision.route,
            session_id=req.session_id,
            customer_id=req.customer_id,
            message_text=stored_text,
            confidence=decision.confidence,
            reason=decision.reason,
            masked=decision.masked,
            backend=decision.backend,
            model=decision.model,
            router_version=decision.router_version,
            policy_version=decision.policy_version,
            latency_ms=decision.latency_ms,
        )
    )
    # Shadow mode (§7.3), in the background. Skipped when the stored route was changed
    # by a backend fallback or failed masking: then audit_log.route says nothing about
    # the router, and promote.py would be comparing infrastructure, not models.
    if decision.route == routed_to:
        schedule_shadow(req, message_id, policy, decision.router_version)

    return ChatResponse(
        reply=reply,
        route=decision.route,
        confidence=decision.confidence,
        decision=decision,
        message_id=message_id,
        action=action,
        citations=citations,
    )
