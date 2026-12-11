from __future__ import annotations

import logging
import os
from datetime import datetime
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from app.pipeline import handle, model_tau, policy, router_predict
from app.schemas import ChatRequest, ChatResponse, FeedbackRequest
from app.store import Store, get_store, safe_text

VERSION = os.getenv("APP_VERSION", "dev")
COREBANK_URL = os.getenv("COREBANK_URL", "http://corebank:8100")

app = FastAPI(title="ModelRoute gateway", version=VERSION)
ROUTED = Counter("modelroute_requests_total", "Routed messages", ["route"])
FEEDBACK = Counter("modelroute_feedback_total", "Customer ratings stored", ["rating"])
AUDIT_ERRORS = Counter(
    "modelroute_audit_write_errors_total", "Chat messages the audit log failed to store"
)
log = logging.getLogger(__name__)


def route(message: str, has_image: bool) -> tuple[str, float]:
    """Kept because the deploy contract test imports it."""
    if has_image:
        return "vision", 1.0
    p = router_predict(message)
    return p.route, p.confidence


@app.get("/health")
def health() -> dict:
    corebank = "unknown"
    try:
        r = httpx.get(f"{COREBANK_URL}/health", timeout=2)
        corebank = "ok" if r.status_code == 200 else f"http {r.status_code}"
    except httpx.HTTPError:
        corebank = "unreachable"
    return {
        "status": "ok",
        "version": VERSION,
        "corebank": corebank,
        "policy_version": policy.version,
    }


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/route/explain")
def explain(req: ChatRequest) -> dict:
    """Routing + policy, no model call. The debug and demo endpoint."""
    prediction = router_predict(req.message).to_dict()
    return policy.decide(req, prediction, model_tau=model_tau).model_dump()


@app.post("/v1/chat")
async def chat(req: ChatRequest):
    resp = await handle(req)
    resp.message_id = f"m-{uuid4().hex}"
    ROUTED.labels(resp.route).inc()
    await run_in_threadpool(_audit, req, resp)
    return resp


def _audit(req: ChatRequest, resp: ChatResponse) -> None:
    """Write the message's audit_log row. A database problem is logged and counted,
    never passed on to the customer."""
    store = get_store()
    if store is None:
        return
    d = resp.decision
    try:
        store.record(
            {
                "message_id": resp.message_id,
                "session_id": req.session_id,
                "customer_id": req.customer_id,
                "message_text": safe_text(req.message),
                "route": resp.route,
                "confidence": resp.confidence,
                "reason": d.reason,
                "masked": d.masked,
                "backend": d.backend,
                "model": d.model,
                "router_version": d.router_version,
                "policy_version": d.policy_version,
                "latency_ms": d.latency_ms,
            }
        )
    except Exception:  # noqa: BLE001 - the reply must still reach the customer
        AUDIT_ERRORS.inc()
        log.exception("audit_log write failed for %s", resp.message_id)


# ------------------------------------------------- console (agent and admin pages)
def _store() -> Store:
    store = get_store()
    if store is None:
        raise HTTPException(503, "audit store not configured (DATABASE_URL is not set)")
    return store


@app.post("/v1/feedback")
def feedback(body: FeedbackRequest) -> dict:
    store = _store()
    # 422, not 404: the frontend reads 404 as "this endpoint does not exist yet".
    if not store.exists(body.message_id):
        raise HTTPException(422, f"unknown message_id {body.message_id}")
    store.add_feedback(body.message_id, body.session_id, body.rating, body.corrected_route)
    if body.rating:
        FEEDBACK.labels(body.rating).inc()
    return {"status": "stored"}


@app.get("/v1/handoffs")
def handoffs(status: str = "open") -> list[dict]:
    if status != "open":
        raise HTTPException(422, "only status=open is supported")
    return _store().open_handoffs()


@app.get("/v1/audit")
def audit(
    route: str | None = None,
    masked: bool | None = None,
    since: datetime | None = None,
    limit: int = Query(100, ge=1, le=1000),
) -> list[dict]:
    return _store().audit(route=route, masked=masked, since=since, limit=limit)
