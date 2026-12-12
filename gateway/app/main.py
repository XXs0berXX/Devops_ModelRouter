from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, model_validator

from app import audit, metrics
from app.pipeline import handle, model_tau, policy, router_predict
from app.schemas import ChatRequest

VERSION = os.getenv("APP_VERSION", "dev")
COREBANK_URL = os.getenv("COREBANK_URL", "http://corebank:8100")
# The last N reviewed messages online accuracy is measured on: ml/params.yaml detect.window.
ONLINE_ACCURACY_WINDOW = int(os.getenv("ONLINE_ACCURACY_WINDOW", "200"))

log = logging.getLogger("gateway")


def route(message: str, has_image: bool) -> tuple[str, float]:
    """Kept because the deploy contract test imports it."""
    if has_image:
        return "vision", 1.0
    p = router_predict(message)
    return p.route, p.confidence


def loaded_models() -> list[dict]:
    """One entry per loaded router alias (contracts §1, /v1/models and §7.6).

    With the keyword stub, or a local model folder, there is no MLflow alias to
    report, so this is empty rather than invented.
    """
    try:
        from router import get_router

        router = get_router()
    except Exception:  # noqa: BLE001
        return []
    version = str(getattr(router, "version", "") or "")
    if ":" not in version:  # local folder, not a registry alias
        return []
    return [{"alias": "production", "version": version.split(":v")[-1], "tau": router.tau}]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Apply the audit schema and publish the loaded model aliases, once, at boot."""
    audit.init()
    metrics.set_model_info(loaded_models())
    await refresh_online_accuracy()  # from stored feedback, so a restart keeps it
    yield


app = FastAPI(title="ModelRoute gateway", version=VERSION, lifespan=lifespan)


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
def metrics_endpoint() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/route/explain")
def explain(req: ChatRequest) -> dict:
    """Routing + policy, no model call. The debug and demo endpoint."""
    prediction = router_predict(req.message).to_dict()
    return policy.decide(req, prediction, model_tau=model_tau).model_dump()


@app.post("/v1/chat")
async def chat(req: ChatRequest):
    return await handle(req)


# --------------------------------------------------------------------- feedback
class FeedbackRequest(BaseModel):
    message_id: str
    session_id: str | None = None
    rating: Literal["up", "down"] | None = None
    # Agents may correct to any text route. Not vision: photos are routed by the
    # hard rule, not the text model, so vision is not a label the router can learn.
    corrected_route: Literal["slm", "rag", "llm", "handoff"] | None = None

    @model_validator(mode="after")
    def at_least_one(self):
        if self.rating is None and self.corrected_route is None:
            raise ValueError("send at least one of rating and corrected_route")
        return self


@app.post("/v1/feedback", status_code=204)
async def feedback(req: FeedbackRequest) -> Response:
    """Customers send a rating; agents send a corrected_route (contracts §7.2)."""
    await audit.record(
        audit.FeedbackEntry(
            message_id=req.message_id,
            session_id=req.session_id,
            rating=req.rating,
            corrected_route=req.corrected_route,
        )
    )
    metrics.observe_feedback(req.rating)
    await refresh_online_accuracy()  # feedback is the only thing that changes it
    return Response(status_code=204)


# The newest reviewed messages, the rows ml/detect.py's online accuracy counts: an agent
# correction, or a thumbs up. metrics.online_accuracy applies the rule.
ONLINE_ACCURACY_SQL = """
    SELECT a.route, f.corrected_route, f.rating
    FROM feedback f
    JOIN audit_log a ON a.message_id = f.message_id
    WHERE f.corrected_route IS NOT NULL OR f.rating = 'up'
    ORDER BY f.created_at DESC
    LIMIT %(limit)s
"""


async def refresh_online_accuracy() -> None:
    """Recompute the online-accuracy gauge. Never fails the request that called it."""
    try:
        rows = await audit.query(ONLINE_ACCURACY_SQL, {"limit": ONLINE_ACCURACY_WINDOW})
        metrics.set_online_accuracy(metrics.online_accuracy(rows), ONLINE_ACCURACY_WINDOW)
    except Exception as exc:  # noqa: BLE001
        log.warning("online accuracy refresh failed: %s", exc)


# ------------------------------------------------------- console (admin) reads
HANDOFF_SQL = """
    SELECT a.message_id, a.session_id, a.customer_id, a.message_text, a.reason,
           a.confidence, a.created_at
    FROM audit_log a
    LEFT JOIN feedback f
      ON f.message_id = a.message_id AND f.corrected_route IS NOT NULL
    WHERE a.route = 'handoff' AND f.message_id IS NULL
    ORDER BY a.created_at ASC
    LIMIT 200
"""

AUDIT_SQL = """
    SELECT message_id, session_id, customer_id, message_text, route, confidence,
           masked, backend, model, router_version, policy_version, latency_ms,
           created_at
    FROM audit_log
    -- The casts are required, not decoration: Postgres cannot infer the type of a
    -- bare parameter in "$1 IS NULL" and rejects the whole statement without them.
    WHERE (%(route)s::text IS NULL OR route = %(route)s::text)
      AND (%(masked)s::boolean IS NULL OR masked = %(masked)s::boolean)
      AND (%(since)s::timestamptz IS NULL OR created_at > %(since)s::timestamptz)
    ORDER BY created_at DESC
    LIMIT %(limit)s
"""


def _iso(rows: list[dict]) -> list[dict]:
    """created_at comes back as a datetime; the frontend reads ISO strings."""
    for row in rows:
        created = row.get("created_at")
        if created is not None and hasattr(created, "isoformat"):
            row["created_at"] = created.isoformat()
    return rows


@app.get("/v1/handoffs")
async def handoffs(status: str = "open") -> list[dict]:
    """Messages waiting for an agent: routed to handoff, not yet corrected.

    There is no resolve endpoint. An agent resolves one by POSTing /v1/feedback with
    a corrected_route, and the LEFT JOIN above then drops it out of this queue - so
    the agent's click is also the router's training signal, with no second write.
    """
    if status != "open":
        raise HTTPException(400, "only status=open is supported")
    return _iso(await audit.query(HANDOFF_SQL))


@app.get("/v1/audit")
async def audit_rows(
    route: str | None = None,
    masked: bool | None = None,
    since: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
) -> list[dict]:
    """audit_log rows, newest first. Text is always the masked text, never raw."""
    return _iso(
        await audit.query(
            AUDIT_SQL, {"route": route, "masked": masked, "since": since, "limit": limit}
        )
    )


@app.get("/v1/policy")
def current_policy() -> dict:
    """The loaded policy file plus the threshold actually in force (§7.5)."""
    data = policy.as_dict()
    data["effective_threshold"] = policy.effective_threshold(model_tau)
    return data


@app.get("/v1/models")
def models() -> list[dict]:
    return loaded_models()
