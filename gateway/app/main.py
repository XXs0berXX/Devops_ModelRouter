from __future__ import annotations

import os

import httpx
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from app.pipeline import handle, model_tau, policy, router_predict
from app.schemas import ChatRequest

VERSION = os.getenv("APP_VERSION", "dev")
COREBANK_URL = os.getenv("COREBANK_URL", "http://corebank:8100")

app = FastAPI(title="ModelRoute gateway", version=VERSION)
ROUTED = Counter("modelroute_requests_total", "Routed messages", ["route"])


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
    ROUTED.labels(resp.route).inc()
    return resp
