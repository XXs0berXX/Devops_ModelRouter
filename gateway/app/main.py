"""PLACEHOLDER gateway (platform stub).

This only exists so the Docker/Compose/CI/CD pipeline has a real image to build,
scan, deploy and smoke test before the real gateway lands. Zarmeen replaces this
package with the actual gateway (policy, masking, router, backends, audit).
Keep these to stay compatible with deploy and CI:
  - listen on port 8000
  - GET /health returns 200 with JSON {"status": "ok", ...}
  - GET /metrics in Prometheus format
"""

from __future__ import annotations

import os
import re

import httpx
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from pydantic import BaseModel

VERSION = os.getenv("APP_VERSION", "dev")
COREBANK_URL = os.getenv("COREBANK_URL", "http://corebank:8100")
COREBANK_API_KEY = os.getenv("COREBANK_API_KEY", "")

app = FastAPI(title="ModelRoute gateway (placeholder)", version=VERSION)
ROUTED = Counter("modelroute_requests_total", "Routed messages", ["route"])

# Stub router from the plan: keyword rules with the same output shape as router.predict().
RULES = [
    ("handoff", r"\b(human|agent|real person|manager)\b"),
    ("llm", r"\b(complain|complaint|debited|fraud|no cash|angry|worst)\b"),
    ("rag", r"\b(fee|charges?|profit rate|islamic|terms|schedule)\b"),
    ("slm", r"\b(balance|block|card|transfer|statement|account)\b"),
]


class ChatRequest(BaseModel):
    message: str
    customer_id: str | None = None
    has_image: bool = False


def route(message: str, has_image: bool) -> tuple[str, float]:
    if has_image:
        return "vision", 1.0
    text = message.lower()
    for name, pattern in RULES:
        if re.search(pattern, text):
            return name, 0.9
    return "handoff", 0.3


@app.get("/health")
def health() -> dict:
    corebank = "unknown"
    try:
        r = httpx.get(f"{COREBANK_URL}/health", timeout=2)
        corebank = "ok" if r.status_code == 200 else f"http {r.status_code}"
    except httpx.HTTPError:
        corebank = "unreachable"
    return {"status": "ok", "version": VERSION, "placeholder": True, "corebank": corebank}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/route/explain")
def explain(req: ChatRequest) -> dict:
    name, confidence = route(req.message, req.has_image)
    return {"route": name, "confidence": confidence, "reason": "keyword stub"}


@app.post("/v1/chat")
def chat(req: ChatRequest) -> dict:
    name, confidence = route(req.message, req.has_image)
    ROUTED.labels(name).inc()
    reply = f"[stub] This message would go to the {name.upper()} route."
    if name == "slm" and "balance" in req.message.lower() and req.customer_id:
        try:
            headers = {"X-API-Key": COREBANK_API_KEY, "X-Customer-Id": req.customer_id}
            accs = httpx.get(
                f"{COREBANK_URL}/v1/customers/{req.customer_id}/accounts",
                headers=headers,
                timeout=3,
            ).json()
            if accs:
                reply = f"Your {accs[0]['type']} account balance is PKR {accs[0]['balance']:,.2f}."
        except (httpx.HTTPError, KeyError, ValueError):
            pass
    return {"route": name, "confidence": confidence, "reply": reply}
