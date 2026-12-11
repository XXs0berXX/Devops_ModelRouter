"""Fake ModelRoute traffic for building the Grafana dashboard on a laptop.

Emits the gateway's metric names (docs/contracts.md §5, plus the proposed §5 additions
and §7.6 router metrics) with made-up but realistic numbers, so every panel has data
before the real gateway does. LAPTOP ONLY: never run it on the VM, where its numbers
would mix with real traffic.

    python exporter.py            # serves http://localhost:9200/metrics
    FAKE_RPS=10 python exporter.py
    FAKE_INCIDENT=errors python exporter.py   # make an alert fire (see INCIDENTS)
"""

from __future__ import annotations

import os
import random
import time

from prometheus_client import Counter, Gauge, Histogram, start_http_server

# Effective threshold = max(policy 0.70, model tau 0.76), contract §7.5.
TAU = 0.76

# Share of messages per route, and typical latency (seconds) per route.
ROUTES = {"slm": 0.42, "rag": 0.24, "llm": 0.18, "vision": 0.05, "handoff": 0.11}
LATENCY = {"slm": 0.45, "rag": 1.2, "llm": 1.9, "vision": 2.6, "handoff": 0.08}
OUTCOMES = {"ok": 0.965, "error": 0.02, "blocked": 0.015}
PII = {"CNIC": 0.35, "PHONE": 0.25, "ACCOUNT": 0.3, "EMAIL": 0.1}
PROVIDERS = {"groq": 0.85, "gemini": 0.15}
HANDOFF_REASONS = {"customer_request": 0.5, "low_confidence": 0.35, "complaint": 0.15}

# FAKE_INCIDENT makes one alert in monitoring/prometheus/alerts.yml fire, for demos.
INCIDENTS = {
    "": "normal traffic",
    "errors": "15% of messages fail (ErrorSpike)",
    "cloud_down": "every cloud LLM call fails (CloudDown)",
    "leak": "the leak check blocks a cloud call every few seconds (LeakBlocked)",
}

REQUESTS = Counter("modelroute_requests_total", "Routed messages", ["route", "outcome"])
LATENCY_S = Histogram(
    "modelroute_latency_seconds",
    "End-to-end latency per route",
    ["route"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10),
)
PII_MASKED = Counter("modelroute_pii_entities_masked_total", "PII entities masked", ["entity_type"])
CLOUD = Counter("modelroute_cloud_calls_total", "Calls to the cloud LLM", ["provider", "outcome"])
LEAK_BLOCKED = Counter("modelroute_leak_blocked_total", "Cloud calls stopped by the leak check")
HANDOFFS = Counter("modelroute_handoffs_total", "Messages handed to a person", ["reason"])
FEEDBACK = Counter("modelroute_feedback_total", "Customer ratings", ["rating"])
TOKENS = Counter("modelroute_llm_tokens_total", "Cloud LLM tokens", ["provider", "direction"])

CONFIDENCE = Histogram(
    "modelroute_router_confidence",
    "Router top probability",
    ["route"],
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.76, 0.8, 0.85, 0.9, 0.95, 1.0),
)
BELOW = Counter(
    "modelroute_router_below_threshold_total", "Messages under the threshold", ["route"]
)
MODEL_INFO = Gauge(
    "modelroute_router_model_info", "Loaded router models", ["alias", "version", "tau"]
)
ACCURACY = Gauge("modelroute_router_online_accuracy", "Accuracy on agent-reviewed messages")


def pick(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def one_message(rng: random.Random, incident: str = "") -> None:
    """Record the metrics the gateway would record for one customer message."""
    route = pick(rng, ROUTES)
    # The router's confidence: mostly high, low for messages it hands off.
    conf = rng.betavariate(2, 3) * 0.9 if route == "handoff" else rng.betavariate(12, 1.6)
    text_route = route if route in ("slm", "rag", "llm", "handoff") else None
    if text_route:  # photos are routed by a hard rule, not by the text model
        CONFIDENCE.labels(text_route).observe(conf)
        if conf < TAU:
            BELOW.labels(text_route).inc()

    outcome = pick(rng, OUTCOMES)
    if incident == "errors" and rng.random() < 0.15:
        outcome = "error"
    REQUESTS.labels(route, outcome).inc()
    LATENCY_S.labels(route).observe(rng.lognormvariate(0, 0.35) * LATENCY[route])

    if route == "handoff":
        reason = "low_confidence" if conf < TAU else pick(rng, HANDOFF_REASONS)
        HANDOFFS.labels(reason).inc()
    if route == "llm":
        for _ in range(rng.choice((0, 1, 1, 2, 3))):
            PII_MASKED.labels(pick(rng, PII)).inc()
        provider = pick(rng, PROVIDERS)
        leak_rate = 0.3 if incident == "leak" else 0.004
        if rng.random() < leak_rate:  # the leak check stops it before it leaves the bank
            LEAK_BLOCKED.inc()
        else:
            ok = outcome != "error" and incident != "cloud_down"
            CLOUD.labels(provider, "ok" if ok else "error").inc()
            if ok:
                TOKENS.labels(provider, "in").inc(rng.randint(180, 650))
                TOKENS.labels(provider, "out").inc(rng.randint(60, 320))
    if rng.random() < 0.18:  # some customers rate the reply
        FEEDBACK.labels("up" if rng.random() < 0.83 else "down").inc()


def main() -> None:
    port = int(os.environ.get("FAKE_PORT", "9200"))
    rps = float(os.environ.get("FAKE_RPS", "3"))
    rng = random.Random(os.environ.get("FAKE_SEED"))  # noqa: S311  fake data, not security
    incident = os.environ.get("FAKE_INCIDENT", "")
    if incident not in INCIDENTS:
        raise SystemExit(f"FAKE_INCIDENT must be one of {sorted(INCIDENTS)}")

    MODEL_INFO.labels("production", "3", str(TAU)).set(1)
    MODEL_INFO.labels("challenger", "4", "0.78").set(1)
    accuracy = 0.91

    start_http_server(port)
    print(f"fake traffic on :{port}/metrics, {rps} messages/s, {INCIDENTS[incident]}", flush=True)
    while True:
        # Poisson arrivals: a random number of messages each second.
        for _ in range(sum(rng.random() < rps / 10 for _ in range(10))):
            one_message(rng, incident)
        accuracy = min(0.98, max(0.8, accuracy + rng.uniform(-0.004, 0.004)))
        ACCURACY.set(round(accuracy, 3))
        time.sleep(1)


if __name__ == "__main__":
    main()
