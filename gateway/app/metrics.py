"""Every metric Ammara's dashboards and alerts read (docs/contracts.md §5 and §7.6).

The names and label values are the contract: her Grafana panels and Prometheus alert
rules are written against these exact strings, so renaming one here breaks her
dashboard silently - the panel just goes empty. If one has to change, change it in
contracts.md in the same PR and tell her.

One change she has to know about: the placeholder emitted
`modelroute_requests_total{route}` with no `outcome` label. It now has one.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ----------------------------------------------------------------- §5, the eight
REQUESTS = Counter(
    "modelroute_requests_total",
    "Messages answered, by route and outcome",
    ["route", "outcome"],  # outcome: ok | error | blocked
)
LATENCY = Histogram(
    "modelroute_latency_seconds",
    "End-to-end time for one message, by route",
    ["route"],
)
PII_MASKED = Counter(
    "modelroute_pii_entities_masked_total",
    "PII values replaced with a token, by entity type",
    ["entity_type"],
)
CLOUD_CALLS = Counter(
    "modelroute_cloud_calls_total",
    "Calls that left the bank, by provider and outcome",
    ["provider", "outcome"],
)
LEAK_BLOCKED = Counter(
    "modelroute_leak_blocked_total",
    "Messages stopped because masking could not be proved complete",
)
HANDOFFS = Counter(
    "modelroute_handoffs_total",
    "Messages given to a human, by reason",
    ["reason"],
)
FEEDBACK = Counter(
    "modelroute_feedback_total",
    "Ratings stored, by rating",
    ["rating"],  # up | down
)
LLM_TOKENS = Counter(
    "modelroute_llm_tokens_total",
    "Tokens in and out of the cloud model",
    ["provider", "direction"],  # direction: in | out
)

# ----------------------------------------------------------- §7.6, the router four
ROUTER_CONFIDENCE = Histogram(
    "modelroute_router_confidence",
    "The router's top probability, by chosen route",
    ["route"],
)
BELOW_THRESHOLD = Counter(
    "modelroute_router_below_threshold_total",
    "Messages under the effective threshold, by the route the router wanted",
    ["route"],
)
MODEL_INFO = Gauge(
    "modelroute_router_model_info",
    "1 per loaded router alias",
    ["alias", "version", "tau"],
)
ONLINE_ACCURACY = Gauge(
    "modelroute_router_online_accuracy",
    "Agreement with agent review over the last 200 reviewed messages",
)

# Which provider a cloud call went to. The LLM backend decides this from
# LLM_PROVIDER / the keys present; the gateway reads it off the model name.
PROVIDERS = ("groq", "gemini")


def _provider_of(model: str | None) -> str:
    if not model:
        return "unknown"
    name = model.lower()
    if "gemini" in name:
        return "gemini"
    if "llama" in name or "groq" in name:
        return "groq"
    return "unknown"


def observe_routing(prediction: dict, decision, effective_threshold: float) -> None:
    """Called once the route is decided, before any model runs."""
    confidence = float(prediction.get("confidence") or 0.0)
    wanted = str(prediction.get("route") or "unknown")
    ROUTER_CONFIDENCE.labels(decision.route).observe(confidence)
    if confidence < effective_threshold:
        BELOW_THRESHOLD.labels(wanted).inc()


def observe_answer(
    decision,
    resp,
    stored_entities: dict[str, int] | None = None,
    backend_failed: bool = False,
) -> None:
    """Called once the answer exists, or once we have given up on one.

    `outcome` is the label Ammara's error-spike alert fires on, so what counts as an
    error matters: a handoff the policy chose on purpose (low confidence, or the
    router picking handoff) is the system working, and is `ok`. Only a backend that
    failed with nowhere left to fall back to is `error`, and masking that could not
    be proved is `blocked`.
    """
    LATENCY.labels(decision.route).observe(max(decision.latency_ms, 0) / 1000)

    for entity_type, count in (decision.pii_entities or stored_entities or {}).items():
        PII_MASKED.labels(entity_type).inc(count)

    if decision.reason == "masking_failed":
        LEAK_BLOCKED.inc()
        REQUESTS.labels(decision.route, "blocked").inc()
        HANDOFFS.labels("masking_failed").inc()
        return

    if decision.route == "handoff":
        reason = (decision.reason or "unknown").split("<")[0]
        HANDOFFS.labels(reason).inc()

    outcome = "error" if backend_failed else "ok"
    REQUESTS.labels(decision.route, outcome).inc()

    if decision.backend == "llm":
        provider = _provider_of(decision.model)
        CLOUD_CALLS.labels(provider, "ok").inc()
        if resp is not None:
            LLM_TOKENS.labels(provider, "in").inc(getattr(resp, "tokens_in", 0) or 0)
            LLM_TOKENS.labels(provider, "out").inc(getattr(resp, "tokens_out", 0) or 0)


def observe_cloud_failure(provider: str = "unknown") -> None:
    """A cloud call that raised, so the cloud-down alert can fire on it."""
    CLOUD_CALLS.labels(provider, "error").inc()


def observe_feedback(rating: str | None) -> None:
    if rating in ("up", "down"):
        FEEDBACK.labels(rating).inc()


def set_model_info(aliases: list[dict]) -> None:
    """One series per loaded alias, the same data /v1/models serves."""
    MODEL_INFO.clear()
    for entry in aliases:
        MODEL_INFO.labels(
            str(entry.get("alias", "")),
            str(entry.get("version", "")),
            str(entry.get("tau", "")),
        ).set(1)
