# ModelRoute contracts

The interfaces every component builds against. Once this is merged, change
anything here only through a PR.

**Route labels, used everywhere, lowercase, no variations:**
`slm`, `rag`, `llm`, `vision`, `handoff`.

## 1. Customer API (gateway — Zarmeen)

### POST /v1/chat
Request:
```json
{ "message": "Please block my debit card", "customer_id": "C0001", "has_image": false }
```
- `message` — the customer's text.
- `customer_id` — synthetic id from the mock bank (`C0001`…), or `null` if not logged in.
- `has_image` — `true` if a photo accompanies the message. How the image bytes
  actually arrive is still open (see §3); agree it with Ammara and Ali Hamza.

Response `200`:
```json
{ "reply": "I have blocked your card ending 4417.",
  "route": "slm",
  "confidence": 0.91,
  "decision": { "reason": "intent=card_block", "masked": false, "latency_ms": 420,
                "backend": "slm", "model": "qwen2.5:3b",
                "router_version": "router-v1", "policy_version": 1 } }
```
`reply`, `route`, `confidence` stay at the top level because `frontend/app.py`
reads them. `decision` is the audit/explanation detail and must appear on every
response. Ammara renders it as the "why this route" card.

### POST /v1/route/explain
Same request body. Runs routing + policy but calls **no** model. Returns the
`decision` object alone — the debug and demo endpoint.

### POST /v1/feedback
```json
{ "session_id": "s-123", "message_id": "m-456", "rating": "up" }
```
`rating` is `"up"` or `"down"`. Low-rated answers become retraining signal.

### GET /health, GET /metrics
Unchanged from the placeholder. `/health` returns `{"status": "ok", ...}` —
deploy and CI depend on it.

## 2. Router (Rejaa)
```python
class RouterModel:
    def predict(self, message: str) -> RouterPrediction: ...
```
`RouterPrediction`:
```json
{ "route": "slm",
  "confidence": 0.91,
  "scores": { "slm": 0.91, "rag": 0.05, "llm": 0.03, "vision": 0.0, "handoff": 0.01 },
  "model_version": "router-v1" }
```
Loads the Production model from MLflow. `scores` carries all five labels.

## 3. Backend adapters (Ali Hamza)
```python
class Backend:
    name: str  # "slm" | "vision" | "rag" | "llm"

    async def generate(self, request: BackendRequest) -> BackendResponse: ...
```
`BackendRequest`:
```json
{ "message": "masked text if this is the llm route, raw otherwise",
  "customer_id": "C0001",
  "image": null,
  "context": {} }
```
`BackendResponse`:
```json
{ "text": "...", "citations": [], "tokens_in": 120, "tokens_out": 45, "model": "qwen2.5:3b" }
```
The `llm` adapter reads the base URL from `LLM_BASE_URL` (OpenAI-compatible),
never a hard-coded host — the red-team test relies on this.

## 4. Policy file (Zarmeen) — policies/policy.yaml
```yaml
version: 1
confidence_threshold: 0.70
routes:
  slm:    { allow_cloud: false }
  rag:    { allow_cloud: false }
  vision: { allow_cloud: false }
  llm:    { allow_cloud: true, require_masking: true }
hard_rules:
  - { if: image_present,  then: vision }
  - { if: masking_failed, then: handoff }
```

## 5. Metrics (names Ammara's dashboards use)
```
modelroute_requests_total{route,outcome}
modelroute_latency_seconds{route}
modelroute_pii_entities_masked_total{entity_type}
modelroute_cloud_calls_total
modelroute_leak_blocked_total
modelroute_handoffs_total{reason}
```
Note: the placeholder currently emits `modelroute_requests_total{route}` with no
`outcome` label. Adding `outcome` is fine — just tell Ammara so her panels match.

## 6. Environment the gateway receives (from docker-compose.yml)
`COREBANK_URL`, `COREBANK_API_KEY`, `OLLAMA_URL`, `CHROMA_URL`, `REDIS_URL`,
`DATABASE_URL`, `MLFLOW_TRACKING_URI`, `POLICY_PATH`, `GROQ_API_KEY`,
`GEMINI_API_KEY`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, `APP_VERSION`.
optional: set LLM_BASE_URL in compose, otherwise defaulted in code

## 7. Router improvement loop — proposed by Rejaa, for Zarmeen to review

**Status: proposal.** Nothing here is agreed until Zarmeen reviews it. This section covers
what the retrain → shadow → promote loop (`ml/`) needs from the gateway. The ML side
already reads exactly these names (`ml/feedback_io.py`, tested against this schema in
`ml/tests/test_feedback_io.py`). If a name changes here, change those queries in the same PR.

### 7.1 Storage (Postgres, `DATABASE_URL`)
Rows are keyed by the gateway's **`message_id`**, the id `/v1/feedback` already sends, so
no separate `request_id` is needed. `session_id` is kept alongside it.

| table | columns |
|---|---|
| `audit_log` | `message_id` (PK), `session_id`, `message_text` (**PII-masked**), `route` (final route), `confidence` (router top probability), `router_version` (= `decision.router_version`), `created_at` |
| `feedback` | `message_id`, `session_id`, `rating` (`up`/`down`/null), `corrected_route` (null or a route, see 7.2), `created_at` |
| `shadow_predictions` | `message_id`, `challenger_route`, `challenger_version`, `created_at` |

`message_text` must be the masked text. The trainer masks again before training, but raw
customer text should never be stored.

### 7.2 Agent route correction
`POST /v1/feedback` gets an optional `corrected_route`. Customers send `rating`; agents
(handoff console) send `corrected_route` (with or without a rating):
```json
{ "session_id": "s-123", "message_id": "m-456", "rating": "down", "corrected_route": "handoff" }
```
Allowed values: `slm`, `rag`, `llm`, `handoff`. **Not `vision`:** photos are routed by
the hard rule, not by the text model. Anything else → `422`. At least one of `rating` and
`corrected_route` must be present.

### 7.3 Shadow mode
The gateway also loads `models:/modelroute-router@challenger`, if that alias exists.
For each text message it calls the challenger's `predict()` and writes one
`shadow_predictions` row, with `challenger_version` = the prediction's `model_version`.
The challenger's route is **never acted on**, never shown, and never sent anywhere. A
missing or failing challenger must not affect the live request: skip and log a warning.
Run it after the response is sent, or with a short timeout.

### 7.4 Model reload
Every few minutes (proposed `ROUTER_RELOAD_SECONDS=300`), the gateway checks which version
`@production` and `@challenger` point to. It calls `router.reload(...)` (and reloads the
challenger) only when the version has changed. So a promotion or rollback (`promote.py`)
takes effect without a restart. Until the first reload succeeds, keep serving the model
already loaded.

### 7.5 Threshold rule
```
effective_threshold = max(policy.confidence_threshold, model tau)
```
- The model's τ comes from `RouterModel.tau`: the MLflow version tag `tau`, or `meta.json`
  locally.
- Below the effective threshold, the gateway asks the customer to clarify, or hands off.
- The policy stays the bank's override: it can only make routing stricter than the model's
  own τ, never looser.
- Current values: model τ **0.76**, policy **0.70**, so the effective threshold is **0.76** (measured precision per threshold: `ml/README.md`, "Final model and thresholds").
- On the test split, τ 0.76 auto-routes 86.3% of messages at 0.967 precision, against
  90.9% at 0.960 with the policy's 0.70.

### 7.6 Router metrics (for Ammara's dashboards; names in §5 style)
```
modelroute_router_confidence{route}                 histogram, router top probability
modelroute_router_below_threshold_total{route}      counter, messages under the effective threshold
modelroute_router_model_info{alias,version,tau}     gauge = 1, one series per loaded alias
modelroute_router_online_accuracy                   gauge, last 200 agent-reviewed messages
```
`online_accuracy` uses the same rule as `ml/detect.py`:
- A message counts as right when its feedback is a thumbs up, or when the agent's
  correction equals the route the router chose. A wrong correction counts as wrong.
- Thumbs-down without a correction is skipped.

The gateway refreshes it on the model-reload timer. `detect.py` still makes the retrain
decision.

**Drift reference for Evidently (Ammara):** each training run writes
`ml/reports/reference.csv` (`text_length`, `route`, `predicted_route`, `confidence` on the
test split). The registered model version carries `ref_mean_confidence` and
`ref_below_tau_rate` as tags, plus `ref_accuracy` (test-split accuracy, the baseline
`detect.py` compares live accuracy against). Compare live `audit_log` traffic against these.
