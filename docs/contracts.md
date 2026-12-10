# ModelRoute contracts

The interfaces every component builds against. Once this is merged, change
anything here only through a PR.

**Route labels, used everywhere, lowercase, no variations:**
`slm`, `rag`, `llm`, `vision`, `handoff`.

## 1. Customer API (gateway — Zarmeen)

### POST /v1/chat
Request:
```json
{ "message": "Please block my debit card", "customer_id": "C0001", "has_image": false,
  "session_id": "s-123", "image_b64": null }
```
- `message` — the customer's text.
- `customer_id` — synthetic id from the mock bank (`C0001`…), or `null` if not logged in.
- `has_image` — `true` if a photo accompanies the message.
- `session_id` — optional. The frontend makes one UUID per chat and sends it on every
  message, so `/v1/feedback` and `audit_log` can group a conversation.
- `image_b64` — optional. The photo itself, base64-encoded JPEG or PNG, at most 4 MB
  before encoding (larger → `413`). Sent together with `has_image: true`. The gateway
  passes the decoded bytes to the vision backend as `BackendRequest.image` (§3).

Response `200`:
```json
{ "reply": "To block your card ending 4417, enter the code sent to your registered phone.",
  "route": "slm",
  "confidence": 0.91,
  "message_id": "m-456",
  "decision": { "reason": "intent=card_block", "masked": false, "latency_ms": 420,
                "backend": "slm", "model": "qwen2.5:3b",
                "router_version": "router-v1", "policy_version": 1 },
  "action": { "status": "otp_required", "challenge_id": "ch-789",
              "sent_to": "+92******4417", "expires_at": "2026-12-10T12:05:00Z" } }
```
`reply`, `route`, `confidence` stay at the top level because `frontend/app.py`
reads them. `decision` is the audit/explanation detail and must appear on every
response. Ammara renders it as the "why this route" card.
- `message_id` — made by the gateway, one per message, on every response. It is the
  id `/v1/feedback` sends back and the `audit_log` key (§7.1, Rejaa's PR #7).
- `action` — optional, `null` when the reply needs nothing more from the customer.
  When corebank answers an action (card block/unblock, transfer, address change) with
  `202 OTPRequired`, the gateway copies `challenge_id`, `sent_to` and `expires_at` here.
  It never copies `demo_code`. The frontend then asks for the code and verifies it with
  corebank directly (`POST /v1/otp/{challenge_id}/verify`, with `X-Customer-Id`).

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

### Console (admin) — read endpoints for the agent and admin pages
Read-only, JSON. Text fields are the **masked** text from `audit_log`, never raw.
The §7 references are to the router-loop section in Rejaa's PR #7.
- `GET /v1/handoffs?status=open` → messages routed to `handoff` that have no
  `corrected_route` yet, oldest first:
  ```json
  [{ "message_id": "m-456", "session_id": "s-123", "customer_id": "C0001",
     "message_text": "I want to talk to a [PERSON] about my account",
     "reason": "low_confidence", "confidence": 0.41, "created_at": "2026-12-10T12:00:00Z" }]
  ```
  An agent resolves one with `POST /v1/feedback` and a `corrected_route` (§7.2). There is
  no separate resolve endpoint: once the correction is stored, the item leaves the queue.
- `GET /v1/audit?route=&masked=&since=&limit=` → `audit_log` rows, newest first.
  All filters optional; `limit` defaults to 100, max 1000. Each row: `message_id`,
  `session_id`, `customer_id`, `message_text`, `route`, `confidence`, `masked`,
  `backend`, `model`, `router_version`, `policy_version`, `latency_ms`, `created_at`.
- `GET /v1/policy` → the loaded policy file (§4) as JSON, plus
  `"effective_threshold"` (= `max(confidence_threshold, model τ)`, §7.5).
- `GET /v1/models` → one entry per loaded router alias, the same data as the
  `modelroute_router_model_info` metric (§7.6):
  ```json
  [{ "alias": "production", "version": "3", "tau": 0.76 },
   { "alias": "challenger", "version": "4", "tau": 0.74 }]
  ```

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
modelroute_cloud_calls_total{provider,outcome}
modelroute_leak_blocked_total
modelroute_handoffs_total{reason}
modelroute_feedback_total{rating}
modelroute_llm_tokens_total{provider,direction}
```
Note: the placeholder currently emits `modelroute_requests_total{route}` with no
`outcome` label. Adding `outcome` is fine — just tell Ammara so her panels match.

Label values:
- `outcome` (requests): `ok` (answered), `error` (the gateway or a backend failed),
  `blocked` (policy or the leak check stopped it). The error-spike alert uses `error`.
- `outcome` (cloud calls): `ok` or `error`. `provider`: `groq` or `gemini`. The
  cloud-down alert fires when there are errors and no `ok` for 5 minutes.
- `rating`: `up` or `down`, counted when `/v1/feedback` stores a rating.
- `direction`: `in` or `out`, from `BackendResponse.tokens_in` / `tokens_out` on the
  `llm` route. The dashboard's "cost vs all-cloud" panel multiplies these by an
  assumed price.
- `modelroute_latency_seconds` is a histogram (the dashboard reads p50/p95 from its
  `_bucket` series).

## 6. Environment the gateway receives (from docker-compose.yml)
`COREBANK_URL`, `COREBANK_API_KEY`, `OLLAMA_URL`, `CHROMA_URL`, `REDIS_URL`,
`DATABASE_URL`, `MLFLOW_TRACKING_URI`, `POLICY_PATH`, `GROQ_API_KEY`,
`GEMINI_API_KEY`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`, `APP_VERSION`.
optional: set LLM_BASE_URL in compose, otherwise defaulted in code
