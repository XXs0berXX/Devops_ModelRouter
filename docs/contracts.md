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
              "sent_to": "+92******4417", "expires_at": "2026-12-10T12:05:00Z" },
  "citations": [] }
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
- `citations` — optional, `[]` or missing unless the reply came from bank documents.
  On the `rag` route the gateway copies `BackendResponse.citations` (§3) unchanged.
  Each item: `{ "id": 1, "source": "schedule-of-charges.md", "title": "Rahbar Bank
  Schedule of Charges", "section": "ATM charges", "snippet": "...", "distance": 0.23 }`.
  `id` is the `[n]` marker in `reply`. The frontend lists `id`, `title` (or `source`)
  and `section` under the reply, shows `snippet` on hover, and never shows `distance`.

### POST /v1/route/explain
Same request body. Runs routing + policy but calls **no** model. Returns the
`decision` object alone — the debug and demo endpoint.

### POST /v1/feedback
```json
{ "session_id": "s-123", "message_id": "m-456", "rating": "up" }
```
`rating` is `"up"` or `"down"`. Low-rated answers become retraining signal.
Replies `200 {"status": "stored"}`. A body that breaks the rules in §7.2, or a
`message_id` the gateway never issued, gets `422` (not `404`, which the frontend reads
as "endpoint not available"). Each call adds one `feedback` row (§7.1).

### GET /health, GET /metrics
Unchanged from the placeholder. `/health` returns `{"status": "ok", ...}` —
deploy and CI depend on it.

### Console (admin) — read endpoints for the agent and admin pages
Read-only, JSON. Text fields are the **masked** text from `audit_log`, never raw.
When the gateway has no `DATABASE_URL`, these and `/v1/feedback` return `503`; chat
still works.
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
`citations` is filled by the `rag` backend only, one item per document section the
answer cites, shaped as in §1 (`backends/rag.py`). The gateway passes it through.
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
modelroute_audit_write_errors_total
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
- `modelroute_audit_write_errors_total`: chat messages whose `audit_log` row could not
  be written (database down). The customer still gets the reply; this counter is how
  anyone notices the gap.
- `modelroute_latency_seconds` is a histogram (the dashboard reads p50/p95 from its
  `_bucket` series).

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
| `audit_log` | `message_id` (PK), `session_id`, `customer_id`, `message_text` (**PII-masked**), `route` (final route), `confidence` (router top probability), `reason`, `masked`, `backend`, `model`, `router_version` (= `decision.router_version`), `policy_version`, `latency_ms`, `created_at` (UTC) |
| `feedback` | `message_id`, `session_id`, `rating` (`up`/`down`/null), `corrected_route` (null or a route, see 7.2), `created_at` (UTC). Append-only: a rating and a later correction of the same message are two rows |
| `shadow_predictions` | `message_id`, `challenger_route`, `challenger_version`, `created_at` |

`message_text` must be the masked text. The trainer masks again before training, but raw
customer text should never be stored. The gateway masks every message with the same
masking as the `llm` route, whatever its route, and stores `<WITHHELD>` when masking
cannot be proved complete. `audit_log` and `feedback` are created by the gateway
(`gateway/app/store.py`) on first use.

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
