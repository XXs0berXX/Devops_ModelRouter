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
  "decision": { "route": "slm", "confidence": 0.91, "reason": "intent=card_block",
                "masked": false, "pii_entities": {}, "latency_ms": 420,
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
  id `/v1/feedback` sends back and the `audit_log` key (§7.1).
- `decision.pii_entities` — how many values of each type were masked before the
  model call, e.g. `{"PERSON": 1, "CNIC": 1}`. Counts only, never the values. Empty
  on a route that is not masked.
- `decision.route` and `decision.confidence` repeat the top-level fields. They are
  there because `decision` is also the whole body of `/v1/route/explain`, which has
  no top level to read them from.
- `decision.masked` means the text sent to the model was masked. The copy stored in
  `audit_log` is masked on every route regardless (§7.1).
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
     "message_text": "I want to talk to a <PERSON_1> about my account",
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
{ "text": "...", "citations": [], "tokens_in": 120, "tokens_out": 45,
  "model": "qwen2.5:3b",
  "action": null, "data": {}, "reason": "intent=card_block" }
```
The last three are optional and default to `null`/`{}`/`null`:
- `action` — set when corebank answered `202 otp_required`. Same shape as
  `ChatResponse.action` (§1): `status`, `challenge_id`, `sent_to`, `expires_at`.
  `demo_code` is never included.
- `data` — structured output for the gateway and the audit trail: the vision
  fields, or the llm triage JSON. Never shown to the customer as it is.
- `reason` — short machine reason, copied into `decision.reason` when present.
`citations` is filled by the `rag` backend only, one item per document section the
answer cites, shaped as in §1 (`backends/rag.py`). The gateway passes it through.
The `llm` adapter reads the base URL from `LLM_BASE_URL` (OpenAI-compatible),
never a hard-coded host — the red-team test relies on this.

## 4. Policy file (Zarmeen) — policies/policy.yaml
```yaml
version: 1
confidence_threshold: 0.70
routes:
  slm:     { allow_cloud: false }
  rag:     { allow_cloud: false }
  vision:  { allow_cloud: false }
  llm:     { allow_cloud: true, require_masking: true }
  handoff: { allow_cloud: false }
hard_rules:
  - { if: image_present,  then: vision }   # a photo never leaves the bank
  - { if: low_confidence, then: handoff }  # below max(confidence_threshold, model tau)
  - { if: masking_failed, then: handoff }  # unproven masking is never sent to the cloud
```
The gateway reloads this file when it changes, so a rule can be changed without a
restart. `require_masking` is what the masking step keys off: adding a second cloud
route is an edit here, not a code change.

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
`modelroute_requests_total` carries both `route` and `outcome`. (The placeholder
emitted `route` alone; `outcome` was added with the real gateway.)

Label values:
- `outcome` (requests): `ok` (answered), `error` (the gateway or a backend failed),
  `blocked` (policy or the leak check stopped it). The error-spike alert uses `error`.
  A handoff the policy chose on purpose — low confidence, or the router itself
  picking `handoff` — is `ok`, not `error`: it is the system working as designed,
  and it is a large share of normal traffic. Only a backend that failed with no
  fallback left is `error`.
- `outcome` (cloud calls): `ok` or `error`. `provider`: `groq` or `gemini`. The
  cloud-down alert fires when there are errors and no `ok` for 5 minutes.
- `rating`: `up` or `down`, counted when `/v1/feedback` stores a rating.
- `direction`: `in` or `out`, from `BackendResponse.tokens_in` / `tokens_out` on the
  `llm` route. The dashboard's "cost vs all-cloud" panel multiplies these by an
  assumed price.
- `modelroute_latency_seconds` is a histogram (the dashboard reads p50/p95 from its
  `_bucket` series). Bucket edges in seconds: 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
  1, 2.5, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180. Prometheus' defaults stop at 10,
  which capped the VM's slm and rag (10-20 s) and vision at 10 s.

## 6. Environment the gateway receives (from docker-compose.yml)
`COREBANK_URL`, `COREBANK_API_KEY`, `OLLAMA_URL`, `CHROMA_URL`, `REDIS_URL`,
`DATABASE_URL`, `MLFLOW_TRACKING_URI`, `ROUTER_MODEL_URI`, `POLICY_PATH`,
`GROQ_API_KEY`, `GEMINI_API_KEY`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`,
`APP_VERSION`.

`ROUTER_RELOAD_SECONDS` (§7.4) is neither set nor read yet: the gateway loads the
router once at startup.

Optional, with a default in code:
- `LLM_BASE_URL` — overrides the provider's base URL. The red-team test relies on
  this being read from the environment (§3).
- `ROUTER_STUB=1` — use the keyword stub instead of a trained router.
- `BACKENDS_FAKE=1`, or a comma list of routes — canned replies instead of model
  calls. Used by CI and by local runs with no Ollama.
- With `DATABASE_URL` unset the audit store is a no-op and the gateway still
  serves, so a Postgres outage is not a gateway outage (§7.1).

## 7. Router improvement loop — agreed

Proposed by Rejaa, reviewed and accepted. This section covers what the
retrain → shadow → promote loop (`ml/`) needs from the gateway.

**Built:** §7.1 storage, §7.2 agent corrections, §7.3 shadow mode, §7.5 the threshold
rule, §7.6 the router metrics, including online accuracy. The gateway's own tests run
Rejaa's three queries from `ml/feedback_io.py` against these tables, so a column name
cannot drift apart silently.

**Specified, not built:** §7.4 periodic model reload. The gateway loads the router once
at startup, so a promotion needs a gateway restart.

If a name here changes, change those queries in the same PR.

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
modelroute_router_online_accuracy{window}           gauge, last `window` (200) reviewed messages
```
- `route` on both router series is the route the **router** chose, before the policy, so
  the dashboard can divide one by the other. Photos are not counted: the hard rule
  routes them, not the text model.
- `modelroute_router_confidence` bucket edges: 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7,
  0.75, 0.76, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0. The policy threshold (0.70) and the model's
  tau (0.76) are edges.
- `modelroute_router_online_accuracy` has no series until a reviewed message exists, so
  nothing reads it as 0%. The compliance dashboard does not show it for now; `detect.py`
  is still what acts on online accuracy. `window` is `ONLINE_ACCURACY_WINDOW`
  (default 200, as `detect.window` in `ml/params.yaml`).

`online_accuracy` uses the same rule as `ml/detect.py`:
- A message counts as right when its feedback is a thumbs up, or when the agent's
  correction equals the route the router chose. A wrong correction counts as wrong.
- Thumbs-down without a correction is skipped.

The gateway recomputes it from Postgres at start-up and after every `/v1/feedback`, the
only thing that changes it. `detect.py` still makes the retrain decision.

**Drift reference for Evidently (Ammara):** each training run writes
`ml/reports/reference.csv` (`text_length`, `route`, `predicted_route`, `confidence` on the
test split). The registered model version carries `ref_mean_confidence` and
`ref_below_tau_rate` as tags, plus `ref_accuracy` (test-split accuracy, the baseline
`detect.py` compares live accuracy against). Compare live `audit_log` traffic against these.
