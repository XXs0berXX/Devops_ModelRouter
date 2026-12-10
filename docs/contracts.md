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
