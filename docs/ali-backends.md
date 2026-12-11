# Model backends: SLM, vision, RAG, cloud LLM (Ali Hamza)

Owner: Ali Hamza. Code: `backends/`, documents: `rag/docs/`, eval data: `rag/eval/`,
`backends/eval/`. Contract: `docs/contracts.md` §3, plus the additions below.

## Contract additions (§3) - for Zarmeen to fold into contracts.md

All optional with defaults, so code written against §3 keeps working:
- `BackendResponse.action` - `null`, or the OTP challenge when corebank answered
  `202` (`status`, `challenge_id`, `sent_to`, `expires_at`; never `demo_code`). The
  gateway copies it to `ChatResponse.action`.
- `BackendResponse.reason` - short text for `decision.reason`, e.g. `intent=card_block`.
- `BackendResponse.data` - structured detail for the audit log, never shown as-is
  (vision fields + KYC match, llm category/severity/summary, SLM extracted fields).
- `BackendRequest.context["task"]` on the `llm` route: `complaint` (default) or
  `credit_summary`.
- `backends.get_backend(route)` builds a backend; `BACKENDS_FAKE=1` (or a list such as
  `vision,llm`) returns `FakeBackend` with canned replies instead.
- Failures raise `backends.BackendError`; the gateway applies its fallback.

## What is done

| Plan task | Where | Status |
|---|---|---|
| Backend interface + FakeBackend stub | `backends/base.py`, `fake.py`, `registry.py` | done, tested |
| SLM account flow: intent + details → corebank → plain-English reply | `backends/slm.py` | done, tested against the real corebank app |
| Vision: name, CNIC, address, bill amount, due date as JSON | `backends/vision.py` | done; model path needs a run on real hardware |
| OCR fallback (PaddleOCR models) | `backends/ocr.py` | done, 96.7% field accuracy on the 20 images (`backends/eval/report-ocr.json`) |
| 20 synthetic CNIC + bill images | `backends/eval/vision/` (+ `make_vision_images.py`) | done |
| Rahbar Bank terms + schedule of charges | `rag/docs/*.md` (6 docs, 42 chunks) | done (fictional bank) |
| ChromaDB ingestion, answers with citations | `backends/rag.py`, `rag_ingest.py` | done; tested against a real ChromaDB 0.5.23 server |
| 30-pair RAG eval | `rag/eval/qa.jsonl`, `backends/eval/eval_rag.py` | data done; real score needs Ollama |
| Cloud LLM adapter (Groq or Gemini) | `backends/llm.py` | done, mocked; needs a real key run |
| Ollama speed/quality test on our hardware | `backends/eval/bench_ollama.py` | script done; needs a run on each laptop / the VM |

Tests: `cd backends && ../.venv/bin/pytest` → 55 tests (53 run in CI; the real-ChromaDB
test needs `CHROMA_URL`, the OCR test needs `requirements-ocr.txt`).

## Design decisions (and why)

- **SLM never decides money.** The model only extracts intent and details (Ollama
  structured output against a JSON schema). Code then drops any amount, IBAN, name or
  card digits that do not literally appear in the customer's message, picks the card
  or account from the customer's own corebank records, and asks back when it is
  ambiguous. Replies are templates filled with corebank's numbers, so a balance in a
  reply can never be a model hallucination. If Ollama is down, keyword rules take
  over for read-only queries (`decision.reason` says so).
- **OTP**: corebank's `202 otp_required` becomes `BackendResponse.action` with
  `challenge_id`, `sent_to`, `expires_at`. `demo_code` is stripped here, not only in
  the gateway.
- **Vision KYC**: after extraction, the name (and CNIC, if present) is compared with
  the logged-in customer's record. A document that does not match is refused. If the
  customer asked to change their address and the document matches, corebank starts
  the address change (OTP).
- **OCR fallback is RapidOCR**, i.e. PaddleOCR's PP-OCRv4 models in ONNX form. The
  models are inside the pip wheel, so nothing is downloaded at runtime, which plain
  PaddleOCR would try to do and fail on our no-internet network (and it adds ~1 GB).
- **Embeddings come from Ollama** (`nomic-embed-text:v1.5`, added to
  `deploy/ollama-models.txt`). ChromaDB's built-in embedding function downloads an
  ONNX model on first use, which cannot work on the internal network.
- **RAG refuses rather than guesses**: if no chunk is within `RAG_MAX_DISTANCE`
  (cosine, default 0.6), the model is not called and the customer is offered an agent.
- **LLM adapter** is one OpenAI-compatible client for both providers. `LLM_BASE_URL`
  always wins (red-team capture server). It honours `HTTPS_PROXY`, so in Compose the
  call goes through the Squid allow-list (`api.groq.com`,
  `generativelanguage.googleapis.com`). PII tokens the model invents (not in the
  masked input) are removed before the reply goes back to be unmasked.
- Internal clients (Ollama, ChromaDB, corebank) use `trust_env=False`, so they can
  never be sent through the egress proxy by accident.

## Environment

| Variable | Default | |
|---|---|---|
| `OLLAMA_URL` | `http://ollama:11434` | |
| `SLM_MODEL` / `VISION_MODEL` / `EMBED_MODEL` | `qwen2.5:3b` / `qwen2.5vl:3b` / `nomic-embed-text:v1.5` | |
| `CHROMA_URL`, `RAG_COLLECTION`, `RAG_TOP_K`, `RAG_MAX_DISTANCE` | `http://chromadb:8000`, `rahbar_docs`, `4`, `0.6` | tune the distance with `make eval-rag` |
| `COREBANK_URL`, `COREBANK_API_KEY` | from Compose | |
| `LLM_PROVIDER` | `groq` | falls back to Gemini when only `GEMINI_API_KEY` is set |
| `LLM_BASE_URL`, `LLM_MODEL` | provider default | Groq `llama-3.3-70b-versatile`, Gemini `gemini-2.5-flash` |
| `BACKENDS_FAKE` | empty | `1` = all fake, or e.g. `vision,llm` |

## For Zarmeen (gateway)

```python
from backends import BackendError, BackendRequest, get_backend

BACKENDS = {r: get_backend(r) for r in ("slm", "rag", "vision", "llm")}  # once, at startup

try:
    resp = await BACKENDS[route].generate(
        BackendRequest(
            message=text_for_route,
            customer_id=cid,
            image=image_bytes,
            context={"task": "complaint"},
        )
    )
except BackendError:
    ...  # your fallback: llm -> slm or handoff; others -> handoff
reply, action = resp.text, resp.action  # action -> ChatResponse.action
decision.reason = resp.reason
decision.model = resp.model
```

- **Packaging:** the gateway image is built from `gateway/` and cannot see
  `backends/` (same issue Rejaa noted for `router/`). Build the gateway from the repo
  root, or copy `backends/` in, and install `backends/requirements.txt`. For the OCR
  fallback also follow the two-step install in `backends/requirements-ocr.txt`.
- **Metrics:** `resp.tokens_in` / `tokens_out` on the llm route feed
  `modelroute_llm_tokens_total{provider,direction}`; provider is in `resp.data["provider"]`.

## For Talha (platform)

- RAG ingestion has to run once per deploy after ChromaDB is up, e.g.
  `docker compose run --rm gateway python -m backends.rag_ingest --docs /srv/rag/docs --reset`
  (needs `rag/docs` in the image or mounted). Locally: `make rag-ingest`.
- Small changes in this PR to your files: one model line in `deploy/ollama-models.txt`,
  Makefile targets `rag-ingest`, `eval-rag`, `eval-vision`, `bench` (own `.PHONY` line
  so it merges with Ammara's `dev-lite`), and the CI test job
  now also installs `<dir>/requirements-test.txt` when it exists (backends tests run
  the real corebank app in-process).
- With `OLLAMA_MAX_LOADED_MODELS=1`, every RAG question swaps the embedding model and
  qwen2.5:3b in and out of RAM. On the 16 GB VM set it to 2.

## Runbook: things that need a real machine

Prerequisites: Docker Desktop running, repo cloned, on this branch.

1. `make setup` then `make env` then `make dev` (whole stack on localhost).
2. `make models` - downloads qwen2.5:3b, qwen2.5vl:3b, nomic-embed-text:v1.5
   (about 6 GB; first time only).
3. `make rag-ingest` - should print `Ingested 42 chunks ...`.
4. `make bench` - speed + quality on your machine; commit
   `backends/eval/bench-<hostname>.md`.
5. `make eval-rag` - commit `backends/eval/report-rag.json`. Target: hit@4 ≥ 0.9.
   If correct answers are refused, raise `RAG_MAX_DISTANCE`; look at `top_distance`
   in the report.
6. `make eval-vision` - commit `backends/eval/report-model.json`.
7. Cloud LLM: put a Groq key in `deploy/.env` (`GROQ_API_KEY=...`), then
   `GROQ_API_KEY=... .venv/bin/python -c "import asyncio; from backends import *; print(asyncio.run(get_backend('llm').generate(BackendRequest(message='The ATM at <LOCATION_1> debited 20,000 from <ACCOUNT_1> but gave no cash'))).model_dump())"`

## Results (measured 2026-12-11)

Laptop: i5-13420H, RTX 3050 6 GB, 16 GB RAM; Docker Desktop on WSL2. "GPU" = Ollama with
the RTX 3050 passed through (local override, not committed); "CPU" = the default
Compose setup, closest to the class VM. Reports: `backends/eval/`.

| | Accuracy | GPU | CPU |
|---|---|---|---|
| SLM intent (qwen2.5:3b, 20 messages) | 20/20 | 0.72 s p50, 1.14 s p95 | not measured |
| Vision (qwen2.5vl:3b, 20 synthetic docs) | 100% of fields, 20/20 docs | 2.9 s per image | ~50 s per image |
| Vision OCR fallback (RapidOCR) | 96.7% of fields | - | ~1 s per image |
| RAG retrieval (nomic-embed-text) | hit@1 0.87, hit@4 1.00, MRR 0.93 | 0.05 s per query | - |
| RAG answers (30 pairs) | 27/30 correct, gold section cited 29/30 | 4.6 s | ~14 s |

Notes:
- Shrinking photos to 768 px before the vision model cut its input tokens by ~18%
  and the CPU time for reading the image by ~27%, with no loss of accuracy.
- RAG misses are a 3B-model limit: when the documents give two cases (Rahbar vs
  other-bank ATM, usual vs maximum refund time) it often states only one, and it once
  dropped an amount. A worked example in the prompt made it worse (the model copied it),
  so it was removed. Fix if needed: a larger model on the RAG route, not more prompting.
- Results vary by one or two answers between CPU and GPU (different arithmetic).
- On CPU, a photo takes ~50 s: fine for a background KYC step, too slow for chat.
  The VM should either accept that or route vision to a GPU host.
- The 20 SLM test messages are clean English written by us; Roman Urdu / mixed-language
  messages ("mera card block kar do") are not covered yet.
- Requests sent in the first seconds after Ollama starts fail with a dropped connection;
  the backend raises BackendError and the gateway hands off. Wait ~30 s after start.
