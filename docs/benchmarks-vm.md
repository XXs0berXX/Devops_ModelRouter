# Benchmarks on the production VM

Measured 2026-12-11 on the class VM (AWS m7i-flex.large: 2 vCPU, 8 GiB RAM + 4 GiB
swap, CPU only, Ollama 0.40.20 with `OLLAMA_MAX_LOADED_MODELS=2`), with Ali's eval
scripts run inside the gateway image (`docs/ali-backends.md`). The laptop column is
Ali's run on an RTX 3050 (`backends/eval/bench-Hamza-Victus.md`).

Raw reports: `backends/eval/bench-vm-m7i-flex-large.md`, `report-rag-vm.json`,
`report-vision-vm.json`.

## Quality: same on both machines

| | VM (CPU) | Laptop (GPU) |
|---|---|---|
| SLM intent (qwen2.5:3b, 20 messages) | 20/20 | 20/20 |
| Vision fields (qwen2.5vl:3b, 20 CNIC + bill images) | 100%, 20/20 docs | 100%, 20/20 docs |
| RAG retrieval hit@1 / hit@4 / MRR (30 pairs) | 0.87 / 1.00 / 0.93 | 0.87 / 1.00 / 0.93 |
| RAG answers correct / gold section cited | 27/30 / 28/30 | 27/30 / 29/30 |

## Speed: the VM is 15-40x slower

| | VM (CPU) | Laptop (GPU) |
|---|---|---|
| SLM p50 / p95 | 12.3 s / 19.8 s | 0.72 s / 1.14 s |
| SLM generation | 3.7 tokens/s | 64 tokens/s |
| SLM cold load | 16.2 s | 2.6 s |
| RAG answer (mean) | 18.3 s | 4.6 s |
| Vision per photo p50 / first (with load) | 115 s / 143 s | 2.9 s / 16.2 s |
| Embedding per query | 0.075 s | 0.054 s |

## Live routes through https://13-205-211-240.sslip.io (same day)

| Route | Warm | Notes |
|---|---|---|
| SLM (balance) | 11.7 s | real balances from corebank |
| RAG (fees) | 13.4 s | with citations |
| LLM (complaint, Groq gpt-oss-120b) | 1.6 s | masked before it leaves the VM |
| Handoff | 0.4-0.7 s | |
| Vision (photo) | ~115-145 s | 150 s gateway timeout (`VISION_TIMEOUT_SECONDS`) |

## What this means

- **Accuracy is not the problem, speed is.** Every model scores the same as on the GPU.
- **Vision is at the edge of its timeout.** The first photo after a model swap took
  143 s against a 150 s limit. During the vision run the VM used 6.4 of 7.6 GiB and
  768 MiB of swap, with about half the CPU idle, so memory pressure, not CPU, sets
  the pace. For the demo, either use the OCR fallback on the VM (~1 s per photo,
  96.7% of fields on the laptop) or show vision from a GPU laptop.
- **Cold starts break the 30 s text timeouts.** After a photo, the vision model
  pushes qwen2.5:3b out of memory; the next SLM or RAG question then needs a reload
  (~16 s) plus the answer, goes past 30 s and falls back (measured: balance question
  -> handoff after 30.6 s). Warm-up before a demo: send one SLM and one RAG question
  after any photo. Raising the SLM/RAG timeouts to ~60 s would remove the failure.

## Router load test (control plane only)

`POST /v1/route/explain` runs the router model and the policy, with no masking, no
model call and no database write, so it measures the routing layer on its own.
Locust file: `tests/load/locustfile_router.py`; messages: the team's 100 test messages.
Measured 2026-12-12.

Inside the gateway container (no network):

| | Result |
|---|---|
| `router.predict`, one message at a time | 1.19 ms per message, ~840 msg/s on one core |
| `router.predict_batch` | ~10,000 msg/s |
| HTTP `/v1/route/explain` over loopback | p50 2.5 ms, p95 2.9 ms, p99 4.3 ms |

From a laptop over the internet to https://13-205-211-240.sslip.io (Mumbai):

| Scenario | Requests | Failures | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| 20 users, 1-2 s think time | 754 | 0 | 12.6 req/s | 66 ms | 120 ms | 480 ms |
| 50 users, 1-2 s think time | 1,846 | 0 | 30.8 req/s | 67 ms | 140 ms | 470 ms |
| 100 users, no think time (stress) | 22,501 | 0 | 375.8 req/s | 210 ms | 490 ms | 710 ms |

At normal load almost all of the ~66 ms is the network round trip and TLS; the
server's share is ~2.5 ms.

**Bottleneck:** during the stress run the gateway used 95-99% CPU (one core) while
the VM had ~17% idle and Caddy used ~18%. The gateway runs one uvicorn worker, and
one Python process uses one core, so ~375 req/s is the limit of one process, not of
the VM. More workers or more gateway replicas raise it (not yet measured).

**What it means:** routing takes milliseconds; generating a reply on this CPU VM takes
seconds (SLM p50 12.3 s, two at a time in Ollama: ~0.15 replies/s). The router is
about three orders of magnitude faster than the models it routes to, so capacity
grows by adding model capacity (GPU hosts, vLLM, SageMaker) behind the same backend
adapters, while the router decides which requests need the expensive models at all.

Caveats: one load generator; routing path only (no masking, backends or audit writes).
