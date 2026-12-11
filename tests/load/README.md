# Load test (M8)

Locust sends synthetic customer chats to the gateway's `POST /v1/chat` and reports
p50/p95/p99 **per route**. The run fails (exit 1) if any route is over its p95 budget or
has more than 1% errors.

| File | |
|---|---|
| `locustfile.py` | The simulated customer: one session, a message every 2-6 s |
| `scenarios.py` | Messages per route, weights, p95 budgets, the safety check (tested in `tests/platform/test_load_scenarios.py`) |
| `requirements.txt` | Locust, kept out of every image and out of `requirements-dev.txt` |

## What a run sends

Each simulated customer picks a route by weight, then a message we expect to land on
that route. The messages are synthetic and contain no personal data.

| Route | Weight | In a run by default | Why |
|---|---|---|---|
| `slm` | 5 | yes | account questions, most of the traffic |
| `rag` | 3 | yes | product and fee questions |
| `handoff` | 1 | yes | "talk to a person" |
| `llm` | 1 | **no** | calls the paid cloud API, which has rate limits |
| `vision` | 1 | **no** | about 50 s per image on the VM's CPU; it would dominate a short run |

Turn routes on with `LOAD_ROUTES`, e.g. `LOAD_ROUTES=slm,rag,handoff,llm`.

Stats are grouped by the route we **aimed at** ("chat slm"). The "other route" column
counts replies that came back on a different route. With the real router that is a
routing question, not a load failure, so it does not fail the run.

## p95 budgets

First-pass numbers from Ali's benchmarks (`docs/ali-backends.md`), with headroom for
queueing under load. Change one with `LOAD_P95_<ROUTE>_MS`, e.g. `LOAD_P95_RAG_MS=15000`.
Update the defaults in `scenarios.py` after the first VM run.

| handoff | slm | rag | llm | vision |
|---|---|---|---|---|
| 1 s | 8 s | 20 s | 8 s | 90 s |

## On the laptop (any time)

Against the lite stack (`make dev-lite`, gateway on :8000):

```bash
make load                                  # 20 users for 2 minutes
make load LOAD_USERS=50 LOAD_TIME=5m
```

Results go to `tests/load/results/` (git-ignored): `report.html` and CSV files.

Today the gateway is the placeholder (keyword routing, no models), so a laptop run only
proves the script works. Real numbers need the real gateway and models.

## On the VM (ask first)

A run against the VM sends real traffic over the internet to the live demo and can
load Ollama for minutes. Get Talha's OK and pick a quiet time. The script refuses any
host but this machine unless `LOAD_ALLOW_REMOTE=1` is set.

1. Wait for the real gateway (Zarmeen) and models on the VM. Against the placeholder the
   numbers mean nothing.
2. Start small, then step up. Watch Grafana (`/grafana`) while it runs:
   ```bash
   LOAD_ALLOW_REMOTE=1 make load LOAD_HOST=https://<domain> LOAD_USERS=5 LOAD_TIME=2m
   LOAD_ALLOW_REMOTE=1 make load LOAD_HOST=https://<domain> LOAD_USERS=20 LOAD_TIME=5m
   ```
3. Stop at the first step that fails, and note the user count where p95 broke its budget.
   That is the capacity figure for the demo.
4. Optional: one short run with `LOAD_ROUTES=llm` (a few users) and one with
   `LOAD_ROUTES=vision` (1-2 users).

Load-test messages go into `audit_log` like any other chat. They are synthetic, but
they do show up in the Admin page and the drift report for that day.
