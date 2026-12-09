# ModelRoute for Banking

A compliance-first AI gateway behind a bank's customer support bot. Customer
data stays inside the bank by default: only masked text ever reaches a cloud
model, and every routing decision is logged for audit. The demo bank is the
fictional **Rahbar Bank** with synthetic customers only.

| Route    | Handles                                        | Runs on                     |
|----------|------------------------------------------------|-----------------------------|
| SLM      | Card and account queries (block card, balance) | Ollama, on-prem             |
| Vision   | CNIC / utility bill photos for KYC             | Ollama VL model, on-prem    |
| RAG      | Product terms, charges, Islamic banking        | ChromaDB + SLM, on-prem     |
| LLM      | Complaints, credit summaries                   | Groq/Gemini, **masked**     |
| Handoff  | Unclear or high-risk messages                  | Human agent queue           |

**Live demo:** https://13-205-211-240.sslip.io (API health: `/health`, dashboards: `/grafana/`)

## Repo layout

```
gateway/     API, policy engine, masking, handoff      (Zarmeen)
policies/    YAML policies                             (Zarmeen)
backends/    slm, vision, rag, llm adapters            (Ammara)
rag/docs/    Rahbar Bank terms, charges, Islamic docs  (Ammara)
corebank/    mock core-banking API + seed data         (Talha)
ml/          dvc.yaml, data, train, evaluate, retrain  (Rejaa)
router/      predict() package                         (Rejaa)
frontend/    customer chat + agent console             (Ali Hamza)
monitoring/  prometheus, grafana, evidently            (Ali Hamza)
deploy/      compose, Caddyfile, VM scripts            (Talha)
.github/     ci, cd, retrain workflows                 (Talha)
tests/       integration, PII red-team, network        (all)
docs/        contracts.md, ADRs, runbooks              (all)
```

## Quick start

```bash
make setup     # venv + dev tools + pre-commit hooks
make test      # unit/integration tests
make dev       # whole stack in Docker on localhost
make models    # one-off: pull the Ollama models
make net-test  # prove internal containers have no internet
```

Run `make help` to see every target.

## Workflow

- `main` is protected: open a PR, CI must be green, and one review is needed.
- Pre-commit runs ruff and gitleaks on every commit. Never commit real data or keys.
- CI: lint → tests → quality gate → PII red-team → build → Trivy → push to GHCR.
- CD: every green push to `main` deploys to the VM, runs a smoke test and
  rolls back automatically if it fails. See [docs/deployment.md](docs/deployment.md).
