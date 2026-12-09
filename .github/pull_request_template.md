## What does this PR do?

<!-- One or two sentences. Link the task from the plan, e.g. "Talha: mock core banking". -->

## Area

- [ ] gateway / policies / masking
- [ ] router / ml
- [ ] backends / rag
- [ ] corebank
- [ ] frontend / monitoring
- [ ] deploy / CI/CD
- [ ] docs

## How was it tested?

- [ ] `make lint` passes
- [ ] `make test` passes
- [ ] Ran it locally with `make dev` (if it touches a service)

## Compliance checklist

- [ ] No real customer data, secrets or API keys are committed (synthetic data only)
- [ ] No new service gets internet access (only `egress-proxy` may reach the internet)
- [ ] Any new cloud call goes through the masking layer
- [ ] `docs/contracts.md` updated if an API, schema or metric name changed
