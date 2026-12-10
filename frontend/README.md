# Frontend (Streamlit)

Customer chat (`Home.py`) and, later, the agent and admin console (`pages/`). The pages
talk to the gateway through `app/gateway.py`, and to corebank only for customer names,
OTP verification and the demo SMS inbox (`app/corebank.py`).

## Run it on a laptop

Streamlit from the venv reloads on every save (the container would need a rebuild):

```bash
cd frontend
GATEWAY_MODE=mock COREBANK_URL=http://localhost:8100 COREBANK_API_KEY=dev-corebank-key \
  ../.venv/bin/streamlit run Home.py
```

| Variable | Default | Meaning |
|---|---|---|
| `GATEWAY_MODE` | `http` | `http` = real gateway. `mock` = in-memory `MockGateway` with every contract endpoint. **Laptop only.** |
| `GATEWAY_URL` | `http://gateway:8000` | Gateway address (`http://localhost:8000` with the dev stack) |
| `COREBANK_URL` | `http://corebank:8100` | Corebank address (`http://localhost:8100` with the dev stack) |
| `COREBANK_API_KEY` | empty | Corebank `X-API-Key` |
| `FRONTEND_HTTP_TIMEOUT` | `60` | Seconds to wait for the gateway |

With `GATEWAY_MODE=http`, anything the gateway doesn't offer yet shows a
"Waiting for the gateway to add ..." notice instead of failing.

## Tests

```bash
cd frontend && ../.venv/bin/pytest --cov=app
```

## Contract

Field names follow `docs/contracts.md` §1. Fields still under review are marked
`PROPOSED` in `app/models.py`, the one place to rename them.

Keep for deploy: port 8501 and `/_stcore/health` (the CD smoke test checks it).
