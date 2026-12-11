# Frontend (Streamlit)

`Home.py` is the entry point: it sets the theme and sidebar, then runs one of the pages in
`views/`:

| Page | URL | For |
|---|---|---|
| `views/chat.py` | `/` | Customers: chat, photo upload, OTP confirmation, bank-document sources, feedback |
| `views/agent_console.py` | `/agent` | Agents: handoff queue, correct the route and resolve |
| `views/admin.py` | `/admin` | Admins: audit log (filters, CSV), policy and threshold, router models, drift report |

Pages depend on who is "logged in" through the account menu (bottom-left): the synthetic
customers C0001–C0003 only get **Chat**; the **Admin (staff)** persona only gets **Agent
console** and **Admin**. A page a persona can't see isn't registered, so its URL opens that
persona's default page. This is a demo persona switch, **not a login**: anyone can pick
Admin from the menu, so add real authentication before exposing staff pages.
The pages talk to the gateway through `app/gateway.py`, and to corebank only for customer
names, OTP verification and the demo SMS inbox (`app/corebank.py`). Page logic lives in
`app/` (`components.py`, `console.py`) so it is unit-tested.

In mock mode the gateway starts with a few synthetic past conversations (two handoffs
among them), so the console isn't empty on a fresh laptop.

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

With `GATEWAY_MODE=mock`, "block my card" starts a **real** corebank card block, so the OTP
step works end to end: run corebank too (`make dev-lite`, or `COREBANK_URL=http://localhost:8100`).
The code arrives in the demo "SMS inbox" under the OTP box. Without corebank, the mock says it
couldn't start the block.

With `GATEWAY_MODE=http`, anything the gateway doesn't offer yet shows a
"Waiting for the gateway to add ..." notice instead of failing.

## Look

Light theme: warm paper background (`#F5F4F1`) with navy text, sand fills, slate
user bubbles and mist secondary text. The palette is in `.streamlit/config.toml` for Streamlit's widgets and
in `app/theme.py` + `app/styles.css` for the chat. The Inter font is bundled in
`static/fonts/` (SIL Open Font License) and served at `/app/static/`, so the browser never
loads fonts from a third party. No emojis: icons are Material icons or inline SVG.

## Tests

```bash
cd frontend && ../.venv/bin/pytest --cov=app
```

## Contract

Field names follow `docs/contracts.md` §1. Fields still under review are marked
`PROPOSED` in `app/models.py`, the one place to rename them.

Keep for deploy: port 8501 and `/_stcore/health` (the CD smoke test checks it).

## Drift tab (Admin)

Shows the latest drift report from `monitoring/evidently/drift_report.py`: a verdict, the
numbers that changed against the training data, and the full Evidently report (download, or
show it on the page). The frontend only reads files from `DRIFT_DIR`:

- **On the VM:** `/drift`, the `drift-reports` volume. A daily job writes it
  (`.github/workflows/drift.yml`).
- **On a laptop:** `monitoring/evidently/reports/` by default. Run
  `python monitoring/evidently/drift_report.py --demo drifted` to make one.
