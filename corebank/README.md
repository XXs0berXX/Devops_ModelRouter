# Mock core banking (Rahbar Bank)

FastAPI + SQLite service that plays the bank's core-banking system. The SLM
route calls it for balances, cards, transactions and transfer status. **All
data is synthetic.** Interactive docs: `http://localhost:8100/docs`.

## Rules

- Every `/v1/*` call needs `X-API-Key: $COREBANK_API_KEY`.
- The gateway sends `X-Customer-Id: <logged-in customer>`. When present, the API
  only returns that customer's records (others give 404).
- **Money never moves without an OTP.** Block card, unblock card, transfers and
  address updates return `202 otp_required` with a `challenge_id`. The action runs
  only after `POST /v1/otp/{challenge_id}/verify {"code": "123456"}`.
  Codes expire after 5 minutes and lock after 3 wrong attempts.
- In demo mode (`COREBANK_DEMO_MODE=true`) the 202 response includes `demo_code`
  and `GET /v1/dev/sms?phone=...` shows the "SMS" sent to the customer.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | no auth; used by Docker healthcheck |
| GET | `/metrics` | Prometheus |
| GET | `/v1/customers/lookup?cnic=…\|phone=…\|account_no=…` | exactly one key |
| GET | `/v1/customers/{id}` | profile |
| GET | `/v1/customers/{id}/accounts` | |
| GET | `/v1/customers/{id}/cards` | masked PAN only, never the full number |
| GET | `/v1/customers/{id}/transfers?limit=10` | latest first |
| GET | `/v1/accounts/{account_no}/balance` | |
| GET | `/v1/accounts/{account_no}/transactions?limit=10` | latest first |
| GET | `/v1/cards/{card_id}` | |
| GET | `/v1/transfers/{transfer_id}` | status: completed / processing / failed |
| POST | `/v1/cards/{card_id}/block` `{"reason": "lost"}` | **OTP** |
| POST | `/v1/cards/{card_id}/unblock` | **OTP**; not for lost/stolen |
| POST | `/v1/transfers` `{from_account, to_iban, beneficiary_name, amount}` | **OTP**; balance + daily limit checked again at verify |
| POST | `/v1/customers/{id}/address` `{address, city}` | **OTP**; used after vision KYC |
| POST | `/v1/otp/{challenge_id}/verify` `{"code"}` | runs the action atomically |
| POST | `/v1/disputes` `{customer_id, account_no?, transaction_id?, category, description}` | complaint ticket, no OTP |
| GET | `/v1/dev/sms?phone=…` | demo mode only |

Errors: `404` not found or not yours, `409` conflict (already blocked, OTP already
used), `422` validation (bad IBAN, insufficient balance, daily limit),
`400` wrong OTP, `410` expired OTP, `423` OTP locked.

## Demo personas

| ID | Name | CNIC | Phone | Accounts | Story |
|---|---|---|---|---|---|
| C0001 | Ayesha Khan | 42101-1234567-2 | +923001234567 | 00010012345678 (current, PKR 225,000.50), 00010087654321 (savings) | ATM withdrawal of PKR 20,000 with no cash (complaint); one transfer processing, one completed; cards K0001, K0002 |
| C0002 | Bilal Ahmed | 35202-7654321-3 | +923211234567 | 00020011223344 (current) | a failed transfer; card K0003 |
| C0003 | Fatima Malik | 61101-2468024-6 | +923331234567 | 00030055667788 (Asaan) | low balance; card K0004 |

C0004 onwards are random, reproducible from `COREBANK_SEED`.

## Example: block a card

```bash
H='-H X-API-Key:dev-corebank-key -H X-Customer-Id:C0001'
curl -s $H -X POST localhost:8100/v1/cards/K0001/block -d '{"reason":"lost"}' \
     -H 'Content-Type: application/json'
# -> 202 {"status":"otp_required","challenge_id":"…","sent_to":"+92*******567","demo_code":"482913",…}
curl -s $H -X POST localhost:8100/v1/otp/<challenge_id>/verify -d '{"code":"482913"}' \
     -H 'Content-Type: application/json'
# -> 200 {"status":"completed","action":"block_card","message":"Your card ending 1234 is now blocked.",…}
```

## Configuration

| Variable | Default | |
|---|---|---|
| `COREBANK_DB_PATH` | `/data/corebank.db` | SQLite file (Docker volume) |
| `COREBANK_API_KEY` | empty (no auth) | set in production |
| `COREBANK_DEMO_MODE` | `true` | exposes OTP codes for the demo |
| `COREBANK_OTP_TTL` | `300` | seconds |
| `COREBANK_OTP_MAX_ATTEMPTS` | `3` | |
| `COREBANK_DAILY_LIMIT_PKR` | `500000` | |
| `COREBANK_SEED_CUSTOMERS` / `COREBANK_SEED` | `50` / `42` | seed size and RNG seed |

Re-seed: `make seed` (or `python -m app.seed --reset` in the container).

## Tests

```bash
cd corebank && ../.venv/bin/pytest
```
