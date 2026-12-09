"""Rahbar Bank mock core-banking API.

The SLM route calls this API to read balances, cards, transactions and transfer
status. Anything that changes an account (block card, transfer, address update)
returns HTTP 202 with an OTP challenge and only runs after
POST /v1/otp/{challenge_id}/verify.

Callers authenticate with the X-API-Key header. The gateway also sends
X-Customer-Id for the logged-in customer: when present, every lookup is limited to
that customer's own records.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from . import __version__
from .config import Settings, get_settings
from .db import connect, transaction
from .identifiers import BANK_CODE, is_valid_iban, mask_pan, mask_phone
from .otp import OTPError, complete_challenge, create_challenge, verify_challenge
from .schemas import (
    SMS,
    Account,
    ActionResult,
    AddressUpdateRequest,
    Balance,
    BlockCardRequest,
    Card,
    Customer,
    Dispute,
    DisputeRequest,
    Health,
    OTPRequired,
    OTPVerifyRequest,
    Transaction,
    Transfer,
    TransferRequest,
)
from .seed import ensure_seeded

REQUESTS = Counter("corebank_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram("corebank_request_seconds", "Request latency", ["route"])
OTP_EVENTS = Counter("corebank_otp_events_total", "OTP challenges", ["action", "outcome"])


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _money(paisa: int) -> float:
    return round(paisa / 100, 2)


# ------------------------------------------------------------------ app & deps
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    conn = connect(settings.db_path)
    ensure_seeded(conn, settings.seed_customers, settings.seed)
    conn.close()
    yield


app = FastAPI(
    title="Rahbar Bank mock core banking",
    version=__version__,
    description="Synthetic core-banking API for the ModelRoute demo. No real customer data.",
    lifespan=lifespan,
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")
    LATENCY.labels(path).observe(time.perf_counter() - start)
    REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    return response


def get_db(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[sqlite3.Connection]:
    conn = connect(settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key")


def customer_scope(x_customer_id: Annotated[str | None, Header()] = None) -> str | None:
    return x_customer_id


DB = Annotated[sqlite3.Connection, Depends(get_db)]
Scope = Annotated[str | None, Depends(customer_scope)]
Conf = Annotated[Settings, Depends(get_settings)]
v1 = [Depends(require_api_key)]


def _check_scope(scope: str | None, owner: str) -> None:
    # Same 404 as a missing record, so callers cannot probe for other customers' data.
    if scope is not None and scope != owner:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")


def _audit(conn, customer_id, action, target, outcome, detail=None) -> None:
    conn.execute(
        "INSERT INTO audit_events (ts, customer_id, action, target, outcome, detail)"
        " VALUES (?,?,?,?,?,?)",
        (_now(), customer_id, action, target, outcome, json.dumps(detail) if detail else None),
    )


# ------------------------------------------------------------------ lookups
def _get_customer(conn, customer_id: str, scope: str | None) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Customer not found")
    _check_scope(scope, row["id"])
    return row


def _get_account(conn, account_no: str, scope: str | None) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM accounts WHERE account_no=?", (account_no,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Account not found")
    _check_scope(scope, row["customer_id"])
    return row


def _get_card(conn, card_id: str, scope: str | None) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Card not found")
    _check_scope(scope, row["customer_id"])
    return row


def _account(row) -> Account:
    skip = ("balance_paisa", "opened_at")
    return Account(
        **{k: row[k] for k in row.keys() if k not in skip},  # noqa: SIM118 (sqlite Row)
        balance=_money(row["balance_paisa"]),
    )


def _card(row) -> Card:
    return Card(
        id=row["id"],
        account_no=row["account_no"],
        masked_pan=mask_pan(row["pan"]),
        last4=row["pan"][-4:],
        network=row["network"],
        status=row["status"],
        expiry=row["expiry"],
        blocked_reason=row["blocked_reason"],
        blocked_at=row["blocked_at"],
    )


def _transfer(row) -> Transfer:
    return Transfer(
        id=row["id"],
        from_account=row["from_account"],
        to_iban=row["to_iban"],
        beneficiary_name=row["beneficiary_name"],
        amount=_money(row["amount_paisa"]),
        status=row["status"],
        status_detail=row["status_detail"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


@app.get("/health", response_model=Health, tags=["ops"])
def health(conn: DB) -> Health:
    count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    return Health(status="ok", version=__version__, customers=count)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/customers/lookup", response_model=Customer, dependencies=v1, tags=["customers"])
def lookup_customer(
    conn: DB,
    scope: Scope,
    cnic: str | None = None,
    phone: str | None = None,
    account_no: str | None = None,
) -> Customer:
    """Find a customer by exactly one of CNIC, phone or account number."""
    given = [(k, v) for k, v in (("cnic", cnic), ("phone", phone), ("account_no", account_no)) if v]
    if len(given) != 1:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Give exactly one of cnic, phone, " "account_no"
        )
    key, value = given[0]
    if key == "account_no":
        row = conn.execute(
            "SELECT c.* FROM customers c JOIN accounts a ON a.customer_id=c.id"
            " WHERE a.account_no=?",
            (value,),
        ).fetchone()
    else:
        row = conn.execute(f"SELECT * FROM customers WHERE {key}=?", (value,)).fetchone()  # noqa: S608
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Customer not found")
    _check_scope(scope, row["id"])
    return Customer(**dict(row))


@app.get(
    "/v1/customers/{customer_id}", response_model=Customer, dependencies=v1, tags=["customers"]
)
def get_customer(customer_id: str, conn: DB, scope: Scope) -> Customer:
    row = _get_customer(conn, customer_id, scope)
    return Customer(**{k: row[k] for k in Customer.model_fields})


@app.get(
    "/v1/customers/{customer_id}/accounts",
    response_model=list[Account],
    dependencies=v1,
    tags=["accounts"],
)
def list_accounts(customer_id: str, conn: DB, scope: Scope) -> list[Account]:
    _get_customer(conn, customer_id, scope)
    rows = conn.execute(
        "SELECT * FROM accounts WHERE customer_id=? ORDER BY opened_at", (customer_id,)
    ).fetchall()
    return [_account(r) for r in rows]


@app.get(
    "/v1/customers/{customer_id}/cards", response_model=list[Card], dependencies=v1, tags=["cards"]
)
def list_cards(customer_id: str, conn: DB, scope: Scope) -> list[Card]:
    _get_customer(conn, customer_id, scope)
    rows = conn.execute(
        "SELECT * FROM cards WHERE customer_id=? ORDER BY id", (customer_id,)
    ).fetchall()
    return [_card(r) for r in rows]


@app.get(
    "/v1/customers/{customer_id}/transfers",
    response_model=list[Transfer],
    dependencies=v1,
    tags=["transfers"],
)
def list_transfers(
    customer_id: str, conn: DB, scope: Scope, limit: Annotated[int, Query(ge=1, le=50)] = 10
) -> list[Transfer]:
    _get_customer(conn, customer_id, scope)
    rows = conn.execute(
        "SELECT * FROM transfers WHERE customer_id=? ORDER BY created_at DESC" " LIMIT ?",
        (customer_id, limit),
    ).fetchall()
    return [_transfer(r) for r in rows]


@app.get(
    "/v1/accounts/{account_no}/balance", response_model=Balance, dependencies=v1, tags=["accounts"]
)
def get_balance(account_no: str, conn: DB, scope: Scope) -> Balance:
    row = _get_account(conn, account_no, scope)
    bal = _money(row["balance_paisa"])
    return Balance(
        account_no=account_no,
        currency=row["currency"],
        balance=bal,
        available_balance=bal if row["status"] == "active" else 0.0,
        as_of=_now(),
    )


@app.get(
    "/v1/accounts/{account_no}/transactions",
    response_model=list[Transaction],
    dependencies=v1,
    tags=["accounts"],
)
def list_transactions(
    account_no: str, conn: DB, scope: Scope, limit: Annotated[int, Query(ge=1, le=100)] = 10
) -> list[Transaction]:
    _get_account(conn, account_no, scope)
    rows = conn.execute(
        "SELECT * FROM transactions WHERE account_no=? ORDER BY ts DESC, id DESC" " LIMIT ?",
        (account_no, limit),
    ).fetchall()
    return [
        Transaction(
            id=r["id"],
            ts=r["ts"],
            description=r["description"],
            channel=r["channel"],
            amount=_money(r["amount_paisa"]),
            balance_after=_money(r["balance_after_paisa"]),
            status=r["status"],
            reference=r["reference"],
        )
        for r in rows
    ]


@app.get("/v1/cards/{card_id}", response_model=Card, dependencies=v1, tags=["cards"])
def get_card(card_id: str, conn: DB, scope: Scope) -> Card:
    return _card(_get_card(conn, card_id, scope))


@app.get(
    "/v1/transfers/{transfer_id}", response_model=Transfer, dependencies=v1, tags=["transfers"]
)
def get_transfer(transfer_id: str, conn: DB, scope: Scope) -> Transfer:
    row = conn.execute("SELECT * FROM transfers WHERE id=?", (transfer_id,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Transfer not found")
    _check_scope(scope, row["customer_id"])
    return _transfer(row)


# ------------------------------------------------------------------ OTP-protected actions
def _challenge(
    conn, settings: Settings, customer_id: str, action: str, params: dict, description: str
) -> JSONResponse:
    phone = conn.execute("SELECT phone FROM customers WHERE id=?", (customer_id,)).fetchone()[
        "phone"
    ]
    with transaction(conn):
        ch = create_challenge(
            conn, customer_id, phone, action, params, settings.otp_ttl_seconds, description
        )
        _audit(conn, customer_id, action, params.get("target"), "otp_sent")
    OTP_EVENTS.labels(action, "sent").inc()
    body = OTPRequired(
        challenge_id=ch.id,
        action=action,
        sent_to=mask_phone(phone),
        expires_at=ch.expires_at,
        message=f"An OTP has been sent to {mask_phone(phone)}. Share it to {description}.",
        demo_code=ch.code if settings.demo_mode else None,
    )
    return JSONResponse(body.model_dump(), status_code=status.HTTP_202_ACCEPTED)


@app.post(
    "/v1/cards/{card_id}/block",
    response_model=OTPRequired,
    status_code=202,
    dependencies=v1,
    tags=["cards"],
)
def block_card(
    card_id: str, body: BlockCardRequest, conn: DB, scope: Scope, settings: Conf
) -> JSONResponse:
    card = _get_card(conn, card_id, scope)
    if card["status"] == "blocked":
        raise HTTPException(status.HTTP_409_CONFLICT, "Card is already blocked")
    return _challenge(
        conn,
        settings,
        card["customer_id"],
        "block_card",
        {"target": card_id, "card_id": card_id, "reason": body.reason},
        f"block your card ending {card['pan'][-4:]}",
    )


@app.post(
    "/v1/cards/{card_id}/unblock",
    response_model=OTPRequired,
    status_code=202,
    dependencies=v1,
    tags=["cards"],
)
def unblock_card(card_id: str, conn: DB, scope: Scope, settings: Conf) -> JSONResponse:
    card = _get_card(conn, card_id, scope)
    if card["status"] != "blocked":
        raise HTTPException(status.HTTP_409_CONFLICT, "Card is not blocked")
    if card["blocked_reason"] in ("lost", "stolen"):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Lost or stolen cards cannot be unblocked; request a replacement",
        )
    return _challenge(
        conn,
        settings,
        card["customer_id"],
        "unblock_card",
        {"target": card_id, "card_id": card_id},
        f"unblock your card ending {card['pan'][-4:]}",
    )


def _check_transfer_allowed(
    conn, settings: Settings, from_account: str, amount_paisa: int
) -> sqlite3.Row:
    acc = conn.execute("SELECT * FROM accounts WHERE account_no=?", (from_account,)).fetchone()
    if acc["status"] != "active":
        raise HTTPException(status.HTTP_409_CONFLICT, f"Account is {acc['status']}")
    if acc["balance_paisa"] < amount_paisa:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Insufficient balance")
    today = datetime.now(UTC).date().isoformat()
    sent_today = conn.execute(
        "SELECT COALESCE(SUM(amount_paisa),0) FROM transfers WHERE from_account=?"
        " AND status IN ('processing','completed') AND created_at >= ?",
        (from_account, today),
    ).fetchone()[0]
    if sent_today + amount_paisa > settings.daily_transfer_limit_pkr * 100:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Daily transfer limit of PKR {settings.daily_transfer_limit_pkr:,}" " exceeded",
        )
    return acc


@app.post(
    "/v1/transfers",
    response_model=OTPRequired,
    status_code=202,
    dependencies=v1,
    tags=["transfers"],
)
def create_transfer(body: TransferRequest, conn: DB, scope: Scope, settings: Conf) -> JSONResponse:
    acc = _get_account(conn, body.from_account, scope)
    iban = body.to_iban.replace(" ", "").upper()
    if not is_valid_iban(iban):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Invalid IBAN")
    if iban == acc["iban"]:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, "Cannot transfer to the same account"
        )
    amount_paisa = round(body.amount * 100)
    _check_transfer_allowed(conn, settings, body.from_account, amount_paisa)
    return _challenge(
        conn,
        settings,
        acc["customer_id"],
        "transfer",
        {
            "target": body.from_account,
            "from_account": body.from_account,
            "to_iban": iban,
            "beneficiary_name": body.beneficiary_name,
            "amount_paisa": amount_paisa,
        },
        f"send PKR {body.amount:,.2f} to {body.beneficiary_name}",
    )


@app.post(
    "/v1/customers/{customer_id}/address",
    response_model=OTPRequired,
    status_code=202,
    dependencies=v1,
    tags=["customers"],
)
def update_address(
    customer_id: str, body: AddressUpdateRequest, conn: DB, scope: Scope, settings: Conf
) -> JSONResponse:
    _get_customer(conn, customer_id, scope)
    return _challenge(
        conn,
        settings,
        customer_id,
        "update_address",
        {"target": customer_id, "address": body.address, "city": body.city},
        "update your registered address",
    )


@app.post(
    "/v1/disputes", response_model=Dispute, status_code=201, dependencies=v1, tags=["disputes"]
)
def create_dispute(body: DisputeRequest, conn: DB, scope: Scope) -> Dispute:
    """Log a complaint ticket. Does not move money, so no OTP is needed."""
    _get_customer(conn, body.customer_id, scope)
    if body.account_no:
        acc = _get_account(conn, body.account_no, scope)
        if acc["customer_id"] != body.customer_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Account not found")
    if body.transaction_id is not None:
        txn = conn.execute(
            "SELECT t.id FROM transactions t JOIN accounts a"
            " ON a.account_no=t.account_no WHERE t.id=? AND a.customer_id=?",
            (body.transaction_id, body.customer_id),
        ).fetchone()
        if txn is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Transaction not found")
    dispute_id = f"CMP{datetime.now(UTC):%y%m%d}{uuid.uuid4().hex[:6].upper()}"
    with transaction(conn):
        conn.execute(
            "INSERT INTO disputes VALUES (?,?,?,?,?,?, 'open', ?)",
            (
                dispute_id,
                body.customer_id,
                body.account_no,
                body.transaction_id,
                body.category,
                body.description,
                _now(),
            ),
        )
        _audit(conn, body.customer_id, "create_dispute", dispute_id, "completed")
    row = conn.execute("SELECT * FROM disputes WHERE id=?", (dispute_id,)).fetchone()
    return Dispute(**dict(row))


# ------------------------------------------------------------------ action executors
def _do_block_card(conn, settings, p: dict) -> tuple[str, dict]:
    card = conn.execute("SELECT * FROM cards WHERE id=?", (p["card_id"],)).fetchone()
    if card["status"] == "blocked":
        raise HTTPException(status.HTTP_409_CONFLICT, "Card is already blocked")
    conn.execute(
        "UPDATE cards SET status='blocked', blocked_reason=?, blocked_at=? WHERE id=?",
        (p["reason"], _now(), p["card_id"]),
    )
    return (
        f"Your card ending {card['pan'][-4:]} is now blocked.",
        {"card_id": p["card_id"], "card_status": "blocked"},
    )


def _do_unblock_card(conn, settings, p: dict) -> tuple[str, dict]:
    card = conn.execute("SELECT * FROM cards WHERE id=?", (p["card_id"],)).fetchone()
    conn.execute(
        "UPDATE cards SET status='active', blocked_reason=NULL, blocked_at=NULL" " WHERE id=?",
        (p["card_id"],),
    )
    return (
        f"Your card ending {card['pan'][-4:]} is active again.",
        {"card_id": p["card_id"], "card_status": "active"},
    )


def _do_transfer(conn, settings, p: dict) -> tuple[str, dict]:
    amount = p["amount_paisa"]
    acc = _check_transfer_allowed(conn, settings, p["from_account"], amount)  # re-check now
    now = _now()
    new_balance = acc["balance_paisa"] - amount
    transfer_id = f"TRF{datetime.now(UTC):%y%m%d}{uuid.uuid4().hex[:6].upper()}"
    internal = conn.execute("SELECT * FROM accounts WHERE iban=?", (p["to_iban"],)).fetchone()
    conn.execute(
        "UPDATE accounts SET balance_paisa=? WHERE account_no=?", (new_balance, p["from_account"])
    )
    conn.execute(
        "INSERT INTO transactions (account_no, ts, description, channel, amount_paisa,"
        " balance_after_paisa, status, reference) VALUES (?,?,?,?,?,?, 'posted', ?)",
        (
            p["from_account"],
            now,
            f"FUNDS TRANSFER TO {p['beneficiary_name'].upper()}",
            "IBFT",
            -amount,
            new_balance,
            transfer_id,
        ),
    )
    if internal is not None:  # Rahbar-to-Rahbar: credit instantly
        credited = internal["balance_paisa"] + amount
        conn.execute(
            "UPDATE accounts SET balance_paisa=? WHERE account_no=?",
            (credited, internal["account_no"]),
        )
        conn.execute(
            "INSERT INTO transactions (account_no, ts, description, channel, amount_paisa,"
            " balance_after_paisa, status, reference) VALUES (?,?,?,?,?,?, 'posted', ?)",
            (
                internal["account_no"],
                now,
                "FUNDS TRANSFER RECEIVED",
                "IBFT",
                amount,
                credited,
                transfer_id,
            ),
        )
        state, detail = "completed", "Credited to beneficiary"
    else:
        state, detail = "processing", "Sent via IBFT, awaiting beneficiary bank confirmation"
    conn.execute(
        "INSERT INTO transfers VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            transfer_id,
            acc["customer_id"],
            p["from_account"],
            p["to_iban"],
            p["beneficiary_name"],
            amount,
            state,
            detail,
            now,
            now,
        ),
    )
    return (
        f"PKR {amount / 100:,.2f} sent to {p['beneficiary_name']}. Reference "
        f"{transfer_id} ({state}).",
        {"transfer_id": transfer_id, "transfer_status": state, "new_balance": _money(new_balance)},
    )


def _do_update_address(conn, settings, p: dict) -> tuple[str, dict]:
    conn.execute(
        "UPDATE customers SET address=?, city=? WHERE id=?", (p["address"], p["city"], p["target"])
    )
    return (
        "Your registered address has been updated.",
        {"customer_id": p["target"], "address": p["address"], "city": p["city"]},
    )


EXECUTORS: dict[str, Callable[[sqlite3.Connection, Settings, dict], tuple[str, dict]]] = {
    "block_card": _do_block_card,
    "unblock_card": _do_unblock_card,
    "transfer": _do_transfer,
    "update_address": _do_update_address,
}

OTP_HTTP = {"not_found": 404, "invalid": 400, "expired": 410, "locked": 423, "verified": 409}


@app.post(
    "/v1/otp/{challenge_id}/verify", response_model=ActionResult, dependencies=v1, tags=["otp"]
)
def verify_otp(
    challenge_id: str, body: OTPVerifyRequest, conn: DB, scope: Scope, settings: Conf
) -> ActionResult:
    """Confirm a pending action with its OTP. The action runs in the same transaction."""
    owner = conn.execute(
        "SELECT customer_id, action FROM otp_challenges WHERE id=?", (challenge_id,)
    ).fetchone()
    if owner is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown OTP challenge")
    _check_scope(scope, owner["customer_id"])
    action = owner["action"]
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = verify_challenge(conn, challenge_id, body.code, settings.otp_max_attempts)
        params = json.loads(row["params"])
        message, data = EXECUTORS[action](conn, settings, params)
        complete_challenge(conn, challenge_id, data)
        _audit(conn, row["customer_id"], action, params.get("target"), "completed", data)
        conn.execute("COMMIT")
    except OTPError as e:
        # Keep the attempt counter / lock / expiry, which verify_challenge just wrote.
        _audit(conn, owner["customer_id"], action, challenge_id, f"otp_{e.status}")
        conn.execute("COMMIT")
        OTP_EVENTS.labels(action, e.status).inc()
        raise HTTPException(OTP_HTTP.get(e.status, 400), e.message) from e
    except HTTPException:
        conn.execute("ROLLBACK")
        OTP_EVENTS.labels(action, "rejected").inc()
        raise
    except Exception:
        conn.execute("ROLLBACK")
        raise
    OTP_EVENTS.labels(action, "verified").inc()
    return ActionResult(action=action, message=message, data=data)


# ------------------------------------------------------------------ demo helpers
@app.get("/v1/dev/sms", response_model=list[SMS], dependencies=v1, tags=["demo"])
def sms_outbox(
    conn: DB, settings: Conf, phone: str, limit: Annotated[int, Query(ge=1, le=20)] = 5
) -> list[SMS]:
    """The mock SMS gateway: messages "sent" to a phone. Only available in demo mode."""
    if not settings.demo_mode:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    rows = conn.execute(
        "SELECT phone, message, created_at FROM sms_outbox WHERE phone=?"
        " ORDER BY id DESC LIMIT ?",
        (phone, limit),
    ).fetchall()
    return [SMS(**dict(r)) for r in rows]


@app.get("/v1/bank", dependencies=v1, tags=["demo"])
def bank_info() -> dict:
    return {"name": "Rahbar Bank", "bank_code": BANK_CODE, "synthetic": True}
