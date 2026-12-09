"""SQLite schema and connection helpers."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id           TEXT PRIMARY KEY,
    full_name    TEXT NOT NULL,
    cnic         TEXT NOT NULL UNIQUE,
    phone        TEXT NOT NULL,
    email        TEXT NOT NULL,
    date_of_birth TEXT NOT NULL,
    address      TEXT NOT NULL,
    city         TEXT NOT NULL,
    kyc_status   TEXT NOT NULL DEFAULT 'verified',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    account_no   TEXT PRIMARY KEY,
    iban         TEXT NOT NULL UNIQUE,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    type         TEXT NOT NULL,
    currency     TEXT NOT NULL DEFAULT 'PKR',
    balance_paisa INTEGER NOT NULL,
    status       TEXT NOT NULL DEFAULT 'active',
    branch_code  TEXT NOT NULL,
    opened_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cards (
    id           TEXT PRIMARY KEY,
    account_no   TEXT NOT NULL REFERENCES accounts(account_no),
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    pan          TEXT NOT NULL UNIQUE,
    network      TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'active',
    expiry       TEXT NOT NULL,
    blocked_reason TEXT,
    blocked_at   TEXT
);

CREATE TABLE IF NOT EXISTS transactions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    account_no   TEXT NOT NULL REFERENCES accounts(account_no),
    ts           TEXT NOT NULL,
    description  TEXT NOT NULL,
    channel      TEXT NOT NULL,
    amount_paisa INTEGER NOT NULL,
    balance_after_paisa INTEGER NOT NULL,
    status       TEXT NOT NULL DEFAULT 'posted',
    reference    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_txn_account_ts ON transactions(account_no, ts DESC);

CREATE TABLE IF NOT EXISTS transfers (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    from_account TEXT NOT NULL REFERENCES accounts(account_no),
    to_iban      TEXT NOT NULL,
    beneficiary_name TEXT NOT NULL,
    amount_paisa INTEGER NOT NULL,
    status       TEXT NOT NULL,
    status_detail TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS disputes (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    account_no   TEXT,
    transaction_id INTEGER,
    category     TEXT NOT NULL,
    description  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'open',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS otp_challenges (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    action       TEXT NOT NULL,
    params       TEXT NOT NULL,
    code_hash    TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending',
    attempts     INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL,
    expires_at   TEXT NOT NULL,
    result       TEXT
);

CREATE TABLE IF NOT EXISTS sms_outbox (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    phone        TEXT NOT NULL,
    message      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    customer_id  TEXT,
    action       TEXT NOT NULL,
    target       TEXT,
    outcome      TEXT NOT NULL,
    detail       TEXT
);
"""


def connect(db_path: str) -> sqlite3.Connection:
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    if db_path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)


def drop_all(conn: sqlite3.Connection) -> None:
    tables = [
        "audit_events",
        "sms_outbox",
        "otp_challenges",
        "disputes",
        "transfers",
        "transactions",
        "cards",
        "accounts",
        "customers",
    ]
    for t in tables:
        conn.execute(f"DROP TABLE IF EXISTS {t}")  # noqa: S608 - fixed table names


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Explicit BEGIN IMMEDIATE ... COMMIT so balance updates are atomic."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")
