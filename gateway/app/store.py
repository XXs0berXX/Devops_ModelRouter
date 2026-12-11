"""The gateway's audit log and feedback, in Postgres (docs/contracts.md §7.1).

One `audit_log` row per /v1/chat message, keyed by the gateway's message_id, and
one `feedback` row per customer rating or agent correction (append-only: a
thumbs-down and a later correction of the same message are two rows).

Readers outside the gateway use these exact names:
- ml/feedback_io.py: the retrain loop (audit_log JOIN feedback)
- monitoring/evidently/drift_report.py: the nightly drift report
- the Agent console and Admin pages, through GET /v1/audit and GET /v1/handoffs

`message_text` is always the masked text (safe_text below). Raw customer text is
never stored.

SQLAlchemy Core, so the same code runs on Postgres in compose and on SQLite in
the unit tests. With no DATABASE_URL (a laptop without the database) there is no
store: chat still works and the console endpoints say so.
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    exists,
    insert,
    select,
)
from sqlalchemy.engine import Engine

from app.masking import MaskingFailed, mask

log = logging.getLogger(__name__)

# Stored instead of the message when masking cannot be proved complete.
WITHHELD = "<WITHHELD>"

metadata = MetaData()

audit_log = Table(
    "audit_log",
    metadata,
    Column("message_id", String(64), primary_key=True),
    Column("session_id", String(128)),
    Column("customer_id", String(32)),
    Column("message_text", Text, nullable=False),  # PII-masked, never raw
    Column("route", String(16), nullable=False, index=True),  # the final route
    Column("confidence", Float),  # the router's top probability
    Column("reason", String(128)),
    Column("masked", Boolean, nullable=False, default=False),
    Column("backend", String(16)),
    Column("model", String(128)),
    Column("router_version", String(128)),
    Column("policy_version", Integer),
    Column("latency_ms", Integer),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
)

feedback = Table(
    "feedback",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("message_id", String(64), nullable=False, index=True),
    Column("session_id", String(128)),
    Column("rating", String(8)),  # "up" | "down" | null
    Column("corrected_route", String(16)),  # an agent's correction, or null
    Column("created_at", DateTime(timezone=True), nullable=False),
)

AUDIT_FIELDS = (
    "message_id",
    "session_id",
    "customer_id",
    "message_text",
    "route",
    "confidence",
    "masked",
    "backend",
    "model",
    "router_version",
    "policy_version",
    "latency_ms",
    "created_at",
)
HANDOFF_FIELDS = (
    "message_id",
    "session_id",
    "customer_id",
    "message_text",
    "reason",
    "confidence",
    "created_at",
)


def now() -> datetime:
    return datetime.now(UTC)


def safe_text(message: str) -> str:
    """The message as it may be stored: masked, or withheld if masking fails."""
    try:
        return mask(message).text
    except MaskingFailed as exc:
        log.warning("masking failed, storing the message withheld: %s", exc)
        return WITHHELD


def _iso(value: datetime) -> str:
    if value.tzinfo is None:  # SQLite hands back naive datetimes; they were UTC
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _row(mapping: Any, fields: tuple[str, ...]) -> dict:
    out = {f: mapping[f] for f in fields}
    out["created_at"] = _iso(out["created_at"])
    return out


def engine_url(url: str) -> str:
    """postgresql:// means psycopg2 to SQLAlchemy; the gateway ships psycopg 3."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


class Store:
    def __init__(self, url: str) -> None:
        self.engine: Engine = create_engine(engine_url(url), pool_pre_ping=True)
        self._ready = False

    def _ensure(self) -> None:
        """Create the tables on first use, not at import: the gateway may start
        before Postgres is ready, and must still come up."""
        if not self._ready:
            metadata.create_all(self.engine, checkfirst=True)
            self._ready = True

    def record(self, row: dict) -> None:
        self._ensure()
        row = {"created_at": now(), **row}
        with self.engine.begin() as conn:
            conn.execute(insert(audit_log).values(**row))

    def exists(self, message_id: str) -> bool:
        self._ensure()
        with self.engine.connect() as conn:
            q = select(audit_log.c.message_id).where(audit_log.c.message_id == message_id)
            return conn.execute(q).first() is not None

    def add_feedback(
        self,
        message_id: str,
        session_id: str | None,
        rating: str | None,
        corrected_route: str | None,
    ) -> None:
        self._ensure()
        with self.engine.begin() as conn:
            conn.execute(
                insert(feedback).values(
                    message_id=message_id,
                    session_id=session_id,
                    rating=rating,
                    corrected_route=corrected_route,
                    created_at=now(),
                )
            )

    def audit(
        self,
        route: str | None = None,
        masked: bool | None = None,
        since: datetime | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """audit_log rows, newest first."""
        self._ensure()
        q = select(audit_log)
        if route is not None:
            q = q.where(audit_log.c.route == route)
        if masked is not None:
            q = q.where(audit_log.c.masked.is_(masked))
        if since is not None:
            # Stored times are UTC; a since without a zone is read as UTC too.
            since = since.replace(tzinfo=UTC) if since.tzinfo is None else since.astimezone(UTC)
            q = q.where(audit_log.c.created_at > since)
        q = q.order_by(audit_log.c.created_at.desc()).limit(limit)
        with self.engine.connect() as conn:
            return [_row(r, AUDIT_FIELDS) for r in conn.execute(q).mappings()]

    def open_handoffs(self) -> list[dict]:
        """Handed-off messages no agent has corrected yet, oldest first.

        A customer's rating alone does not resolve one; an agent's corrected_route does.
        """
        self._ensure()
        corrected = exists().where(
            feedback.c.message_id == audit_log.c.message_id,
            feedback.c.corrected_route.is_not(None),
        )
        q = (
            select(audit_log)
            .where(audit_log.c.route == "handoff", ~corrected)
            .order_by(audit_log.c.created_at.asc())
        )
        with self.engine.connect() as conn:
            return [_row(r, HANDOFF_FIELDS) for r in conn.execute(q).mappings()]


_store: Store | None = None


def get_store() -> Store | None:
    """The store for DATABASE_URL, made once; None when it is not set."""
    global _store
    if _store is None:
        url = os.getenv("DATABASE_URL")
        if url:
            _store = Store(url)
    return _store


def set_store(store: Store | None) -> None:
    """Tests point the gateway at their own database (or at none)."""
    global _store
    _store = store
