"""What happens to a message after it is answered.

Three tables (docs/contracts.md §7.1), keyed by the gateway's own `message_id`:

  audit_log           one row per answered message. message_text is the MASKED text.
  feedback            thumbs from customers, route corrections from agents (§7.2).
  shadow_predictions  the challenger model's opinion, never acted on (§7.3).

Two rules this module exists to enforce:

1. **Raw customer text never reaches the database.** `message_text` is the masked
   text for every route, not only the cloud one. Rejaa's trainer masks again before
   training, but that is a second line of defence, not the first. If masking cannot
   be proved complete for a message, the stored text is a placeholder and the audit
   row still gets written - losing the row would be worse than losing the text.
2. **A broken database must not break the bank's chat.** Every write is best effort:
   it runs off the request path, it is wrapped, and a failure is logged and dropped.
   A customer asking about their balance does not care that the audit store is down,
   and an outage in Postgres must not become an outage in the gateway.

With `DATABASE_URL` unset the store is a no-op, which is how the gateway runs on a
laptop and how CI passes with no Postgres. Schema: `deploy/sql/001_audit.sql`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "deploy" / "sql" / "001_audit.sql"

# The routes an agent may correct a message to. Not vision: photos are routed by the
# gateway's hard rule, not by the text model, so "should have been vision" is not a
# label the router could ever learn (§7.2).
CORRECTABLE_ROUTES = ("slm", "rag", "llm", "handoff")


def new_message_id() -> str:
    """One id per message. Returned on every response, and the key of every table."""
    return f"m-{uuid.uuid4().hex[:12]}"


@dataclass
class AuditEntry:
    message_id: str
    route: str
    session_id: str | None = None
    customer_id: str | None = None
    message_text: str | None = None  # masked
    confidence: float | None = None
    reason: str | None = None
    masked: bool = False
    backend: str | None = None
    model: str | None = None
    router_version: str | None = None
    policy_version: int | None = None
    latency_ms: int | None = None


@dataclass
class FeedbackEntry:
    message_id: str
    session_id: str | None = None
    rating: str | None = None
    corrected_route: str | None = None


@dataclass
class ShadowEntry:
    message_id: str
    challenger_route: str | None = None
    challenger_version: str | None = None


INSERTS = {
    AuditEntry: """
        INSERT INTO audit_log (message_id, session_id, customer_id, message_text,
            route, confidence, reason, masked, backend, model, router_version,
            policy_version, latency_ms)
        VALUES (%(message_id)s, %(session_id)s, %(customer_id)s, %(message_text)s,
            %(route)s, %(confidence)s, %(reason)s, %(masked)s, %(backend)s, %(model)s,
            %(router_version)s, %(policy_version)s, %(latency_ms)s)
        ON CONFLICT (message_id) DO NOTHING
    """,
    FeedbackEntry: """
        INSERT INTO feedback (message_id, session_id, rating, corrected_route)
        VALUES (%(message_id)s, %(session_id)s, %(rating)s, %(corrected_route)s)
    """,
    ShadowEntry: """
        INSERT INTO shadow_predictions (message_id, challenger_route, challenger_version)
        VALUES (%(message_id)s, %(challenger_route)s, %(challenger_version)s)
    """,
}


@dataclass
class Store:
    """Writes rows, or quietly does nothing when there is no database."""

    url: str | None = field(default=None)
    enabled: bool = field(default=False)

    def connect(self):
        import psycopg

        return psycopg.connect(self.url, connect_timeout=5)

    def init(self) -> None:
        """Apply the schema if it is not there yet. Safe to run on every boot."""
        if not self.enabled:
            return
        try:
            with self.connect() as conn, conn.cursor() as cur:
                cur.execute(SCHEMA_FILE.read_text())
                conn.commit()
            log.info("audit store ready")
        except Exception as exc:  # noqa: BLE001
            log.error("audit schema could not be applied (%s); writes will be dropped", exc)
            self.enabled = False

    def write(self, entry) -> None:
        if not self.enabled:
            return
        sql = INSERTS[type(entry)]
        try:
            with self.connect() as conn, conn.cursor() as cur:
                cur.execute(sql, asdict(entry))
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            log.warning("audit write dropped (%s): %s", type(entry).__name__, exc)

    def query(self, sql: str, params: dict | None = None) -> list[dict]:
        """Read rows back for the console endpoints. [] when there is no database."""
        if not self.enabled:
            return []
        try:
            with self.connect() as conn, conn.cursor() as cur:
                cur.execute(sql, params or {})
                columns = [c.name for c in cur.description or []]
                return [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]
        except Exception as exc:  # noqa: BLE001
            log.warning("audit query failed: %s", exc)
            return []


def _build_store() -> Store:
    url = os.getenv("DATABASE_URL")
    if not url:
        log.info("DATABASE_URL is not set; audit rows will not be stored")
        return Store()
    try:
        import psycopg  # noqa: F401
    except ImportError:
        log.warning("psycopg is not installed; audit rows will not be stored")
        return Store()
    return Store(url=url, enabled=True)


store = _build_store()


def init() -> None:
    store.init()


async def record(entry) -> None:
    """Write a row without making the customer wait for it."""
    if not store.enabled:
        return
    try:
        await asyncio.to_thread(store.write, entry)
    except Exception as exc:  # noqa: BLE001
        log.warning("audit record failed: %s", exc)


async def query(sql: str, params: dict | None = None) -> list[dict]:
    if not store.enabled:
        return []
    return await asyncio.to_thread(store.query, sql, params)
