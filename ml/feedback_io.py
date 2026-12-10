"""Reading feedback and shadow logs from Postgres (or a CSV export), and
masking PII before any customer text is stored in the training data.

Table and column names follow docs/contracts.md §7 ("proposed by Rejaa, for Zarmeen to
review"): rows are keyed by the gateway's message_id (the id /v1/feedback already uses),
and feedback.rating ('up'/'down') is read as "thumbs" here. If the agreed schema
changes, change the three queries below and nothing else.
"""

from __future__ import annotations

import os
import re

import pandas as pd

# -> text, predicted_route, corrected_route (agent correction or null), thumbs ('up'/'down'/null)
FEEDBACK_SQL = """
SELECT a.message_text AS text, a.route AS predicted_route,
       f.corrected_route, f.rating AS thumbs, f.created_at
FROM audit_log a JOIN feedback f ON f.message_id = a.message_id
WHERE f.created_at > :since
"""

# -> created_at, predicted_route, confidence: recent live traffic, for drift (detect.py).
# audit_log.confidence = the router's top probability for the message.
TRAFFIC_SQL = """
SELECT a.created_at, a.route AS predicted_route, a.confidence
FROM audit_log a
WHERE a.created_at > :since AND a.confidence IS NOT NULL
ORDER BY a.created_at DESC
LIMIT :limit
"""

# -> text, production_route, challenger_route, label (agent correction or thumbs-up route)
SHADOW_SQL = """
SELECT a.message_text AS text, a.route AS production_route, s.challenger_route,
       COALESCE(f.corrected_route, CASE WHEN f.rating = 'up' THEN a.route END) AS label
FROM shadow_predictions s
JOIN audit_log a ON a.message_id = s.message_id
LEFT JOIN feedback f ON f.message_id = s.message_id
WHERE s.challenger_version = :version
"""


def read(sql: str, params: dict, csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        return pd.read_csv(csv_path)
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("set DATABASE_URL or pass a CSV export")
    from sqlalchemy import create_engine, text

    if url.startswith("postgresql://"):  # use psycopg 3, not the psycopg2 default
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    with create_engine(url).connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


# Training data must not hold raw customer PII (it is versioned and kept on disk).
# Same token style as the gateway's Presidio masking. Order matters: longest first.
_PII = [
    ("IBAN", re.compile(r"\bPK\d{2}\s?[A-Z]{4}(?:\s?\d){16}\b", re.IGNORECASE)),
    ("CARD", re.compile(r"\b(?:\d[ -]?){15,16}\b")),
    ("CNIC", re.compile(r"\b\d{5}[- ]?\d{7}[- ]?\d\b")),
    ("PHONE", re.compile(r"(?:\+92|0092|\b0)[ -]?3\d{2}[ -]?\d{7}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("ACCOUNT", re.compile(r"\b\d{10,14}\b")),
]


def mask_pii(text: str) -> str:
    for label, rx in _PII:
        text = rx.sub(f"<{label}>", text)
    return text
