"""One-time-password challenges for actions that change an account.

Nothing that moves money or changes customer data runs directly: the API
creates a challenge, "sends" a 6-digit code to the customer's phone (the SMS
outbox table), and the action only executes when the code is verified.
Codes are stored hashed, expire, and lock after too many wrong attempts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


class OTPError(Exception):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Challenge:
    id: str
    customer_id: str
    action: str
    params: dict
    code: str  # plaintext, only available at creation time
    expires_at: str


def _now() -> datetime:
    return datetime.now(UTC)


def _hash(challenge_id: str, code: str) -> str:
    return hashlib.sha256(f"{challenge_id}:{code}".encode()).hexdigest()


def create_challenge(
    conn: sqlite3.Connection,
    customer_id: str,
    phone: str,
    action: str,
    params: dict,
    ttl_seconds: int,
    description: str,
) -> Challenge:
    challenge_id = uuid.uuid4().hex
    code = f"{secrets.randbelow(10**6):06d}"
    now = _now()
    expires = (now + timedelta(seconds=ttl_seconds)).replace(microsecond=0).isoformat()
    conn.execute(
        "INSERT INTO otp_challenges (id, customer_id, action, params, code_hash, created_at,"
        " expires_at) VALUES (?,?,?,?,?,?,?)",
        (
            challenge_id,
            customer_id,
            action,
            json.dumps(params),
            _hash(challenge_id, code),
            now.replace(microsecond=0).isoformat(),
            expires,
        ),
    )
    conn.execute(
        "INSERT INTO sms_outbox (phone, message, created_at) VALUES (?,?,?)",
        (
            phone,
            f"Rahbar Bank: {code} is your OTP to {description}. "
            f"Valid for {ttl_seconds // 60} minutes. Never share it with anyone.",
            now.replace(microsecond=0).isoformat(),
        ),
    )
    return Challenge(challenge_id, customer_id, action, params, code, expires)


def verify_challenge(
    conn: sqlite3.Connection, challenge_id: str, code: str, max_attempts: int
) -> sqlite3.Row:
    """Check a code. Returns the challenge row on success, raises OTPError otherwise.

    The caller must run this inside a transaction together with executing the action,
    so a verified challenge can never be replayed.
    """
    row = conn.execute("SELECT * FROM otp_challenges WHERE id=?", (challenge_id,)).fetchone()
    if row is None:
        raise OTPError("not_found", "Unknown OTP challenge")
    if row["status"] != "pending":
        raise OTPError(row["status"], f"OTP challenge is already {row['status']}")
    if datetime.fromisoformat(row["expires_at"]) < _now():
        conn.execute("UPDATE otp_challenges SET status='expired' WHERE id=?", (challenge_id,))
        raise OTPError("expired", "OTP has expired; please start again")
    if not hmac.compare_digest(row["code_hash"], _hash(challenge_id, code.strip())):
        attempts = row["attempts"] + 1
        status = "locked" if attempts >= max_attempts else "pending"
        conn.execute(
            "UPDATE otp_challenges SET attempts=?, status=? WHERE id=?",
            (attempts, status, challenge_id),
        )
        if status == "locked":
            raise OTPError("locked", "Too many wrong attempts; the request was cancelled")
        raise OTPError("invalid", f"Wrong OTP, {max_attempts - attempts} attempt(s) left")
    return row


def complete_challenge(conn: sqlite3.Connection, challenge_id: str, result: dict) -> None:
    conn.execute(
        "UPDATE otp_challenges SET status='verified', result=? WHERE id=?",
        (json.dumps(result), challenge_id),
    )
