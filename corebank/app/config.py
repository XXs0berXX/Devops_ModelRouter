"""Settings read from environment variables (read on every call, so tests can override)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


def _int(name: str, default: int):
    return field(default_factory=lambda: int(os.getenv(name, str(default))))


def _bool(name: str, default: bool):
    return field(
        default_factory=lambda: (
            os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}
        )
    )


@dataclass(frozen=True)
class Settings:
    db_path: str = _env("COREBANK_DB_PATH", "/data/corebank.db")
    # Shared secret the gateway sends in X-API-Key. Empty disables the check (local dev).
    api_key: str = _env("COREBANK_API_KEY", "")
    # Demo mode exposes the SMS outbox and returns OTP codes in responses so the
    # chat demo and integration tests can complete the OTP step. Off in real use.
    demo_mode: bool = _bool("COREBANK_DEMO_MODE", True)
    otp_ttl_seconds: int = _int("COREBANK_OTP_TTL", 300)
    otp_max_attempts: int = _int("COREBANK_OTP_MAX_ATTEMPTS", 3)
    daily_transfer_limit_pkr: int = _int("COREBANK_DAILY_LIMIT_PKR", 500_000)
    seed_customers: int = _int("COREBANK_SEED_CUSTOMERS", 50)
    seed: int = _int("COREBANK_SEED", 42)


def get_settings() -> Settings:
    return Settings()
