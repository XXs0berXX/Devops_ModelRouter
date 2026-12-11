"""Settings from environment variables (the same names Compose passes in)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

GatewayMode = Literal["http", "mock"]
# On a laptop: the folder monitoring/evidently/drift_report.py writes to by default.
LOCAL_DRIFT_DIR = Path(__file__).resolve().parents[2] / "monitoring" / "evidently" / "reports"


@dataclass(frozen=True)
class Settings:
    gateway_mode: GatewayMode
    gateway_url: str
    corebank_url: str
    corebank_api_key: str
    timeout_seconds: float
    drift_dir: str


def get_settings() -> Settings:
    """Read the environment on every call, so tests can monkeypatch it.

    GATEWAY_MODE=http (default) talks to the real gateway. GATEWAY_MODE=mock uses the
    in-memory MockGateway: laptop only, never set it on the VM.
    """
    mode = os.getenv("GATEWAY_MODE", "http").strip().lower()
    if mode not in ("http", "mock"):
        raise ValueError(f"GATEWAY_MODE must be 'http' or 'mock', not {mode!r}")
    return Settings(
        gateway_mode=mode,  # type: ignore[arg-type]
        gateway_url=os.getenv("GATEWAY_URL", "http://gateway:8000").rstrip("/"),
        corebank_url=os.getenv("COREBANK_URL", "http://corebank:8100").rstrip("/"),
        corebank_api_key=os.getenv("COREBANK_API_KEY", ""),
        timeout_seconds=float(os.getenv("FRONTEND_HTTP_TIMEOUT", "60")),
        # The drift-reports volume on the VM (/drift); the report folder on a laptop.
        drift_dir=os.getenv("DRIFT_DIR", str(LOCAL_DRIFT_DIR)),
    )
