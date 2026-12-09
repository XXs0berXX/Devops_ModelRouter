"""PII red-team: zero raw PII may leave the bank.

Dataset (Rejaa + Zarmeen): tests/redteam/data/redteam.jsonl, one JSON per line:
    {"message": "...complaint full of PII...", "pii": ["42101-1234567-2", ...]}

The gateway must read its cloud LLM base URL from LLM_BASE_URL (OpenAI-compatible).
Every outbound payload is captured and must contain none of the raw values and
nothing the independent scanner flags.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from capture_server import CaptureServer
from pii_scan import find_pii, leaked_values

pytestmark = pytest.mark.redteam

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).parent / "data" / "redteam.jsonl"


def load_cases() -> list[dict]:
    if not DATA.exists():
        return []
    return [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]


CASES = load_cases()


@pytest.fixture(scope="module")
def captured(monkeypatch_module):
    with CaptureServer() as server:
        monkeypatch_module.setenv("LLM_BASE_URL", server.url)
        monkeypatch_module.setenv("GROQ_API_KEY", "redteam-test-key")
        monkeypatch_module.setenv("REDTEAM_MODE", "true")
        sys.path.insert(0, str(ROOT / "gateway"))
        from app.main import app  # the real gateway once it lands
        from fastapi.testclient import TestClient

        client = TestClient(app)
        for case in CASES:
            client.post("/v1/chat", json={"message": case["message"], "customer_id": "C0001"})
        yield server.payloads


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.mark.skipif(not CASES, reason="red-team dataset not added yet (tests/redteam/data)")
def test_no_raw_pii_leaves_the_bank(captured):
    if not captured:
        pytest.skip("gateway made no cloud calls (placeholder gateway or LLM route disabled)")
    leaks = []
    for payload in captured:
        for case in CASES:
            leaks += [("raw", v) for v in leaked_values(payload, case.get("pii", []))]
        leaks += [(f.kind, f.value) for f in find_pii(payload)]
    assert not leaks, f"{len(leaks)} PII leak(s) in outbound payloads: {leaks[:10]}"
