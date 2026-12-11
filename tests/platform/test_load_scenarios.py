"""The load test's pure helpers (tests/load/scenarios.py). Locust itself is not needed."""

import base64
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "load"))
import scenarios as sc  # noqa: E402

RNG = random.Random(7)


def test_every_route_has_messages_weight_and_budget():
    routes = {"slm", "rag", "llm", "vision", "handoff"}
    assert set(sc.MESSAGES) == routes
    assert set(sc.WEIGHTS) == routes
    assert set(sc.P95_BUDGET_MS) == routes
    assert all(sc.MESSAGES[r] for r in routes)


def test_cloud_and_vision_are_opt_in():
    assert sc.enabled_routes({}) == ["slm", "rag", "handoff"]
    assert sc.enabled_routes({"LOAD_ROUTES": "llm, slm,llm"}) == ["llm", "slm"]
    with pytest.raises(ValueError, match="bogus"):
        sc.enabled_routes({"LOAD_ROUTES": "slm,bogus"})


@pytest.mark.parametrize(
    ("host", "local"),
    [
        ("http://localhost:8000", True),
        ("http://127.0.0.1:8000", True),
        ("http://gateway:8000", True),
        ("localhost:8000", True),
        ("https://13-205-211-240.sslip.io", False),
        ("http://localhost.evil.com", False),
        ("", False),
    ],
)
def test_only_this_machine_without_permission(host, local):
    assert sc.is_local(host) is local
    assert sc.remote_allowed(host, {}) is local
    assert sc.remote_allowed(host, {"LOAD_ALLOW_REMOTE": "1"}) is True


def test_chat_body_matches_the_contract():
    body = sc.chat_body("slm", RNG, "s-1")
    assert body["message"] in sc.MESSAGES["slm"]
    assert body["customer_id"] in sc.CUSTOMERS
    assert body["session_id"] == "s-1"
    assert body["has_image"] is False
    assert "image_b64" not in body
    assert sc.chat_body("rag", RNG)["session_id"]  # a fresh one when not given


def test_vision_body_carries_a_small_synthetic_image():
    body = sc.chat_body("vision", RNG)
    assert body["has_image"] is True
    raw = base64.b64decode(body["image_b64"])
    assert raw[:2] == b"\xff\xd8"  # JPEG
    assert len(raw) < 4 * 1024 * 1024  # the contract's photo limit


def test_budgets_can_be_overridden_per_route():
    b = sc.budgets({"LOAD_P95_RAG_MS": "12000"})
    assert b["rag"] == 12000
    assert b["slm"] == sc.P95_BUDGET_MS["slm"]


def result(route="slm", requests=100, failures=0, p95=500.0):
    return sc.RouteResult(route, requests, failures, p50_ms=100, p95_ms=p95, p99_ms=p95)


def test_problems_flags_slow_failing_and_silent_routes():
    budget = {"slm": 1000, "rag": 1000}
    assert sc.problems([result()], budget) == []
    assert sc.problems([result(failures=1)], budget) == []  # 1% is allowed
    issues = sc.problems(
        [result(failures=2), result("rag", p95=1500), result("handoff", requests=0)], budget
    )
    assert issues == [
        "slm: 2.0% errors (max 1%)",
        "rag: p95 1500 ms over the 1000 ms budget",
        "handoff: no requests were sent",
    ]


def test_table_has_one_row_per_route():
    out = sc.table([result(), result("rag")], {"slm": 8000, "rag": 20000}, {"rag": 3})
    lines = out.splitlines()
    assert len(lines) == 4
    assert lines[2].split() == ["slm", "100", "0", "100", "500", "500", "8000", "0"]
    assert lines[3].split()[-1] == "3"
