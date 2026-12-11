"""What the load test sends and how it judges the result. Pure Python, no Locust.

Kept apart from locustfile.py so CI can test it without installing Locust
(tests/platform/test_load_scenarios.py).
"""

from __future__ import annotations

import base64
import os
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]

# Synthetic customers seeded by corebank (same as the frontend's PERSONAS).
CUSTOMERS: tuple[str, ...] = ("C0001", "C0002", "C0003")

# Messages a customer would plausibly send, grouped by the route we expect.
# The expected route is a label for the report, not a pass/fail check: with the real
# router a different route is a routing question, not a load failure.
MESSAGES: dict[str, tuple[str, ...]] = {
    "slm": (
        "What is my balance?",
        "Show my last statement please",
        "How much did I spend on my card this month?",
        "What is the balance in my savings account?",
    ),
    "rag": (
        "What are the fees for an Islamic savings account?",
        "What are the ATM charges at another bank?",
        "What is the profit rate on the savings account?",
        "What are the terms for a debit card replacement?",
    ),
    "llm": (
        "Money was debited from my account but no cash came out of the ATM",
        "I want to complain, the branch staff were rude to me",
        "There is a fraud transaction on my card that I did not make",
    ),
    "handoff": (
        "I want to talk to a real person",
        "Please connect me to an agent",
        "I need to speak to a manager about my loan",
    ),
    "vision": ("Please read this bill", "Here is my CNIC for the address change"),
}

# Relative share of traffic. slm and rag are most of a bank's support chat.
WEIGHTS: dict[str, int] = {"slm": 5, "rag": 3, "handoff": 1, "llm": 1, "vision": 1}

# Off unless asked for: llm calls a paid cloud API (with rate limits) and vision takes
# ~50 s per image on the VM's CPU, so either would dominate a short run.
OPT_IN: frozenset[str] = frozenset({"llm", "vision"})

# First-pass p95 budgets in ms, from Ali's benchmarks with headroom for queueing
# (docs/ali-backends.md: SLM ~1 s on GPU, RAG ~14 s and vision ~50 s on CPU).
# Override with LOAD_P95_<ROUTE>_MS once the first VM run gives real numbers.
P95_BUDGET_MS: dict[str, int] = {
    "handoff": 1_000,
    "slm": 8_000,
    "rag": 20_000,
    "llm": 8_000,
    "vision": 90_000,
}
MAX_FAIL_RATIO = 0.01  # more than 1% errors on any route fails the run

VISION_IMAGE = ROOT / "backends" / "eval" / "vision" / "id_04.jpg"  # synthetic, ~45 KB

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "gateway"})  # noqa: S104


def request_name(route: str) -> str:
    """The name Locust groups stats by: one row per route in the report."""
    return f"chat {route}"


def enabled_routes(env: dict[str, str] | None = None) -> list[str]:
    """Routes in this run. LOAD_ROUTES (comma list) overrides; opt-in routes need naming."""
    env = dict(os.environ) if env is None else env
    raw = env.get("LOAD_ROUTES", "").strip()
    if not raw:
        return [r for r in WEIGHTS if r not in OPT_IN]
    routes = [r.strip() for r in raw.split(",") if r.strip()]
    unknown = sorted(set(routes) - set(WEIGHTS))
    if unknown:
        raise ValueError(f"Unknown route(s) in LOAD_ROUTES: {', '.join(unknown)}")
    return list(dict.fromkeys(routes))


def budgets(env: dict[str, str] | None = None) -> dict[str, int]:
    env = dict(os.environ) if env is None else env
    out = dict(P95_BUDGET_MS)
    for route in out:
        value = env.get(f"LOAD_P95_{route.upper()}_MS")
        if value:
            out[route] = int(value)
    return out


def is_local(host: str) -> bool:
    name = urlparse(host if "//" in host else f"//{host}").hostname or ""
    return name in LOCAL_HOSTS


def remote_allowed(host: str, env: dict[str, str] | None = None) -> bool:
    """A run against anything but this machine needs LOAD_ALLOW_REMOTE=1 (and the team's OK)."""
    env = dict(os.environ) if env is None else env
    return is_local(host) or env.get("LOAD_ALLOW_REMOTE") == "1"


def chat_body(route: str, rng: random.Random, session_id: str | None = None) -> dict:
    """A /v1/chat request (docs/contracts.md §1) for a message we expect on `route`."""
    body: dict = {
        "message": rng.choice(MESSAGES[route]),
        "customer_id": rng.choice(CUSTOMERS),
        "session_id": session_id or str(uuid.uuid4()),
        "has_image": route == "vision",
    }
    if route == "vision":
        body["image_b64"] = base64.b64encode(VISION_IMAGE.read_bytes()).decode()
    return body


@dataclass(frozen=True)
class RouteResult:
    route: str
    requests: int
    failures: int
    p50_ms: float
    p95_ms: float
    p99_ms: float

    @property
    def fail_ratio(self) -> float:
        return self.failures / self.requests if self.requests else 0.0


def problems(results: list[RouteResult], budget: dict[str, int]) -> list[str]:
    """Why the run failed; empty when every route met its budget."""
    out = []
    for r in results:
        if r.requests == 0:
            out.append(f"{r.route}: no requests were sent")
            continue
        if r.fail_ratio > MAX_FAIL_RATIO:
            out.append(f"{r.route}: {r.fail_ratio:.1%} errors (max {MAX_FAIL_RATIO:.0%})")
        limit = budget.get(r.route)
        if limit is not None and r.p95_ms > limit:
            out.append(f"{r.route}: p95 {r.p95_ms:.0f} ms over the {limit} ms budget")
    return out


def table(results: list[RouteResult], budget: dict[str, int], mismatches: dict[str, int]) -> str:
    """The per-route summary printed at the end of a run."""
    head = (
        f"{'route':<8}{'requests':>9}{'errors':>8}{'p50 ms':>9}{'p95 ms':>9}"
        f"{'p99 ms':>9}{'budget':>9}{'other route':>13}"
    )
    rows = [head, "-" * len(head)]
    for r in results:
        rows.append(
            f"{r.route:<8}{r.requests:>9}{r.failures:>8}{r.p50_ms:>9.0f}{r.p95_ms:>9.0f}"
            f"{r.p99_ms:>9.0f}{budget.get(r.route, 0):>9}{mismatches.get(r.route, 0):>13}"
        )
    return "\n".join(rows)
