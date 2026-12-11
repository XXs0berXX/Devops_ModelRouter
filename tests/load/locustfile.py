"""M8 load test for the gateway's /v1/chat. See tests/load/README.md.

Each simulated customer keeps one session and sends a message every 2-6 s, picked
by route with the weights in scenarios.py. Stats are grouped per route ("chat slm",
"chat rag", ...). At the end it prints p50/p95/p99 per route and exits 1 if any route
is over its p95 budget or has more than 1% errors.

Safety: it refuses any host but this machine unless LOAD_ALLOW_REMOTE=1. Ask the
team before running it against the VM.
"""

from __future__ import annotations

import logging
import random
import sys
import uuid
from collections import Counter
from pathlib import Path

from locust import HttpUser, between, events, task

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scenarios as sc  # noqa: E402

log = logging.getLogger("load")
ROUTES = sc.enabled_routes()
OTHER_ROUTE: Counter[str] = Counter()  # answered, but by a different route than expected


@events.init.add_listener
def check_host(environment, **_kwargs) -> None:
    host = environment.host or ""
    if not sc.remote_allowed(host):
        log.error(
            "Refusing to load-test %s: not this machine. Get the team's OK, then set "
            "LOAD_ALLOW_REMOTE=1 (tests/load/README.md).",
            host,
        )
        sys.exit(2)
    log.info("Routes in this run: %s", ", ".join(ROUTES))


class Customer(HttpUser):
    wait_time = between(2, 6)

    def on_start(self) -> None:
        self.rng = random.Random()  # noqa: S311 - picks test messages, not secrets
        self.session_id = str(uuid.uuid4())

    @task
    def chat(self) -> None:
        route = self.rng.choices(ROUTES, weights=[sc.WEIGHTS[r] for r in ROUTES])[0]
        body = sc.chat_body(route, self.rng, self.session_id)
        with self.client.post(
            "/v1/chat", json=body, name=sc.request_name(route), catch_response=True
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            try:
                data = resp.json()
            except ValueError:
                resp.failure("reply is not JSON")
                return
            if not data.get("reply") or not data.get("route"):
                resp.failure("reply or route missing")
                return
            if data["route"] != route:
                OTHER_ROUTE[route] += 1
            resp.success()


@events.quitting.add_listener
def report(environment, **_kwargs) -> None:
    results = []
    for route in ROUTES:
        s = environment.stats.get(sc.request_name(route), "POST")
        results.append(
            sc.RouteResult(
                route=route,
                requests=s.num_requests,
                failures=s.num_failures,
                p50_ms=s.get_response_time_percentile(0.50) or 0,
                p95_ms=s.get_response_time_percentile(0.95) or 0,
                p99_ms=s.get_response_time_percentile(0.99) or 0,
            )
        )
    budget = sc.budgets()
    print("\n" + sc.table(results, budget, OTHER_ROUTE))
    issues = sc.problems(results, budget)
    if issues:
        print("\nFAILED:\n  " + "\n  ".join(issues))
        environment.process_exit_code = 1
    else:
        print("\nPASSED: every route within its p95 budget and error limit.")
