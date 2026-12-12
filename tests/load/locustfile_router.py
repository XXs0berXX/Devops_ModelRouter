"""Router-only load test: POST /v1/route/explain (router + policy, no model call).

Measures the control plane on its own: no masking, no backend, no database write.
Messages are the team's 100 hand-written test messages (ml/data/team/test_messages.csv).

    pip install locust==2.48.0
    # realistic: users pause 1-2 s between messages
    locust -f tests/load/locustfile_router.py --headless -H https://<domain> -u 50 -r 10 -t 60s
    # stress: no pauses, finds the maximum throughput
    THINK=none locust -f tests/load/locustfile_router.py --headless -H https://<domain> \
        -u 100 -r 25 -t 60s

Results on the class VM: docs/benchmarks-vm.md ("Router load test").
"""

import csv
import os
import random
from pathlib import Path

from locust import HttpUser, between, constant, task

MESSAGES_CSV = Path(__file__).resolve().parents[2] / "ml" / "data" / "team" / "test_messages.csv"
with MESSAGES_CSV.open(newline="", encoding="utf-8") as fh:
    MESSAGES = [row["text"] for row in csv.DictReader(fh)]


class RouterClient(HttpUser):
    wait_time = between(1, 2) if os.getenv("THINK", "human") == "human" else constant(0)

    @task
    def explain(self) -> None:
        with self.client.post(
            "/v1/route/explain",
            json={"message": random.choice(MESSAGES)},  # noqa: S311 - load test, not crypto
            name="/v1/route/explain",
            catch_response=True,
        ) as r:
            if r.status_code != 200 or "route" not in r.json():
                r.failure(f"bad response {r.status_code}")
