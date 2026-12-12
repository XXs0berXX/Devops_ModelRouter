"""The metric shapes Ammara's Grafana panels depend on (contracts §5 and §7.6).

Each test here is a panel that once showed something false: latency stuck at 10 s, a
confidence heatmap with a 0-1000% axis, a 0% online accuracy nobody measured, and a
below-threshold share that divided series with different route labels.
"""

import os
from types import SimpleNamespace

import pytest
from app import metrics
from app.main import app
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

c = TestClient(app)


def sample(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def decision(route: str = "slm", reason: str = "model:slm") -> SimpleNamespace:
    return SimpleNamespace(route=route, reason=reason)


# ------------------------------------------------------------------------ latency
def test_latency_buckets_reach_past_the_slow_routes():
    text = c.get("/metrics").text
    assert 'modelroute_latency_seconds_bucket{le="90.0"' in text
    assert 'modelroute_latency_seconds_bucket{le="180.0"' in text


def test_a_12_second_answer_is_not_read_as_10():
    name = "modelroute_latency_seconds_bucket"
    under_10 = sample(name, route="rag", le="10.0")
    under_15 = sample(name, route="rag", le="15.0")
    metrics.LATENCY.labels("rag").observe(12)
    assert sample(name, route="rag", le="10.0") == under_10
    assert sample(name, route="rag", le="15.0") == under_15 + 1


# --------------------------------------------------------------------- confidence
def test_confidence_buckets_are_probabilities_with_tau_as_an_edge():
    metrics.observe_routing({"route": "rag", "confidence": 0.9}, decision("rag"), 0.76)
    text = c.get("/metrics").text
    assert 'modelroute_router_confidence_bucket{le="0.76",route="rag"}' in text
    assert 'modelroute_router_confidence_bucket{le="1.0",route="rag"}' in text
    assert 'modelroute_router_confidence_bucket{le="10.0"' not in text  # the seconds defaults


def test_a_0_8_confidence_lands_in_the_0_8_bucket():
    name = "modelroute_router_confidence_bucket"
    at_076 = sample(name, route="llm", le="0.76")
    at_08 = sample(name, route="llm", le="0.8")
    metrics.observe_routing({"route": "llm", "confidence": 0.8}, decision("llm"), 0.76)
    assert sample(name, route="llm", le="0.76") == at_076
    assert sample(name, route="llm", le="0.8") == at_08 + 1


# ---------------------------------------------------------------- below threshold
def test_below_threshold_and_confidence_share_the_wanted_route():
    """An unsure slm message is decided as handoff, but both series say slm, so the
    dashboard's below-threshold share for slm has a denominator."""
    count = sample("modelroute_router_confidence_count", route="slm")
    below = sample("modelroute_router_below_threshold_total", route="slm")
    metrics.observe_routing(
        {"route": "slm", "confidence": 0.5}, decision("handoff", "low_confidence<0.76"), 0.76
    )
    assert sample("modelroute_router_confidence_count", route="slm") == count + 1
    assert sample("modelroute_router_below_threshold_total", route="slm") == below + 1


def test_a_photo_is_not_a_router_confidence_reading():
    before = {
        r: sample("modelroute_router_confidence_count", route=r) for r in metrics.ROUTE_LABELS
    }
    assert c.post("/v1/chat", json={"message": "x", "has_image": True}).json()["route"] == "vision"
    after = {r: sample("modelroute_router_confidence_count", route=r) for r in metrics.ROUTE_LABELS}
    assert after == before


# ---------------------------------------------------------------- online accuracy
def test_online_accuracy_follows_detect_py_rule():
    rows = [
        {"route": "slm", "corrected_route": None, "rating": "up"},  # right
        {"route": "rag", "corrected_route": "rag", "rating": None},  # agent agreed: right
        {"route": "slm", "corrected_route": "llm", "rating": None},  # agent changed it: wrong
        {"route": "rag", "corrected_route": None, "rating": "down"},  # skipped
    ]
    assert metrics.online_accuracy(rows) == 2 / 3


def test_online_accuracy_is_none_with_nothing_reviewed():
    assert metrics.online_accuracy([]) is None
    assert (
        metrics.online_accuracy([{"route": "slm", "corrected_route": None, "rating": "down"}])
        is None
    )


def test_online_accuracy_is_absent_until_set_rather_than_zero():
    metrics.set_online_accuracy(None, 200)
    assert "modelroute_router_online_accuracy{" not in c.get("/metrics").text

    metrics.set_online_accuracy(0.9, 200)
    assert 'modelroute_router_online_accuracy{window="200"} 0.9' in c.get("/metrics").text

    metrics.set_online_accuracy(None, 200)  # leave the registry as other tests expect


@pytest.mark.skipif(bool(os.getenv("DATABASE_URL")), reason="a database is configured")
def test_feedback_without_a_database_leaves_online_accuracy_absent():
    """No DATABASE_URL in unit tests: the refresh reads no rows and must not invent 0%."""
    r = c.post("/v1/feedback", json={"message_id": "m-1", "rating": "up"})
    assert r.status_code == 204
    assert "modelroute_router_online_accuracy{" not in c.get("/metrics").text
