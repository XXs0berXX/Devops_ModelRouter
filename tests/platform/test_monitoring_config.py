"""Checks for monitoring/: configs parse, the dashboard is well formed, and every metric
name it uses is one the gateway agreed to emit (docs/contracts.md)."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MON = ROOT / "monitoring"
DASHBOARDS = sorted((MON / "grafana" / "dashboards").glob("*.json"))
EXPORTER = MON / "fake_traffic" / "exporter.py"

# Metric names from contract PRs that are still open. When a PR merges, its names show
# up in docs/contracts.md and the entries here can be deleted.
PENDING_METRICS = {
    # PR #9: frontend and dashboard gaps (§5)
    "modelroute_feedback_total",
    "modelroute_llm_tokens_total",
    # PR #7: router metrics (§7.6)
    "modelroute_router_confidence",
    "modelroute_router_below_threshold_total",
    "modelroute_router_model_info",
    "modelroute_router_online_accuracy",
}

METRIC = re.compile(r"\bmodelroute_[a-z0-9_]+")
HISTOGRAM_SUFFIX = re.compile(r"_(bucket|sum|count)$")


def base_name(name: str, histograms: set[str]) -> str:
    """modelroute_latency_seconds_bucket -> modelroute_latency_seconds (histograms only)."""
    stripped = HISTOGRAM_SUFFIX.sub("", name)
    return stripped if stripped in histograms else name


def contract_metrics() -> set[str]:
    text = (ROOT / "docs" / "contracts.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S)
    return {m for block in blocks for m in METRIC.findall(block)}


KNOWN = contract_metrics() | PENDING_METRICS
HISTOGRAMS = {"modelroute_latency_seconds", "modelroute_router_confidence"}


def panels(dashboard: dict) -> list[dict]:
    out = []
    for p in dashboard["panels"]:
        out.append(p)
        out.extend(p.get("panels", []))  # collapsed rows hold their panels
    return out


def exprs(dashboard: dict) -> list[str]:
    return [t["expr"] for p in panels(dashboard) for t in p.get("targets", []) if "expr" in t]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_contract_has_metrics():
    assert "modelroute_requests_total" in contract_metrics()


@pytest.mark.parametrize(
    "path",
    [
        *sorted((MON / "prometheus").glob("*.yml")),
        *sorted((MON / "grafana" / "provisioning").rglob("*.yml")),
        MON / "docker-compose.preview.yml",
    ],
    ids=lambda p: str(p.relative_to(MON)),
)
def test_yaml_parses(path):
    assert yaml.safe_load(path.read_text(encoding="utf-8"))


def test_there_is_a_dashboard():
    assert DASHBOARDS


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_dashboard_is_well_formed(path):
    d = load(path)
    assert d["uid"] and d["title"]
    ids = [p["id"] for p in panels(d)]
    assert len(ids) == len(set(ids)), "panel ids must be unique"

    ds = yaml.safe_load(
        (MON / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text()
    )
    uids = {s["uid"] for s in ds["datasources"]}
    for p in panels(d):
        if p.get("targets"):
            assert p["datasource"]["uid"] in uids, p["title"]
            refs = [t["refId"] for t in p["targets"]]
            assert len(refs) == len(set(refs)), p["title"]


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_panels_do_not_overlap(path):
    taken: dict[tuple[int, int], str] = {}
    for p in load(path)["panels"]:
        g = p["gridPos"]
        assert g["x"] >= 0 and g["x"] + g["w"] <= 24, p["title"]
        for x in range(g["x"], g["x"] + g["w"]):
            for y in range(g["y"], g["y"] + g["h"]):
                assert (x, y) not in taken, f"{p['title']!r} overlaps {taken[(x, y)]!r}"
                taken[(x, y)] = p["title"]


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_dashboard_metrics_are_in_the_contract(path):
    used = {base_name(m, HISTOGRAMS) for e in exprs(load(path)) for m in METRIC.findall(e)}
    assert used, "dashboard uses no modelroute_* metrics"
    unknown = used - KNOWN
    assert not unknown, f"not in docs/contracts.md or PENDING_METRICS: {sorted(unknown)}"


def test_fake_exporter_only_emits_contract_metrics():
    emitted = set(METRIC.findall(EXPORTER.read_text(encoding="utf-8")))
    assert emitted
    assert not emitted - KNOWN, sorted(emitted - KNOWN)


@pytest.mark.parametrize("path", DASHBOARDS, ids=lambda p: p.name)
def test_fake_exporter_feeds_every_panel(path):
    """Every metric the dashboard reads has fake data on the laptop."""
    emitted = set(METRIC.findall(EXPORTER.read_text(encoding="utf-8")))
    used = {base_name(m, HISTOGRAMS) for e in exprs(load(path)) for m in METRIC.findall(e)}
    assert not used - emitted, sorted(used - emitted)


def jobs(name: str) -> dict[str, list[str]]:
    cfg = yaml.safe_load((MON / "prometheus" / name).read_text(encoding="utf-8"))
    return {
        j["job_name"]: [t for s in j["static_configs"] for t in s["targets"]]
        for j in cfg["scrape_configs"]
    }


def test_fake_traffic_is_never_scraped_on_the_vm():
    assert not any("fake" in job for job in jobs("prometheus.yml"))


def test_dev_prometheus_is_the_real_config_plus_fake_traffic():
    real, dev = jobs("prometheus.yml"), jobs("prometheus.dev.yml")
    assert {k: v for k, v in dev.items() if k != "fake-traffic"} == real
    assert dev["fake-traffic"] == ["fake-traffic:9200"]


# ------------------------------------------------------------------ alerts (M6)
ALERTS = MON / "prometheus" / "alerts.yml"


def rules() -> list[dict]:
    groups = yaml.safe_load(ALERTS.read_text(encoding="utf-8"))["groups"]
    return [r for g in groups for r in g["rules"]]


@pytest.mark.parametrize("config", ["prometheus.yml", "prometheus.dev.yml"])
def test_both_prometheus_configs_load_the_alerts(config):
    cfg = yaml.safe_load((MON / "prometheus" / config).read_text(encoding="utf-8"))
    assert cfg["rule_files"] == ["alerts.yml"]


def test_alerts_are_documented_and_have_a_severity():
    names = [r["alert"] for r in rules()]
    assert len(names) == len(set(names))
    for r in rules():
        assert r["labels"]["severity"] in {"warning", "critical"}, r["alert"]
        assert r["annotations"]["summary"] and r["annotations"]["description"], r["alert"]


def test_alert_metrics_are_in_the_contract():
    used = {base_name(m, HISTOGRAMS) for r in rules() for m in METRIC.findall(r["expr"])}
    assert used
    assert not used - KNOWN, sorted(used - KNOWN)


def test_every_alert_has_a_promtool_test():
    tests = yaml.safe_load((MON / "prometheus" / "alerts.test.yml").read_text(encoding="utf-8"))
    tested = {a["alertname"] for t in tests["tests"] for a in t.get("alert_rule_test", [])}
    assert {r["alert"] for r in rules()} <= tested


def test_fake_exporter_can_fire_every_metric_alert():
    emitted = set(METRIC.findall(EXPORTER.read_text(encoding="utf-8")))
    used = {base_name(m, HISTOGRAMS) for r in rules() for m in METRIC.findall(r["expr"])}
    assert not used - emitted, sorted(used - emitted)
