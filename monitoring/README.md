# Monitoring

Owner: Ammara. Prometheus scrapes the gateway and corebank; Grafana shows the
**ModelRoute: compliance** dashboard (served at `/grafana` on the live site).

| Path | What it is |
|---|---|
| `prometheus/prometheus.yml` | Scrape config used on the VM |
| `prometheus/prometheus.dev.yml` | Same, plus the fake traffic exporter. Laptop only |
| `grafana/provisioning/` | Data source (uid `prometheus`) and dashboard loader Grafana reads at start-up |
| `grafana/dashboards/compliance.json` | The dashboard |
| `fake_traffic/` | Exporter that makes up realistic traffic, so every panel has data before the gateway does. Laptop only |
| `docker-compose.preview.yml` | Fake traffic + Prometheus + Grafana on their own, for working on the dashboard |

## Preview the dashboard on a laptop

```bash
docker compose -f monitoring/docker-compose.preview.yml up -d --build
# http://localhost:3001  (no login; Prometheus on http://localhost:9091)
docker compose -f monitoring/docker-compose.preview.yml down
```

Ports 3001/9091 leave `make dev`'s Grafana (3000) and Prometheus (9090) free. Panels fill in
after about 30 seconds.

To change the dashboard, edit `grafana/dashboards/compliance.json` and restart Grafana
(`docker compose -f monitoring/docker-compose.preview.yml restart grafana`). Changes made in
the Grafana UI are not saved. You can export a panel's JSON from the UI and paste it into the file.

## What the dashboard shows

- **Compliance:** share handled on-prem, cloud LLM calls, PII masked (by type), leaks blocked,
  handoffs (by reason), error share, route mix over time, latency p50/p95 per route.
- **Customer feedback and cost:** share of thumbs up; estimated cloud cost against
  "everything to the cloud". Prices are assumptions typed in the boxes at the top of the
  dashboard, so these panels are labelled as estimates.
- **Router health** (contract §7.6, proposed): confidence heatmap, share below the 0.76
  threshold, online accuracy, loaded model versions and τ.

Metric names come from `docs/contracts.md` §5 and §7.6. `tests/platform/test_monitoring_config.py`
fails if the dashboard or the exporter uses a name that isn't in the contract, or in its
`PENDING_METRICS` list (names from contract PRs that are still open).

## On the live site

The VM's Grafana loads these files once `deploy/docker-compose.yml` mounts
`grafana/provisioning/` and `grafana/dashboards/` (a separate deploy PR).

Panels without data say **"Waiting for the gateway"**. Today the gateway only emits
`modelroute_requests_total{route}`, so only "Handled on-prem", the route mix and messages per
route have data. The other panels fill in as the gateway adds the §5 metrics, with no change
to the dashboard. The fake exporter never runs on the VM, and the VM's `prometheus.yml` has
no job for it (a test checks this).

`modelroute_handoffs_total{reason}` has no agreed values yet. The fake exporter uses
`customer_request`, `low_confidence` and `complaint`. The panel shows whatever the gateway sends.
