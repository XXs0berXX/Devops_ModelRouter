# Monitoring

Owner: Ammara. Prometheus scrapes the gateway and corebank; Grafana shows the
**ModelRoute: compliance** dashboard (served at `/grafana` on the live site).

| Path | What it is |
|---|---|
| `prometheus/prometheus.yml` | Scrape config used on the VM |
| `prometheus/alerts.yml`, `alerts.test.yml` | Alert rules, and promtool unit tests for them |
| `prometheus/prometheus.dev.yml` | Same, plus the fake traffic exporter. Laptop only |
| `grafana/provisioning/` | Data source (uid `prometheus`) and dashboard loader Grafana reads at start-up |
| `grafana/dashboards/compliance.json` | The dashboard |
| `fake_traffic/` | Exporter that makes up realistic traffic, so every panel has data before the gateway does. Laptop only |
| `docker-compose.preview.yml` | Fake traffic + Prometheus + Grafana on their own, for working on the dashboard |
| `evidently/` | Drift report: is live traffic still like the router's training data? |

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

## Alerts

Prometheus evaluates `prometheus/alerts.yml` (both configs load it). There is no
Alertmanager, so nobody is emailed or paged. Firing alerts show in the **Alerts** row at the
top of the dashboard.

| Alert | Fires when | Severity |
|---|---|---|
| GatewayDown | Prometheus can't scrape the gateway for 2 minutes | critical |
| ErrorSpike | more than 5% of messages have `outcome="error"` for 5 minutes | warning |
| CloudDown | cloud LLM calls fail and none succeed in 5 minutes | warning |
| LeakBlocked | the leak check blocked a cloud call in the last 5 minutes | critical |

Check and test the rules after editing them. Run these from the repo root
(`~/code/Devops_ModelRouter`):

```bash
docker run --rm -v "$PWD/monitoring/prometheus:/w:ro" -w /w --entrypoint promtool \
  prom/prometheus:v3.0.1 check rules alerts.yml
docker run --rm -v "$PWD/monitoring/prometheus:/w:ro" -w /w --entrypoint promtool \
  prom/prometheus:v3.0.1 test rules alerts.test.yml
```

Both should print `SUCCESS`. Then restart Prometheus to load the new rules
(`docker compose -f monitoring/docker-compose.preview.yml restart prometheus` for the preview).

### See an alert fire in the preview

Start the preview first (see above). Then, from the repo root, restart the fake exporter
with **one** of these:

```bash
# LeakBlocked: fires in under a minute
FAKE_INCIDENT=leak docker compose -f monitoring/docker-compose.preview.yml up -d fake-traffic
# CloudDown: about 2 minutes
FAKE_INCIDENT=cloud_down docker compose -f monitoring/docker-compose.preview.yml up -d fake-traffic
# ErrorSpike: about 6 minutes (shows as "pending" for the first 5)
FAKE_INCIDENT=errors docker compose -f monitoring/docker-compose.preview.yml up -d fake-traffic
```

Watch the **Alerts** row at the top of the dashboard (it refreshes every 30 s), or
http://localhost:9091/alerts. To go back to normal traffic:

```bash
docker compose -f monitoring/docker-compose.preview.yml up -d fake-traffic
```

The alert clears about 5 minutes later. The preview has no gateway, so GatewayDown is always
firing there. That is expected: on the full stack the gateway is scraped.

## What the dashboard shows

- **Alerts:** how many are firing, and which ones (firing or pending).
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

## Drift report (Evidently)

`evidently/drift_report.py` compares recent messages with the router's training reference on
three columns: message length, the router's confidence, and the route it chose. It writes an
HTML report (open it in a browser) and a JSON summary to `evidently/reports/` (not committed:
each report is about 4 MB).

It explains drift; it doesn't decide anything. Rejaa's `ml/detect.py` still decides whether to
retrain. Use this report to see *what* changed when detect.py or the Grafana router panels say
something did.

```bash
python -m venv .venv-drift && .venv-drift/bin/pip install -r monitoring/evidently/requirements.txt
.venv-drift/bin/python monitoring/evidently/drift_report.py --demo drifted   # or --demo normal
.venv-drift/bin/python monitoring/evidently/drift_report.py --current export.csv
DATABASE_URL=postgresql://... .venv-drift/bin/python monitoring/evidently/drift_report.py
.venv-drift/bin/pytest monitoring/evidently                                  # its tests
```

- **Reference:** `ml/reports/reference.csv` if a training run has written one, otherwise
  `evidently/reference.csv`, a copy of Rejaa's file from her training run (test split: no
  message text, only lengths, routes and confidence). Replace the copy after a retrain.
- **Current traffic:** the gateway's `audit_log` table (contract §7.1), a CSV export of it, or
  `--demo` (synthetic, made from the reference, for laptop demos only).
- Photos (`vision`) are left out: they're routed by a hard rule, not by the text model.
- Live message length is measured on the masked text, so placeholders like `[CNIC]` change it
  slightly.

It needs at least 50 messages to compare.

### On the VM (automatic)

1. `.github/workflows/drift.yml` runs every day at 02:30 PKT, or by hand from Actions with
   *Run workflow*.
2. It calls `deploy/scripts/drift.sh` over SSH. That runs the `drift` job (image `evidently`,
   built from this folder by CI) inside the internal network, next to Postgres.
3. The job writes `drift_status.json`, `drift_summary.json` and `drift_report.html` to the
   `drift-reports` volume.
4. The frontend mounts that volume read-only and shows it on **Admin > Drift**.

Until the gateway creates `audit_log`, the job writes "nothing to compare yet" (exit code 3,
not a failure) and the Drift tab says so. Once the table has 50 or more text messages, the
next run makes a real report. Customer data never leaves the VM: the job has no internet
access, and the report holds only lengths, routes and confidence, never message text.

To see the Drift tab on a laptop, run `--demo drifted` (above), then open Admin > Drift in
the frontend. It reads `monitoring/evidently/reports/` by default.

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
