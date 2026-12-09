# Deployment and CI/CD (platform)

Owner: Talha. This page covers the pipeline, the VM, and how to deploy or roll back.

## Pipeline

```
PR / push ──► CI ─┬─ lint (ruff, gitleaks, hadolint, shellcheck, compose config)
                  ├─ tests (per service, cloud LLM mocked) + platform tests
                  ├─ network isolation (real compose stack on the runner)
                  ├─ quality gate (router macro-F1 vs threshold and Production)
                  ├─ PII red-team (captured cloud payloads must have zero raw PII)
                  └─ build ─► Trivy (fail on fixable HIGH/CRITICAL) ─► push to GHCR (main only)
                                                                     │
main green ──► CD ─► upload release ─► write .env ─► pull + up --wait ─► smoke test
                                                                     └─ fail ─► rollback
```

- Images: `ghcr.io/xxs0berxx/devops_modelrouter/<service>:<git-sha>` (and `:main`).
- Required status check on `main`: **CI passed** (an aggregate job, so jobs can change
  without editing branch protection).
- `main` needs a PR with one approval, green CI, and resolved conversations. No force
  pushes or deletion.

## The VM

| | |
|---|---|
| Cloud | AWS EC2, region ap-south-1 (Mumbai) |
| Size | 4 vCPU / 16 GiB, 60 GB gp3, Ubuntu 24.04 |
| Address | Elastic IP; `DOMAIN=<ip-with-dashes>.sslip.io` gives a hostname with no DNS setup |
| Firewall | Security group: 80/443 TCP, 443 UDP (HTTP/3), 22 (key-only SSH, fail2ban) |
| Setup | `deploy/cloud-init.yaml` as user data: Docker, `deploy` user, swap, SSH hardening |
| HTTPS | Caddy gets and renews a Let's Encrypt certificate for `DOMAIN` |

Layout on the VM:

```
/opt/modelroute/
  releases/<sha>/      repo snapshot per deploy (last 5 kept)
  shared/.env          secrets, written by CD from GitHub secrets (mode 600)
  current -> releases/<sha>
  previous             path of the release before current (rollback target)
```

Compose project name is fixed (`modelroute`), so volumes (Postgres, MLflow, Ollama
models, corebank DB) survive every release.

## GitHub configuration

Environment **production**:

| Secret | What |
|---|---|
| `VM_HOST`, `VM_USER` | Elastic IP and `deploy` |
| `VM_SSH_KEY` | private key of the deploy key pair |
| `VM_KNOWN_HOSTS` | pinned host key (`ssh-keyscan <ip>`), so CD cannot be MITM'd |
| `COREBANK_API_KEY`, `POSTGRES_PASSWORD`, `GRAFANA_ADMIN_PASSWORD` | random, generated at setup |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | add when the LLM route is ready (optional) |

Variable: `DOMAIN`.

## Common tasks

**Deploy**: merge to `main`. CD runs after CI is green.

**Redeploy or roll back to a specific commit**: Actions → CD → *Run workflow* → put the
commit SHA in `tag` (its images must already be in GHCR).

**Emergency rollback by hand**:
```bash
ssh deploy@<ip> /opt/modelroute/current/deploy/scripts/rollback.sh
```

**First-time model download on the VM** (the only time Ollama touches the internet):
```bash
ssh deploy@<ip>
cd /opt/modelroute/current/deploy
TAG=$(basename $(readlink -f /opt/modelroute/current)) \
  docker compose -p modelroute --env-file ../../../shared/.env --profile setup run --rm ollama-pull
```

**Prove network isolation on the live VM** (good for the demo):
```bash
ssh deploy@<ip>
cd /opt/modelroute/current
COMPOSE="docker compose -p modelroute -f deploy/docker-compose.yml --env-file /opt/modelroute/shared/.env" \
  bash tests/network/test_isolation.sh
```

**Logs**: `ssh deploy@<ip> 'docker compose -p modelroute logs -f --tail=100 gateway'`

**Cost control**: stop the instance when not in use (EC2 → Instances → Stop). The
Elastic IP stays, so the domain and certificate keep working after a restart.

## Contracts other services must keep

- Each service image listens on its fixed port and has a `HEALTHCHECK` (deploy waits for
  healthy, so a broken image is never left serving).
- The gateway's `GET /health` returns `{"status": "ok", "version": "<APP_VERSION>"}`.
  The smoke test checks that the version equals the deployed commit SHA, which proves
  the new image is the one serving.
- `POST /v1/route/explain` must return 2xx for a simple message (smoke test).
- The gateway calls the cloud only through `HTTPS_PROXY` (already set in Compose), and
  reads its LLM base URL from `LLM_BASE_URL` so the red-team test can capture payloads.
- New egress hosts go in `deploy/egress-proxy/squid.conf` and need a PR review.

## Retrain workflow (with Rejaa)

`.github/workflows/retrain.yml` (manual, plus weekly) runs on the VM via SSH:

- `retrain` runs `python retrain.py` in the `trainer` image (`ml/Dockerfile`, built
  and pushed by CI like every other service). It trains a challenger on the original
  data plus feedback/corrections from Postgres and registers it in MLflow with the
  alias `challenger`. The gateway then runs it in shadow.
- `promote` runs `python promote.py`, which compares shadow results and moves the
  `production` alias if the challenger wins.

Until `ml/Dockerfile` and those scripts exist, the workflow exits successfully with a
notice.
