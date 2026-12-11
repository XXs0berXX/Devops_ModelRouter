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
| Cloud | AWS EC2 `i-09c9a303f8c3e2b14` (`modelroute-vm`), region ap-south-1 (Mumbai) |
| Size | **m7i-flex.large** (2 vCPU / 8 GiB + 4 GiB swap), 40 GB encrypted gp3, Ubuntu 24.04 |
| Address | Elastic IP `13.205.211.240` → **https://13-205-211-240.sslip.io** (sslip.io maps the name to the IP, so no DNS setup) |
| Firewall | Security group: 80/443 TCP, 443 UDP (HTTP/3), 22 (key-only SSH, fail2ban) |
| Setup | `deploy/cloud-init.yaml` as user data: Docker, `deploy` user, swap, SSH hardening |
| HTTPS | Caddy gets and renews a Let's Encrypt certificate for `DOMAIN` |

Layout on the VM:

```
/opt/modelroute/
  releases/<sha>/      repo snapshot per deploy (last 3 kept)
  shared/.env          secrets, written by CD from GitHub secrets (mode 600)
  current -> releases/<sha>
  previous             path of the release before current (rollback target)
```

Compose project name is fixed (`modelroute`), so volumes (Postgres, MLflow, Ollama
models, corebank DB) survive every release.

After every deploy, `deploy/scripts/prune-images.sh` deletes images that no kept release
uses: old SHA-tagged service images and third-party images left behind by version bumps.
Rollback targets and one-off job images stay. Run it by hand if the disk fills up:
`bash /opt/modelroute/current/deploy/scripts/prune-images.sh`.

### Why 8 GiB and not 16 GiB (yet)

The AWS account is on the Free Plan (credits, expiring 2027-04), which only allows
free-tier instance types; m7i-flex.large is the largest. It runs the full stack, with
Ollama limited to one loaded model at a time. For the final demo, upgrade the account
to a paid plan and resize to **m6a.xlarge** (4 vCPU / 16 GiB, ~USD 0.111/h in Mumbai,
non-burstable, so good for CPU inference):

```bash
aws ec2 stop-instances --instance-ids i-09c9a303f8c3e2b14
aws ec2 wait instance-stopped --instance-ids i-09c9a303f8c3e2b14
aws ec2 modify-instance-attribute --instance-id i-09c9a303f8c3e2b14 --instance-type '{"Value":"m6a.xlarge"}'
aws ec2 start-instances --instance-ids i-09c9a303f8c3e2b14
```

The Elastic IP, domain, certificate and all volumes survive the resize.

### Ollama on the VM

CD sets `OLLAMA_MAX_LOADED_MODELS=2`, so the RAG route keeps `nomic-embed-text` and
`qwen2.5:3b` loaded together instead of swapping them for every question. The team
measured that the models in `deploy/ollama-models.txt` fit in 8 GB this way. Laptops keep
the Compose default of 1.

### Python version

Everything runs Python 3.11: CI, every image, and the `ml` trainer that saves the router.
Dependabot only proposes 3.11 patch updates (`.github/dependabot.yml`). 3.11 gets
security fixes until October 2027, after the project ends. Moving one image to 3.13
would split versions and leave that image's Python untested in CI; if we ever move,
move CI and all images in one PR.

## GitHub configuration

Environment **production**:

| Secret | What |
|---|---|
| `VM_HOST` | Elastic IP |
| `VM_SSH_KEY` | private key of the deploy key pair |
| `VM_KNOWN_HOSTS` | pinned host key (`ssh-keyscan <ip>`), so CD cannot be MITM'd |
| `COREBANK_API_KEY`, `POSTGRES_PASSWORD`, `GRAFANA_ADMIN_PASSWORD` | random, generated at setup |
| `GROQ_API_KEY`, `GEMINI_API_KEY` | add when the LLM route is ready (optional) |

Variables: `DOMAIN`, `VM_USER` (`deploy`; a variable, not a secret, so logs are not masked).

## Common tasks

**Deploy**: merge to `main`. CD runs after CI is green.

**Redeploy or roll back to a specific commit**: Actions → CD → *Run workflow* → put the
commit SHA in `tag` (its images must already be in GHCR).

**Emergency rollback by hand**:
```bash
ssh deploy@<ip> /opt/modelroute/current/deploy/scripts/rollback.sh
```

**Add an Ollama model**: add a line to `deploy/ollama-models.txt` (e.g. `llama3.2:3b`)
and merge the PR. CI checks the name format; after the deploy, CD runs
`deploy/scripts/sync-models.sh` on the VM, which downloads only the models that are
missing, through the one-off `ollama-pull` container (the serving Ollama container never
gets internet access). It refuses to download with less than 10 GB free disk, and a
failed download marks the CD run red **without** rolling back the app. Removing a line
does not delete the model; to free space, run
`docker compose -p modelroute exec ollama ollama rm <model>` on the VM.

To run the sync by hand on the VM: `bash /opt/modelroute/current/deploy/scripts/sync-models.sh`.

**RAG documents (`rag/docs`)**: after every deploy (and after the model sync, since it
needs `nomic-embed-text`), CD runs `deploy/scripts/rag-ingest.sh`. It runs Ali's
`python -m backends.rag_ingest --docs /docs --reset` in the one-off `rag-ingest` service
(`backends` image, `ops` profile, internal network only, `rag/docs` mounted read-only),
so ChromaDB always holds exactly the docs of the running release. By hand on the VM:
`docker login ghcr.io` first, then `bash /opt/modelroute/current/deploy/scripts/rag-ingest.sh`.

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

## Drift report workflow (Ammara)

`.github/workflows/drift.yml` (manual, plus daily at 02:30 PKT) runs
`deploy/scripts/drift.sh` on the VM via SSH. It runs the one-off `drift` service
(profile `drift`, image `evidently` built from `monitoring/evidently/`) on the internal
network. The job reads the gateway's `audit_log` from Postgres, compares it with the
router's training reference, and writes the result to the `drift-reports` volume. The
frontend mounts that volume read-only at `/drift` and shows it on Admin > Drift.

Until the gateway creates `audit_log`, the job records "nothing to compare yet" and
exits successfully. Details: `monitoring/README.md`.
