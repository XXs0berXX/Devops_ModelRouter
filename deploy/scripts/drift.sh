#!/usr/bin/env bash
# Run the Evidently drift report on the VM, inside the internal network where the
# gateway's audit_log (Postgres) lives. Called by .github/workflows/drift.yml.
# Writes to the drift-reports volume; the Admin page's Drift tab shows the result.
#   drift.sh            compare the last 7 days of traffic with the training reference
#   drift.sh --since-days 30
set -euo pipefail

APP=${APP_DIR:-/opt/modelroute}
RELEASE=$(readlink -f "$APP/current")
TAG=$(basename "$RELEASE")

if [ ! -f "$RELEASE/monitoring/evidently/Dockerfile" ]; then
  echo "monitoring/evidently not in release $TAG yet - nothing to do"
  exit 0
fi

compose() {
  TAG="$TAG" docker compose -p modelroute -f "$RELEASE/deploy/docker-compose.yml" \
    --env-file "$APP/shared/.env" --profile drift "$@"
}

compose pull drift

# drift_report.py: 0 = report written, 3 = no data to compare yet, else error
set +e
compose run --rm --no-deps drift python drift_report.py "$@"
rc=$?
set -e
case "$rc" in
  0) echo "drift: report written (Admin > Drift)" ;;
  3) echo "drift: nothing to compare yet (see the message above); not an error" ;;
  *) echo "drift report failed (exit $rc)"; exit "$rc" ;;
esac
