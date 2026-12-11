#!/usr/bin/env bash
# Run the router improvement loop on the VM, inside the isolated network, where
# the feedback data (Postgres) and MLflow live. Called by .github/workflows/retrain.yml.
#   retrain.sh detect    check online accuracy and drift; retrain only if detect.py says so
#   retrain.sh retrain   train a challenger on old + new labels, register it in MLflow
#   retrain.sh promote   promote the challenger to Production if it won in shadow
set -euo pipefail

ACTION=${1:-retrain}
APP=${APP_DIR:-/opt/modelroute}
RELEASE=$(readlink -f "$APP/current")
TAG=$(basename "$RELEASE")

case "$ACTION" in
  detect) script=detect.py ;;
  retrain) script=retrain.py ;;
  promote) script=promote.py ;;
  *) echo "unknown action $ACTION"; exit 2 ;;
esac

if [ ! -f "$RELEASE/ml/Dockerfile" ] || [ ! -f "$RELEASE/ml/$script" ]; then
  echo "ml/Dockerfile or ml/$script not in release $TAG yet - nothing to do"
  exit 0
fi

compose() {
  TAG="$TAG" docker compose -p modelroute -f "$RELEASE/deploy/docker-compose.yml" \
    --env-file "$APP/shared/.env" --profile ml "$@"
}
trainer() { compose run --rm --no-deps trainer python "$@"; }

compose pull trainer

if [ "$ACTION" != detect ]; then
  trainer "$script"
  exit 0
fi

# detect.py: exit 0 = healthy, 10 = retrain needed, anything else = error
set +e
trainer detect.py
rc=$?
set -e
case "$rc" in
  0) echo "detect: model healthy, no retrain" ;;
  10) echo "detect: retrain needed"; trainer retrain.py ;;
  *) echo "detect failed (exit $rc)"; exit "$rc" ;;
esac
