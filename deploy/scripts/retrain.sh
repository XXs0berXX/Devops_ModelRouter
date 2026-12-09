#!/usr/bin/env bash
# Run the router improvement loop on the VM, inside the isolated network, where
# the feedback data (Postgres) and MLflow live. Called by .github/workflows/retrain.yml.
#   retrain.sh retrain   train a challenger on old + new labels, register it in MLflow
#   retrain.sh promote   promote the challenger to Production if it won in shadow
set -euo pipefail

ACTION=${1:-retrain}
APP=${APP_DIR:-/opt/modelroute}
RELEASE=$(readlink -f "$APP/current")
TAG=$(basename "$RELEASE")

case "$ACTION" in
  retrain) script=retrain.py ;;
  promote) script=promote.py ;;
  *) echo "unknown action $ACTION"; exit 2 ;;
esac

if [ ! -f "$RELEASE/ml/Dockerfile" ] || [ ! -f "$RELEASE/ml/$script" ]; then
  echo "ml/Dockerfile or ml/$script not in release $TAG yet - nothing to do"
  exit 0
fi

TAG="$TAG" docker compose -p modelroute -f "$RELEASE/deploy/docker-compose.yml" \
  --env-file "$APP/shared/.env" --profile ml pull trainer
TAG="$TAG" docker compose -p modelroute -f "$RELEASE/deploy/docker-compose.yml" \
  --env-file "$APP/shared/.env" --profile ml run --rm --no-deps trainer python "$script"
