#!/usr/bin/env bash
# Roll back to the previous release. Called by CD when the smoke test fails,
# or by hand:  /opt/modelroute/current/deploy/scripts/rollback.sh
set -euo pipefail

APP=${APP_DIR:-/opt/modelroute}
ENV_FILE="$APP/shared/.env"
target=$(cat "$APP/previous" 2>/dev/null || true)

if [ -z "$target" ] || [ ! -d "$target" ] || [ "$target" = "$APP/current" ]; then
  echo "No previous release to roll back to (first deploy?)"
  exit 1
fi

failed=""
[ -L "$APP/current" ] && failed=$(readlink -f "$APP/current")
TAG=$(basename "$target")
echo "==> Rolling back from $(basename "${failed:-none}") to $TAG"

ln -sfn "$target" "$APP/current"
TAG="$TAG" docker compose -p modelroute -f "$target/deploy/docker-compose.yml" \
  --env-file "$ENV_FILE" up -d --no-build --remove-orphans --wait \
  --wait-timeout "${WAIT_TIMEOUT:-300}"

# The failed release becomes "previous" only if someone wants to retry it by hand.
[ -n "$failed" ] && echo "$failed" > "$APP/failed"
echo "==> Rolled back to $TAG"
