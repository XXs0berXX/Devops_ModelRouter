#!/usr/bin/env bash
# Deploy one release on the VM. Called by the CD workflow over SSH:
#   deploy.sh <tag>
# Layout on the VM (APP_DIR, default /opt/modelroute):
#   releases/<tag>/   repo snapshot for that commit (uploaded by CD)
#   shared/.env       secrets rendered by CD from GitHub environment secrets
#   current -> releases/<tag>    previous -> the release before it
set -euo pipefail

TAG=${1:?usage: deploy.sh <tag>}
APP=${APP_DIR:-/opt/modelroute}
RELEASE="$APP/releases/$TAG"
ENV_FILE="$APP/shared/.env"
KEEP=${KEEP_RELEASES:-3}  # current + previous (rollback) + one spare

[ -d "$RELEASE" ] || { echo "release dir $RELEASE missing"; exit 1; }
[ -f "$ENV_FILE" ] || { echo "$ENV_FILE missing"; exit 1; }

compose() {
  TAG="$TAG" docker compose -p modelroute -f "$RELEASE/deploy/docker-compose.yml" \
    --env-file "$ENV_FILE" "$@"
}

echo "==> Pulling images for $TAG"
compose pull --quiet

# Remember what is running now so CD can roll back to it.
current=""
[ -L "$APP/current" ] && current=$(readlink -f "$APP/current")
if [ -n "$current" ] && [ -d "$current" ] && [ "$current" != "$RELEASE" ]; then
  echo "$current" > "$APP/previous"
fi
ln -sfn "$RELEASE" "$APP/current"

echo "==> Starting $TAG"
compose up -d --no-build --remove-orphans --wait --wait-timeout "${WAIT_TIMEOUT:-300}"
compose ps --format 'table {{.Service}}\t{{.Status}}'

echo "==> Pruning old releases (keeping $KEEP) and their images"
keep_prev=$(cat "$APP/previous" 2>/dev/null || true)
ls -1dt "$APP"/releases/*/ 2>/dev/null | sed 's#/$##' | tail -n +"$((KEEP + 1))" | while read -r old; do
  [ "$old" = "$RELEASE" ] || [ "$old" = "$keep_prev" ] || rm -rf "$old"
done
# Our images are tagged with the commit SHA, so `docker image prune` never sees them as
# dangling. Remove every tag that no longer has a release folder (rollback targets stay;
# anything removed can be pulled from GHCR again). In-use images are refused by Docker.
bash "$RELEASE/deploy/scripts/prune-images.sh" "$APP" "$ENV_FILE" || true

echo "==> Deployed $TAG"
