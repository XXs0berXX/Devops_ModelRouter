#!/usr/bin/env bash
# Delete every image that no kept release uses: our SHA-tagged service images and
# third-party images left behind by version bumps (e.g. an old Ollama). An image counts
# as used if any kept release's compose file names it, under any profile, so rollback
# targets and one-off jobs (ollama-pull, ml trainer) stay. Docker refuses to delete
# images of running containers. Anything removed can be pulled again.
# Called by deploy.sh after every deploy; safe to run by hand:
#   prune-images.sh [/opt/modelroute] [/opt/modelroute/shared/.env]
set -euo pipefail

APP=${1:-${APP_DIR:-/opt/modelroute}}
ENV_FILE=${2:-$APP/shared/.env}

wanted=""
for rel in "$APP"/releases/*/; do
  rel=${rel%/}
  file="$rel/deploy/docker-compose.yml"
  [ -f "$file" ] || continue
  tag=$(basename "$rel")
  profiles=$(TAG=$tag docker compose -f "$file" --env-file "$ENV_FILE" config --profiles 2>/dev/null \
             | sed 's/^/--profile /' | tr '\n' ' ')
  # shellcheck disable=SC2086 # profiles is a list of flags
  wanted+=$(TAG=$tag docker compose -f "$file" --env-file "$ENV_FILE" $profiles config --images)$'\n'
done
if [ -z "$(echo "$wanted" | tr -d '[:space:]')" ]; then
  echo "could not read any release's image list; not pruning"
  exit 1
fi

removed=0
while read -r image; do
  case "$image" in *"<none>"*|"") continue ;; esac
  # compose writes implicit Docker Hub names in full (docker.io/library/...) for some
  # images; compare on the short form too.
  short=${image#docker.io/}; short=${short#library/}
  if ! grep -qxF -e "$image" -e "$short" -e "docker.io/$short" -e "docker.io/library/$short" <<<"$wanted"; then
    docker rmi "$image" >/dev/null 2>&1 && { removed=$((removed + 1)); echo "removed $image"; }
  fi
done < <(docker images --format '{{.Repository}}:{{.Tag}}')

docker image prune -f >/dev/null
echo "removed $removed unused image(s)"
df -h / | tail -1
