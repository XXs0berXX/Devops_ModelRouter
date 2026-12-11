#!/usr/bin/env bash
# Make sure every model in deploy/ollama-models.txt is present in Ollama.
#
# Missing models are downloaded by the one-off `ollama-pull` container (the only
# Ollama container with internet access); the serving container stays isolated.
# Models that are installed but not listed are reported, never deleted.
#
#   sync-models.sh          on the VM (CD runs it after every deploy)
#   sync-models.sh --check  only validate the list (CI, no Docker needed)
#
# Env: COMPOSE      compose command to use (default: the VM's current release)
#      MIN_FREE_GB  refuse to download with less free disk than this (default 10)
set -euo pipefail

DEPLOY_DIR=$(cd "$(dirname "$0")/.." && pwd)
LIST=${MODELS_FILE:-$DEPLOY_DIR/ollama-models.txt}
MIN_FREE_GB=${MIN_FREE_GB:-10}
NAME_RE='^[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*(:[A-Za-z0-9._-]+)?$'

# ---------------------------------------------------------------- validate the list
mapfile -t wanted < <(sed -e 's/#.*//' -e 's/[[:space:]]//g' "$LIST" | grep -v '^$' || true)
bad=0
for m in "${wanted[@]}"; do
  [[ $m =~ $NAME_RE ]] || { echo "invalid model name in $(basename "$LIST"): '$m'"; bad=1; }
done
dups=$(printf '%s\n' "${wanted[@]}" | sort | uniq -d)
[ -z "$dups" ] || { echo "duplicate entries: $dups"; bad=1; }
[ "$bad" -eq 0 ] || exit 1
echo "models in list: ${wanted[*]:-none}"
[ "${1:-}" = "--check" ] && exit 0

# ---------------------------------------------------------------- compare with Ollama
if [ -z "${COMPOSE:-}" ]; then
  APP=${APP_DIR:-/opt/modelroute}
  RELEASE=$(readlink -f "$APP/current")
  TAG=$(basename "$RELEASE")
  export TAG
  COMPOSE="docker compose -p modelroute -f $RELEASE/deploy/docker-compose.yml --env-file $APP/shared/.env"
fi

with_tag() { if [[ $1 == *:* ]]; then echo "$1"; else echo "$1:latest"; fi; }

installed() { $COMPOSE exec -T ollama ollama list | awk 'NR > 1 {print $1}'; }
have=$(installed)

missing=()
listed=""
for m in "${wanted[@]}"; do
  full=$(with_tag "$m")
  listed+="$full"$'\n'
  grep -qxF "$full" <<<"$have" || missing+=("$m")
done
for m in $have; do
  grep -qxF "$m" <<<"$listed" || echo "note: $m is installed but not listed (left in place)"
done

if [ ${#missing[@]} -eq 0 ]; then
  echo "all listed models are present"
  exit 0
fi

# ---------------------------------------------------------------- download what is missing
docker_root=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /)
[ -d "$docker_root" ] || docker_root=/  # Docker Desktop: its root dir is inside its own VM
free_gb=$(df -BG --output=avail "$docker_root" | tail -1 | tr -dc '0-9')
if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "only ${free_gb} GB free on the Docker disk (need ${MIN_FREE_GB}); not downloading: ${missing[*]}"
  exit 1
fi

echo "downloading: ${missing[*]} (${free_gb} GB free)"
# Progress bars are noise in CI logs; keep everything else.
OLLAMA_MODELS="${missing[*]}" $COMPOSE --profile setup run --rm ollama-pull 2>&1 \
  | tr '\r' '\n' | grep -vE '^\s*$|pulling [0-9a-f]{12}|\[\?25' || true

have=$(installed)
failed=()
for m in "${missing[@]}"; do
  grep -qxF "$(with_tag "$m")" <<<"$have" || failed+=("$m")
done
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed to download: ${failed[*]} (check the name/tag on ollama.com/library)"
  exit 1
fi
echo "downloaded: ${missing[*]}"
