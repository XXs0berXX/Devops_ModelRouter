#!/usr/bin/env bash
# Load rag/docs into ChromaDB on the VM (Ali's backends.rag_ingest, `--reset`, so the
# collection always matches the docs of the running release). CD runs it after every
# deploy, after the model sync (the embedding model must be present).
#   rag-ingest.sh   (needs `docker login ghcr.io` to pull the backends image)
set -euo pipefail

APP=${APP_DIR:-/opt/modelroute}
RELEASE=$(readlink -f "$APP/current")
TAG=$(basename "$RELEASE")
export TAG

if [ ! -f "$RELEASE/backends/Dockerfile" ] || [ ! -d "$RELEASE/rag/docs" ]; then
  echo "backends/Dockerfile or rag/docs not in release $TAG - nothing to ingest"
  exit 0
fi

compose() {
  docker compose -p modelroute -f "$RELEASE/deploy/docker-compose.yml" \
    --env-file "$APP/shared/.env" --profile ops "$@"
}

compose pull --quiet rag-ingest
compose run --rm --no-deps rag-ingest
