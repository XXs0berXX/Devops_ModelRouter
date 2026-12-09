#!/usr/bin/env bash
# Smoke test a deployed stack. Used by CD after every deploy (failure = rollback).
# Usage: scripts/smoke_test.sh https://<domain>    (or http://localhost:8000 in dev)
# Env:   EXPECT_VERSION=<git sha>  also checks the gateway reports that version.
#        RETRIES / DELAY           how long to wait for the stack to come up.
set -euo pipefail

BASE=${1:-http://localhost:8000}
BASE=${BASE%/}
RETRIES=${RETRIES:-30}
DELAY=${DELAY:-5}
EXPECT_VERSION=${EXPECT_VERSION:-}
CHECK_FRONTEND=${CHECK_FRONTEND:-auto}

curl_() { curl -fsS --max-time 10 "$@"; }

echo "Smoke testing $BASE"
for i in $(seq 1 "$RETRIES"); do
  if body=$(curl_ "$BASE/health" 2>/dev/null) && echo "$body" | grep -q '"status":"ok"'; then
    echo "  PASS  /health -> $body"
    break
  fi
  [ "$i" -eq "$RETRIES" ] && { echo "  FAIL  /health not ok after $((RETRIES * DELAY))s"; exit 1; }
  sleep "$DELAY"
done

if [ -n "$EXPECT_VERSION" ]; then
  echo "$body" | grep -q "\"version\":\"$EXPECT_VERSION\"" \
    && echo "  PASS  gateway runs version $EXPECT_VERSION" \
    || { echo "  FAIL  expected version $EXPECT_VERSION"; exit 1; }
fi

echo "$body" | grep -q '"corebank":"ok"' \
  && echo "  PASS  gateway can reach corebank" \
  || echo "  WARN  gateway health does not report corebank ok"

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 -X POST "$BASE/v1/route/explain" \
       -H 'Content-Type: application/json' -d '{"message":"Please block my debit card"}')
case "$code" in
  2*) echo "  PASS  POST /v1/route/explain -> $code" ;;
  *)  echo "  FAIL  POST /v1/route/explain -> $code"; exit 1 ;;
esac

# Behind Caddy the frontend is served on the same host at /.
if [ "$CHECK_FRONTEND" = "yes" ] || { [ "$CHECK_FRONTEND" = "auto" ] && [[ "$BASE" == https://* ]]; }; then
  curl_ -o /dev/null "$BASE/_stcore/health" \
    && echo "  PASS  frontend healthy (and TLS certificate valid)" \
    || { echo "  FAIL  frontend not reachable at $BASE/"; exit 1; }
fi

echo "Smoke test passed"
