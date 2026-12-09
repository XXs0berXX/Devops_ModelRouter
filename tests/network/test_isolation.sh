#!/usr/bin/env bash
# Network isolation test: proves the compliance claim that customer-facing
# services cannot reach the internet, and that the only way out is the egress
# proxy, which only lets through the cloud LLM hosts.
#
# Needs the stack running from the BASE compose file (not the dev override):
#   docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d
# Usage: tests/network/test_isolation.sh
set -uo pipefail

COMPOSE=${COMPOSE:-"docker compose -f deploy/docker-compose.yml --env-file deploy/.env"}
INTERNAL_NET=${INTERNAL_NET:-modelroute_internal}
EGRESS_NET=${EGRESS_NET:-modelroute_egress}
LLM_NET=${LLM_NET:-modelroute_llm_egress}
ALLOWED_URL=${ALLOWED_URL:-https://api.groq.com/openai/v1/models}
BLOCKED_URL=${BLOCKED_URL:-https://example.com/}

pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass + 1)); }
bad() { echo "  FAIL  $1"; fail=$((fail + 1)); }

# Run python inside a service container; exit code 0 means "connected".
py_in() { $COMPOSE exec -T "$1" python -c "$2" >/dev/null 2>&1; }

DIRECT_TCP='import socket; socket.create_connection(("1.1.1.1", 443), timeout=4)'
DIRECT_DNS='import socket; socket.getaddrinfo("example.com", 443)'
NO_PROXY_HTTP='import urllib.request as u; u.build_opener(u.ProxyHandler({})).open("https://example.com", timeout=5)'
# Through the proxy (HTTPS_PROXY env). Any HTTP answer (even 401) means we reached the host.
VIA_PROXY='import sys, urllib.request as u, urllib.error as e
try:
    u.urlopen(sys.argv[1], timeout=10)
except e.HTTPError:
    pass'

echo "== 1. Internal services cannot reach the internet directly"
for svc in corebank gateway; do
  if ! $COMPOSE ps --status running --services | grep -qx "$svc"; then
    bad "$svc is not running"; continue
  fi
  py_in "$svc" "$DIRECT_TCP"    && bad "$svc opened TCP to 1.1.1.1:443"      || ok "$svc: direct TCP to 1.1.1.1:443 blocked"
  py_in "$svc" "$DIRECT_DNS"    && bad "$svc resolved example.com"           || ok "$svc: public DNS lookup fails"
  py_in "$svc" "$NO_PROXY_HTTP" && bad "$svc fetched example.com w/o proxy"  || ok "$svc: HTTPS without proxy blocked"
done

echo "== 2. Any container on the internal network is cut off"
if docker run --rm --network "$INTERNAL_NET" busybox:1.37 \
     sh -c 'nc -w 4 1.1.1.1 443 </dev/null' >/dev/null 2>&1; then
  bad "fresh container on $INTERNAL_NET reached 1.1.1.1:443"
else
  ok "fresh container on $INTERNAL_NET cannot reach 1.1.1.1:443"
fi

echo "== 3. The egress proxy only allows the cloud LLM hosts"
$COMPOSE exec -T gateway python -c "$VIA_PROXY" "$ALLOWED_URL" >/dev/null 2>&1 \
  && ok "gateway -> proxy -> $(echo "$ALLOWED_URL" | cut -d/ -f3) allowed" \
  || bad "gateway could not reach allowed host $ALLOWED_URL through the proxy"
$COMPOSE exec -T gateway python -c "$VIA_PROXY" "$BLOCKED_URL" >/dev/null 2>&1 \
  && bad "proxy let gateway reach $BLOCKED_URL" \
  || ok "gateway -> proxy -> example.com denied"
PROXY_TCP='import socket; socket.create_connection(("egress-proxy", 3128), timeout=4)'
py_in corebank "$PROXY_TCP" \
  && bad "corebank can reach the egress proxy" \
  || ok "corebank cannot even reach the egress proxy (gateway only)"

echo "== 4. Network membership is exactly as designed"
members() { docker network inspect "$1" -f '{{range .Containers}}{{.Name}} {{end}}' 2>/dev/null; }
check_members() {  # network, allowed-name-regex
  local m others; m=$(members "$1")
  others=$(echo "$m" | tr ' ' '\n' | grep -v -E -e '^$' -e "$2" || true)
  [ -z "$others" ] && ok "$1 members: ${m:-none}" || bad "unexpected on $1: $others"
}
check_members "$EGRESS_NET" 'egress-proxy|ollama-pull'
check_members "$LLM_NET" 'egress-proxy|gateway'
internal_flag=$(docker network inspect "$INTERNAL_NET" -f '{{.Internal}}')
[ "$internal_flag" = "true" ] && ok "$INTERNAL_NET is marked internal" || bad "$INTERNAL_NET is not internal"

echo
echo "Result: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
