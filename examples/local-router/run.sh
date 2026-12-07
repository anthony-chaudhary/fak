#!/bin/bash
# run.sh - start `fak serve` on the committed hybrid router config, print the
# live routing status, then stop the server.
#
# Offline by design: `--mock` serves scripted responses, so this needs no local
# model server, no API keys, and no network. It proves the roster and manifest
# parse and bind, not that a real model answers.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
FAK_DIR="$(cd "$HERE/../.." && pwd)"
ADDR="${FAK_ROUTER_ADDR:-127.0.0.1:18190}"
TMP="$(mktemp -d)"
PID=""

log(){ printf '[local-router] %s\n' "$*"; }
cleanup(){ [ -n "$PID" ] && kill "$PID" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT

command -v go >/dev/null || { log "Go not found - install from https://go.dev/dl"; exit 1; }
command -v curl >/dev/null || { log "curl not found"; exit 1; }

FAK_BIN="${FAK_BIN:-$TMP/fak$(go env GOEXE)}"
if [ ! -x "$FAK_BIN" ]; then
  log "building fak (cold Go cache can take several minutes)"
  go build -C "$FAK_DIR" -o "$FAK_BIN" ./cmd/fak
fi

log "roster:   examples/local-router/accounts.json"
log "manifest: examples/local-router/manifest.json"
log "serving on $ADDR (--mock: scripted responses, no model, no keys)"
cd "$FAK_DIR"
"$FAK_BIN" serve --addr "$ADDR" --mock \
  --route-accounts examples/local-router/accounts.json \
  --route-manifest examples/local-router/manifest.json \
  --guard >"$TMP/serve.log" 2>&1 &
PID=$!

for _ in $(seq 1 60); do
  if curl -fsS "http://$ADDR/v1/router/status" >"$TMP/status.json" 2>/dev/null; then
    break
  fi
  kill -0 "$PID" 2>/dev/null || { log "fak serve exited early:"; cat "$TMP/serve.log"; exit 1; }
  sleep 1
done

[ -s "$TMP/status.json" ] || { log "no /v1/router/status after 60s:"; cat "$TMP/serve.log"; exit 1; }
log "GET /v1/router/status"
cat "$TMP/status.json"
echo
