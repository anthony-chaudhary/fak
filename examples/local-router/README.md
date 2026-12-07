# Local Router Quickstart (`hybrid` profile)

`examples/local-router` is a starter hybrid routing setup for `fak serve`.

> **TL;DR:** Run `fak serve` with `accounts.json` and `manifest.json` to keep `private` local-only while falling back to cloud on `default`.

Configured bindings:

- `default`: routes to `local-gpu` (`http://127.0.0.1:8080/v1`) and falls back to `openai` (`gpt-4o-mini`).
- `private`: routes to `local-gpu` with `residency_floor: "local_only"` (fails closed rather than spilling to cloud).
- `frontier`: routes to `anthropic` (`claude-sonnet-4-20250514`) and falls back to `openai` (`gpt-4o`).

You can also generate this setup (or `local-only` / `multi-cloud` profiles) into any directory with:

```bash
fak route init --profile hybrid --out-dir .fak-router
```

## One-Command Run

Offline check that the committed roster and manifest parse and bind (uses
`fak serve --mock`, so no local model server, API keys, or network). The
captured output is in [EXAMPLE-OUTPUT.md](EXAMPLE-OUTPUT.md):

```bash
go build -o fak ./cmd/fak
./fak serve --addr 127.0.0.1:18190 --mock \n  --route-accounts examples/local-router/accounts.json \n  --route-manifest examples/local-router/manifest.json --guard &
curl -fsS http://127.0.0.1:18190/v1/router/status
kill %1
```

## 3-Step Run

1. Export credentials for the cloud fallback/frontier accounts (and ensure your local OpenAI-compatible server is listening on `127.0.0.1:8080`):

   ```bash
   export OPENAI_API_KEY="sk-..."
   export ANTHROPIC_API_KEY="sk-ant-..."
   ```

2. Start `fak serve` with the roster, manifest, and tool-call guard. `fak serve`
   listens on `127.0.0.1:8080` by default, the same port as the local server,
   so give it its own `--addr`; it also refuses to start without a default
   model, so point `--base-url` at the local server (or pass `--mock` to try the
   routing table with no local server and no keys):

   ```bash
   fak serve --addr 127.0.0.1:8090 --base-url http://127.0.0.1:8080/v1 \
     --route-accounts examples/local-router/accounts.json \
     --route-manifest examples/local-router/manifest.json --guard
   ```

3. Inspect live routing and failover state:

   ```bash
   curl -s http://127.0.0.1:8090/v1/router/status
   ```

## How long it takes

Measured on a Windows 11 x86-64 workstation with a prebuilt `fak` binary
(`go build -o fak ./cmd/fak` first; on a cold Go build cache that compile
took about 14 min once on the same machine):

- Step 2 to a 200 from `/v1/router/status`: startup takes 1.1 s to 3.7 s
  wall clock in 9 of 10 starts (`--mock` and `--base-url` alike). One start
  took 35.6 s; we did not isolate why, so budget up to about a minute.
- `fak route init --profile hybrid --out-dir <dir>` takes 3.8 s to 8.2 s
  per run over 2 runs.

None of this includes model inference: request latency depends on your local
server and on the cloud fallbacks.

## What a re-run repeats

- Restarting `fak serve` with the same `accounts.json` and `manifest.json`
  returns a byte-identical `/v1/router/status` body before any traffic
  (988 bytes, same hash over 6 restarts): every route starts `healthy` with
  `cooldown_remaining_ms: 0`.
- `fak route init --profile hybrid` writes byte-identical files on every run.
  They are equivalent to the bundled files here but not byte-identical
  (key order and formatting differ), so diff them as JSON, not as text.
- What varies: once requests flow, route `state` and `cooldown_remaining_ms`
  change as upstreams fail and recover, and that state is in memory only, so a
  restart resets it. Completions themselves come from the upstream models and are
  not deterministic.

## Honest Scope

- This example does not claim a production gateway. the offline check uses `--mock`, so
  it shows the routing table is valid and bound, not that a real model answers.
- It does not prove failover under load. The `failovers` and `cooldown` fields
  stay at zero until requests flow through an unhealthy primary.
- The `local-gpu` account assumes an OpenAI-compatible server on `127.0.0.1:8080`.
  If that server is absent, the offline check still passes; live requests to `default`
  then fall back to the cloud account, and `private` fails closed.
