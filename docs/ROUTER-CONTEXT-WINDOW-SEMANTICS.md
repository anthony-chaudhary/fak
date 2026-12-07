# Router context-window semantics

How a context window is advertised, enforced and respected when `fak agent`
talks to a route through the fak router. Written 2026-12-06 after an Aegis
Inkling run where every turn logged `clamp_source=window_unknown`.

## Where the window comes from

- Each `/v1/models` row carries `context_length` / `context_window`
  (`internal/gateway/http_management.go`, `modelCatalogRow`).
- For a proxied route the value is the backend's own `n_ctx`, probed from
  `/props` or `/slots` and cached for 3 minutes
  (`internal/gateway/upstream_context_window.go`). The caller's model and every
  other route have independent windows.
- The primary served model prefers the planner window, then serve-status
  `MaxCtx`, then the probe. A declared roster `ContextTokens`
  (`internal/modelroute/account.go`) is used for failover admission and, for
  chains, for the advertised minimum (below).
- No source means no field; clients must treat a missing window as unknown.

## What happens on overflow

- The router never trims or truncates a proxied prompt. The backend 400 is
  passed through as HTTP 400 `context_length_exceeded`
  (`internal/gateway/http_upstream_error.go`).
- A failover chain skips hops whose declared window cannot fit the prompt and
  retries the next on an overflow 400 (`chat_route_failover.go`).
- Per hop, when the prompt fits but prompt + requested `max_tokens` does not,
  the hop's output ceiling is clamped to the room left (`clampHopMaxTokens`).

## Fallback chains

The advertised window for a route with a fallback chain is the minimum of the
known positive windows across the chain (probed primary plus each member's
declared `ContextTokens`); unknown members do not veto. A client sizing its
history to the advertised value is therefore safe on every hop that declares a
limit.

## What `fak agent` does with it

- The conversation lives client-side and the full history is re-sent each turn.
- At startup `fak agent` reads the served model's window from
  `<base-url>/models` and stores it in `HTTPPlanner.ContextWindow`
  (`cmd/fak/agent_router_discovery.go`), and prints
  `fak agent: context window N for MODEL ...`. Unknown stays 0 and keeps the old
  behaviour (`clamp_source=window_unknown`, no compaction).
- With a known window the output ceiling is clamped (`max_tokens_clamp.go`) and
  history is compacted before sending: resident history is limited to 60% of
  `window - max_tokens - reply reserve - tool definitions`
  (`internal/agent/history_window_compact.go`, `CompactMessagesWithOptions`). The
  system prefix and the latest turns are kept. An explicit
  `WithCompactHistoryBudget` still wins. Compaction changes the prefix at the
  cut, so one prefix-cache miss follows each compaction.

## Auth

With an explicit `--base-url` and no `--api-key-env`, `fak agent` discovers the
router key (paired node, `FAK_GATEWAY_KEY`, `FAK_ROUTER_GATEWAY_KEY`,
`~/.fak/router/gateway.key`) and sends it only after the endpoint proves it
holds that key (HMAC challenge). Keys are never printed or logged.
