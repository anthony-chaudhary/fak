---
title: "Gateway cold-tool deferral - the 10x floor lever"
description: "The gateway cold-tool-deferral lever (#3232) under epic #3229: deferring cold tool schemas to cut the always-sent context budget's biggest floor."
---

# Gateway cold-tool deferral — the 10× floor lever (#3232)

Part of epic **#3229**. This is the reduction lever for the epic's biggest,
systemic slice: on a fresh guarded session the tool schemas alone are ~35.8k of
the ~41k floor (built-in system tools ~25.9k + MCP tools ~9.9k). To fak's gateway
those are all just `req.Tools` on the outbound Anthropic request — the **one seam**
where the systemic built-in slice is reachable.

## In plain language

Every request Claude Code sends carries the full instruction sheet for every tool
it has, roughly 36k tokens before any work starts. Most of those tools are never
used in a given session. "Deferring" a tool means fak still sends its full
definition but marks it `defer_loading: true`. Anthropic then keeps only a short
index of it in the model's context, and the model loads the full definition by
calling the injected tool-search tool when it needs one. Nothing is removed, so
a deferred tool always stays callable. The cost is one extra search step the
first time the model uses it.

Only Anthropic runs that search tool. So deferral only happens when the request
goes straight through to Anthropic (`anthropicPassthroughFor`). On every other
route (a local OpenAI-wire model via `fak serve --provider openai --claude`,
Gemini, or fak's own engine), this lever does nothing. If Claude Code sent
Anthropic's tool-search descriptor, fak drops it so the local model never sees a
tool it cannot run. Any `defer_loading` marks are dropped as well, so every tool
is sent in full. The in-kernel engine has its own, separate filter
(`agent.DeferColdToolDefs`). It removes cold tools only when the client
advertises its own `ToolSearch` tool, and it uses the same hot list.

Which tools stay loaded ("hot") comes from one list, `agent.DefaultHotToolNames`.
The in-kernel path uses the same list, so the two cannot drift. It covers the
file and shell tools plus every spawner and orchestration tool (Agent, Workflow,
Skill, SendMessage, Monitor, ListAgents, ...). A deferred spawner is a silent
failure: the model never loads it, so it never spawns. A tool the request forces
with `tool_choice` also stays loaded.

Claude Code can defer tools on its own (`ENABLE_TOOL_SEARCH`). When a request
already has a `defer_loading: true` def or a tool-search tool, fak leaves it
alone, so a tool is never deferred twice.

To see what happened, check these:

- **What went cold, per session:** the gateway log line
  `deferred cold tools trace=… tools=…`, printed once per trace.
- **All names ever deferred:** the `defer_cold_tool_names` set.
- **Why deferral did not happen:** the stand-down reasons.
- **Tools the run needed:** `fak_gateway_tool_defer_cold_proposed_total` /
  `defer_cold_proposed` counts deferred tools the model later called. Each one
  needed a search first, so if this number climbs, a tool the runs use belongs
  in the hot list.

## What it does

When enabled, `maybeDeferColdTools` (`internal/gateway/messages_tooldefer.go`)
rewrites the outbound `/v1/messages` body:

- every allowed-but-**cold** custom tool is marked `defer_loading: true`;
- the **hot** core stays eager — `agent.DefaultHotToolNames` (file/shell/web
  built-ins, spawners, orchestration tools), any `tool_choice`-forced tool, and the
  search tool;
- one standard `tool_search_tool` is injected as the new tail (carrying the
  `cache_control` anchor when the client was caching tools).

The provider then loads only the non-deferred defs into context and faults a cold
schema in when the model searches for it. **Load-bearing nuance:** `defer_loading`
does *not* shrink the request bytes — the reduction is provider-side and shows up
in the **OBSERVED** usage relay (`input_tokens` / `cache_read`), never in the
ESTIMATED byte footprint (`fak footprint`, #3230). The measurement that proves the
*after* is `fak_context_value`'s live footprint (#3233) + the provider counters.

## Safety properties (witnessed)

`internal/gateway/messages_tooldefer_test.go` proves:

- cold defs get `defer_loading:true`, the hot core stays eager, one
  `tool_search_tool` is injected;
- the non-tools body bytes (system, messages) are **byte-identical** after the
  splice, and the result **re-decodes** as a valid Anthropic request;
- the transform is **deterministic** — identical input tools[] → byte-identical
  output — so the `cache_control` prefix is stable turn-over-turn and the session
  cache survives (a turn-0-only rewrite would mismatch the client's non-deferred
  turn-1 body and bust the cache every turn);
- an **already-deferred** body (the Claude Code `ENABLE_TOOL_SEARCH` case) is a
  no-op — fak never double-applies;
- **identity on ambiguity** (non-JSON, no tools, only hot tools) — fail-safe.

Metrics: `observeToolDefer` accumulates `deferFiredTurns` / `deferColdCount`
(WITNESSED), the twin of `observeInboundToolPrune`. These fold into the
`AdjudicationSummary` (`DeferColdTurns` / `DeferColdCount`) and surface on two
operator faces (#3531):

- the `/metrics` scrape — `fak_gateway_tool_defer_cold_total` and
  `fak_gateway_tool_defer_turns_total`, the OUTBOUND twin of the inbound
  `fak_gateway_inbound_tools_pruned_total` family;
- the `fak manage` exit summary — a **cold-tool deferral** section printed only
  when the lever fired (a default-off or all-hot session stays quiet), naming the
  cold-def count × turns and flagging that the token drop is **OBSERVED** on
  `/metrics` (provider-side), never a request-byte shrink like the prune lever.

## Default state and the gates behind it

`--defer-cold-tools` / `Config.DeferColdTools`; ablate an A/B arm with
`FAK_ABLATE_DEFER_TOOLS=1`. The `fak guard` front door defaults **on**
(`DefaultDeferColdTools`, the #3537 flip); `fak serve` defaults **off**
(`DefaultServeDeferColdTools`); the embedded `Config` zero value is off. The flip
records #3532 (token delta), #3533 (held accuracy) and #3534 (poison no-bypass)
as closed. The #3536 live-dogfood soak is **still open**: no live Anthropic-wire
A/B receipt exists yet, so treat the guard default as provisional and roll back
with `--defer-cold-tools=false`. The original gates:

1. **Wire constants** — `toolSearchToolType` (`tool_search_tool_regex_20251119`,
   no beta header) must match the account's enabled Tool Search revision. A mismatch is a 400 upstream, which the fail-open path
   turns into a silent identity (never a broken session) — but also never a
   reduction. Confirm against a live account and update the two named constants.
2. **A/B** — arm-on vs `FAK_ABLATE_DEFER_TOOLS`: the OBSERVED provider input
   tokens for the tool slice must drop materially (target: approach Anthropic's
   ~85% tool-def cut) with **held task-completion accuracy** and **no rise in
   poison/quarantine rate**.
3. **Pin/quarantine (#3200)** — the deferred cold tools are exactly what gets
   faulted in later; that fault-in must clear the first-seen quarantine + pin-by-
   hash guard.

## OpenAI-wire lever (local upstream, default off)

**In plain language:** the deferral above only runs when the request goes to
Anthropic. A local model behind the OpenAI wire (for example Inkling through
`fak serve --provider openai` or the router) still gets every tool schema in full.
This lever shrinks those schemas on the local wire. It is off by default.

What it does, in `internal/agent/tool_slim.go`:

- Hot tools (`agent.DefaultHotToolNames`) pass through byte-identical.
- Each cold custom function tool becomes a stub: the name is kept, the description
  is cut to its first line and 120 runes, and the parameters keep only property
  names, property types and the `required` list (descriptions, enums and nested
  bodies are dropped). A stub with no argument skeleton makes the model guess keys,
  so a direct call by name would fail at the client. The skeleton is the minimum
  that keeps that call valid.
  The `strict` mark is kept, so grammar-constrained decoding still applies to a
  strict cold tool. The name is kept on the wire. A cold call's response round-trip
  through the parser is NOT tested; only the outbound name is asserted.
- Hosted, `ResponsesWire`, and nameless tools pass through untouched.
- The transform is a pure function of the tool list. It iterates in order and
  never ranges over a map, so the rendered tools block is byte-stable across turns
  and applying it twice equals applying it once. That keeps the prefix cache stable.

Scope: applied in `openAIAdapter.MarshalRequest` for `ProviderOpenAI` and the OpenAI-spec
helper. `ProviderXAI` is excluded in code. `ProviderOpenAI` cannot be told apart from a
local OpenAI-wire upstream by name, so do not arm the env gate against api.openai.com.

Gate: `FAK_SLIM_TOOL_SCHEMAS=1` arms it.
`FAK_ABLATE_SLIM_TOOLS=1` forces it off for an A/B arm. Unset means identity.
The Anthropic passthrough path is not touched; it never goes through this adapter.

Known limits, to measure before any default flip:

- Cold stubs keep only the argument skeleton (names, types, required). Argument
  descriptions, enums and nested constraints are gone, so cold-call argument quality
  can still drop. Held accuracy on repo chores is the gate before any default-on.
- Decision on the cold-stub argument schema (review finding, CONFIRMED): keep the
  skeleton rather than the bare `{"type":"object"}`, because the bare stub made
  correct direct calls impossible to produce from schema alone. The cost is a few
  tens of bytes per cold tool.
- Telemetry (review nit, deferred): the lever records no runtime counter, so an A/B
  arm can only be confirmed from the env and observed token counts. Adding a counter
  needs a metrics hook in the agent package, which this lane does not own.
- The cold set is classified by name against a fixed hot set. A tool that connects
  mid-session is classified the same way on each turn. This is not a turn-0 pin.
- On the harness slim profile the remaining tools are all hot, so this saves almost
  nothing there. Its value is on non-harness or MCP-heavy clients.
- Not built: the fault-in loop (planner re-invoke per cold call) and a
  `fak_tool_search` injection for the local wire. The `--slim-tool-schemas` serve
  flag is also not wired; only the env gate exists.

Measurement protocol before any default-on: tokenizer-exact tool-block tokens per arm
(full, slim, slim plus lever); observed `usage.input_tokens` per turn via
`fak-sync ops inkling-eval --apply --router`; a byte hash of the rendered tools block
across turns, which must be constant; and held accuracy on repo chores with oracle
and regrade. Run CPU-heavy tests on a leased Aegis node, not the workstation.

### Measured 2026-12-02 (lane head c54e46208d, offline, tokenizer-exact)

Receipt: `docs/context-budget/receipts/openai-wire-tooldefer-20261202.json`.

- Full package: `go test ./internal/agent/... -count=1 -timeout 40m` on Aegis
  (full clone of the lane commits, share lease hwl-048a3b1d88fa291e): 5172 pass,
  9 skip, 0 fail, package ok, 212 s.
- Tokenizer: the embedded GGUF tokenizer of `Inkling-2-Mini-IQ3_QT.gguf` through
  fak `internal/tokenizer`. The count is of the serialized `tools[]` JSON the adapter
  sends, not of the Inkling chat-template text.
- Inputs: real Claude Code 2.1.318 `/v1/messages` bodies captured from a stub
  (no MCP servers attached).

| Profile | Lever | Tool-block tokens | Bytes | 3-turn tools sha256 (constant) |
|---|---|---:|---:|---|
| FULL (23 stock builtins) | off | 18,953 | 62,639 | e554d87e… |
| FULL (23 stock builtins) | on | 18,050 | 59,480 | 45ff2cf8… |
| SLIM (10 harness tools plus DeferredToolPlaceholder) | off | 9,729 | 32,101 | 27428899… |
| SLIM (10 harness tools plus DeferredToolPlaceholder) | on | 9,723 | 32,085 | cb3c9f58… |

- The lever saves 903 tokens (-4.8%) on the FULL profile and 6 tokens (-0.06%) on
  the SLIM profile. On top of the harness slim profile it is effectively zero, which
  matches the design note above: the remaining tools are all hot.
- For the same tool list, the rendered tools block is byte-identical every turn (the transform is deterministic). Real multi-turn Claude Code bodies were not captured, and the Inkling chat-template count and live `usage.input_tokens` were not measured. Strict mode on a stub with its enum dropped needs a grammar-decoding test before the lever is turned on.
- Not measured: MCP tools (no MCP servers in the capture), the Inkling chat-template
  rendering, and observed `usage.input_tokens` (no live run; the lease was spent on the
  full package run). Default stays off.

## Follow-ups

- The A/B scorecard entry (token-delta × held-accuracy × poison-rate) extending
  #3230's footprint scorecard, once a live run exists (#3532).

## Cross-links

- **#3229** — epic. **#3230** — the offline MCP floor scorecard. **#3233** — the
  live `fak_context_value` footprint that measures the after. **#3231** — deferral
  of fak's OWN MCP tools (the same idea at the MCP `tools/list` seam). **#3235** —
  the hybrid ranker so a deferred tool stays re-findable. **#3200** — the
  pin/quarantine guard for the fault-in.
