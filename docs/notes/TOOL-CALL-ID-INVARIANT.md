# Tool-call ID invariant (tool call id reuse, call_text_0)

## Invariant

Every tool-call id that leaves any wire is unique across the conversation: unique against the request transcript and within the response.

## Owner and helper

All minting and checking lives in `internal/agent/toolcall_id.go`:

- `MintToolCallID(prefix)` returns the prefix plus 24 hex characters from `crypto/rand`.
- `UniqueToolCallIDs(calls, transcript, wirePrefix)` replaces any id that is empty, lacks `wirePrefix` (when set), already names an assistant tool call in the transcript, or repeats an earlier call in the same response. It returns the re-minted count.
- `DuplicateToolCallIDs(transcript)` returns the ids that name more than one assistant tool call. It is the detector.

No wire path mints `call_` or `toolu_` ids anywhere else. Non-wire minters remain in offline and test code: `internal/agentopt/cot_pruning.go`, `internal/agenttest/planner.go`, `internal/agent/mock.go`, `internal/bench/fanrun.go`, `internal/gym/scenario_runner.go`, `internal/eveparity/runner.go`. The removed private minters were `call_text_` (nonce plus counter), `call_fak_` (counter), `call_forced_` (counter), `toolu_` (random), and the `call_` remint in `tool_call_remint.go`.

## Wire call sites

| Wire | Call site | Helper call |
|---|---|---|
| Chat, Responses, Gemini (buffered) | `internal/gateway/gateway.go` `completeServed` | `agent.UniqueToolCallIDs(calls, messages, "")` |
| Chat stream | `internal/gateway/stream_proxy.go` | `agent.UniqueToolCallIDs(calls, req.Messages, "")` |
| Responses stream | `internal/gateway/responses_stream_live.go` | `agent.UniqueToolCallIDs(calls, turn.messages, "")` |
| Anthropic buffered | `internal/gateway/messages.go` via `frontDoorToolCalls` | `agent.UniqueToolCallIDs(calls, transcript, "toolu_")` |
| Anthropic stream (passthrough) | `internal/gateway/messages_stream_passthrough.go` via `frontDoorToolCalls` | same |
| Anthropic stream (planner) | `internal/gateway/messages_stream_planner.go` via `emitAnthropicToolUseBlocks` | same |
| Text lift (planner) | `internal/agent/toolcall_fallback.go` `nextTextToolCallID` | `MintToolCallID("call_text_")` |
| Generated ids | `internal/agent/toolcall_fallback.go` `nextGeneratedToolCallID` | `MintToolCallID("call_fak_")` |
| Forced tool choice | `internal/agent/inkernel_render.go` `enforceForcedToolChoice` | `MintToolCallID("call_forced_")` |

The Anthropic front door re-mints a reused `toolu_` id as well as a non-`toolu_` id. The earlier code checked the prefix only, so a reused `toolu_` id leaked on the stream paths.

## Metrics

Both are exposed on `/metrics` (`internal/gateway/metrics_toolcall_id.go`):

- `fak_gateway_tool_call_id_reminted_total{wire}`: ids the wire replaced. Labels are `served`, `chat_stream`, `responses_stream`, `anthropic`, `anthropic_stream_passthrough`, `anthropic_stream`. Non-zero is normal when an upstream reuses ids.
- `fak_gateway_inbound_duplicate_tool_call_id_total`: inbound requests whose transcript already has a duplicate id. It counts requests, not ids, so one duplicate left in a session's history increments it on every later turn of that session. It should stay at 0 on a healthy front door. Growth means a stale front door or a wire that bypasses the helper.

## Contract test

`TestToolCallIDInvariantAcrossWires` (`internal/gateway/tool_call_id_invariant_test.go`) runs one table over chat buffered and stream, Responses buffered and stream, Anthropic `/v1/messages` buffered and stream, and Gemini. Each case replays three upstreams for two turns: `call_text_0` every turn, a reused `toolu_` id every turn, and Inkling text markup lifted by the planner. Turn two carries turn one's emitted id and its tool result. The test asserts that turn two's id differs from turn one's id.

The planner-driven rows also pass on code before this change, because `completeServed` already re-minted there; they pin the invariant against regression. The test that fails on that older code is `TestFrontDoorRemintsReusedToolUseIDFromTranscript`: a reused `toolu_` id reached the client. The Anthropic passthrough arm needs a live Anthropic upstream, so it is covered only at the helper level, not over HTTP.

Unit tests for the helper are in `internal/agent/toolcall_id_test.go`.

## Adding a new wire

- Render every tool call through `agent.UniqueToolCallIDs(calls, transcript, prefix)` before it leaves the process. Pass the request transcript, not just the response.
- Count the reminted total with `recordToolCallRemints(wire, n)`.
- Add a row to the contract test table with the wire's request builder and id parser.
- Do not mint `call_` or `toolu_` ids anywhere else.

## History

Six prior fixes each patched one wire:

- `c7a68816ba`: inkling2 text lift.
- `edd71fa9c1`, `a7829a4636`: native planners.
- `f0c7fbb07e`: chat, Responses, and Gemini.
- `6bbeca11b1`: Anthropic front door.
- `58306d77cd`: all wires.

## Five whys

1. Why did it recur? Each fix patched the wire where the reuse was observed, so the next wire repeated the bug.
2. Why per wire? No owner. Id minting lived in five private functions across two packages, each with its own rule (prefix-only or transcript-aware). The Anthropic front door re-minted only non-`toolu_` ids, so a reused `toolu_` id still leaked on the stream paths.
3. Why no single helper? The invariant was never written down. It lived in commit messages and playbook prose, so each fixer re-derived a local rule.
4. Why did fixers not find prior fixes? The feature index for "tool call id" returned `internal/toolcallcontrol` and `toolproc`, none of the mint or remint sites. No doc or known-issue named the invariant.
5. Why no alarm before an operator noticed? Tests were per wire with no cross-wire contract. The only detector was receipt-only in the fak-private harness eval and never reached the ops summary. The two counters above close that gap.

The full census of id-minting sites lives in the fak-private repository, docs/notes/TOOLCALL-ID-CENSUS-2026-12-01.md.
