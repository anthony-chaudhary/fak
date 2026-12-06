---
title: "fak CLI Reference — Verbs of the Agent Kernel"
description: "The fak CLI reference: every verb (serve, run, preflight, bench, turntax, agent, recall, dream, debug, policy, hook) for the in-process agent kernel."
---

# fak — the agent kernel

`fak` is the runnable implementation of the Fused Agent Kernel: one Go binary
that puts a policy and quarantine boundary between an AI agent and its tools — with
an external dependency set of two `golang.org/x` modules, so the gateway, the
capability gate, the quarantine, the
audit log, and the metrics all live in that single process (no Python/CUDA stack, no
sidecars). The practical use is gateway-first: keep your existing model or agent host,
front it with `fak serve`, and make tool calls cross a reviewable capability floor
before anything dangerous executes.

Under the hood, every tool call becomes a syscall-like request: adjudicated
in-process, served from a local **tool vDSO** when possible, screened by a
**pre-flight + grammar ladder** before it fires, and admitted through a
**context-MMU** before tool results enter model context.

## `ops run`: execute a bounded OpenCode task through guard

```text
fak ops run --harness opencode --prompt-file task.txt --model MODEL --base-url URL --receipt run.json [--provider openai|gemini] [--policy policy.json] [--audit audit.jsonl] [--api-key-env KEY_ENV] [--timeout 5m] [--opencode-bin PATH] [--auto] [--pure] [--dry-run]
```

Runs an installed OpenCode CLI through `fak guard`. `--provider openai` (default)
uses OpenAI Chat Completions; `--provider gemini` uses OpenCode's native Google
adapter and guard's native Gemini wire, preserving tool-call thought signatures.
For Google, use `--base-url https://generativelanguage.googleapis.com/v1beta`
and `--api-key-env` naming the upstream key; the child uses a placeholder key.
`MODEL` is the upstream model identifier, without an OpenCode provider
prefix. The prompt travels on stdin. Output is streamed; the receipt contains
execution metadata without the prompt or provider response. The working directory
is inherited, so invoke it from the task's checkout.

The runner pins the main and small model to a fresh guarded provider and enables
only that provider. Existing permissions and plugins are preserved. A configured
agent that requires a different provider fails closed. `--auto` explicitly enables
OpenCode's automatic permission approval while preserving explicit denials;
`--pure` explicitly disables external OpenCode plugins. These settings configure a
trusted harness; they are not an operating-system sandbox for malicious plugins.
On Windows, the default discovers npm's native OpenCode executable. Other installs
can provide `--opencode-bin`.

`--receipt` is required for execution. Its parent directory must exist and its
path must differ from the prompt, policy and audit files. Schema `fak-ops-run/1`
reports `status`, `exit_code`, `started_at` and `finished_at`. Success requires
exit zero, a final completed OpenCode turn, and no provider/tool error events.
It proves harness completion, not that the task's assertions are independently
true. Timeout kills the launched process tree and returns 124 with `timed_out`;
cancellation returns 130 with `cancelled`. A scheduler should require both exit
zero and a fresh `succeeded` receipt before running its own artifact checks.

`--dry-run` validates inputs and prints launch metadata without executing OpenCode
or writing a receipt. It does not verify credentials, provider reachability or
OpenCode availability.

### Guarded Pi tasks

```text
fak ops run --harness pi --provider fak --workspace CHECKOUT --prompt-file task.txt --model MODEL --base-url URL --receipt run.json --api-key-file ABSOLUTE_KEY_FILE --api-key-env SAFE_ENV [--timeout 5m] [--policy policy.json] [--audit audit.jsonl] [--pi-bin PATH]
```

Runs an installed Pi CLI through enforcing `fak guard`. Execution requires an
existing workspace, a readable nonempty prompt, model, explicit router base URL
and receipt; the timeout must be positive. The prompt travels through Pi's file
inclusion. `--provider fak` selects the OpenAI-compatible route.

`--api-key-file` requires a paired safe environment variable name and an absolute
path to a regular non-symlink file of 1–4096 bytes. The file must contain one
nonempty visible ASCII token, optionally followed by one LF or CRLF; empty,
multiline, oversized or replaced files are refused. A nonempty ambient value for
the named variable conflicts with file mode. The credential file must differ
from the prompt, policy, audit and receipt files. Alternatively, omit
`--api-key-file` and use the existing `--api-key-env` form to select an upstream
key already in the environment.

File credentials enter only the isolated guard child environment and the
authenticated readiness request, without changing the parent environment or
putting key bytes in arguments. The runner redacts the selected key from child
output and receipt error fields. Before launch, a bounded 1024-token streaming
probe requires matching model identity and a complete valid tool call; truncated
responses still fail closed. The file is checked again before child launch.

Require exit zero and a fresh `succeeded` receipt, then independently check task
artifacts. Harness completion alone does not establish artifact acceptance.

## `compute-trace`: inspect a committed V4.1 Step

Set `FAK_V41_ACTIVATION_TRACE=<path>` in the native V4.1 process to capture
activation checkpoints from its incremental `Session.Step` transaction. The
latest artifact carries the full consumed prefix, absolute token position,
capture ID, terminal outcome, and configured layer/stage coverage. Each layer
requires `q_latent`, `kv_latent`, `attention_projected`, `moe_sum`, and
`residual_streams`; these stages exclude embedding, final normalization, and
logit activations. The 40-layer model requires 200 stage events for one Step.

```text
fak compute-trace summary --in step.json
fak compute-trace first-divergence --ref reference.json --got step.json --step-capture-id ID --step-token N --json
```

Token-level parity against a runnable reference uses vLLM's
`check_logprobs_close` rule: greedy tokens must agree until the first divergence,
and there each side's token must sit in the other's top-k. The reference is a
recorded `fak.reference_oracle.v1` (or legacy per-model oracle) file or a live
llama-server; a text-only `/v1/completions` candidate is segmented against the
reference's pieces (`method: text_pieces`).

```text
fak compute-trace logprobs --endpoint http://node:8080 --ref oracle.json --topk 5 --json
fak compute-trace logprobs --endpoint http://127.0.0.1:8080 --ref http://127.0.0.1:8091 --api openai
```

Retain the ID and absolute token from `Session.LastV41ActivationCapture()` for
the desired Step, and check its `Published`, `Current`, and `PublicationError`
fields before comparing. The bounded summary inspects the supplied artifact;
it cannot identify a later unpublished attempt. Bind the CLI comparison to the
independent session receipt. A full-forward reference must carry the same full input prefix;
comparison selects its matching absolute token and requires complete selected
stage coverage. The numerical tolerances retain their existing meaning.
Missing, stale, dropped, aborted, incomplete, or mismatched Step captures refuse
committed Step comparison. Legacy artifacts retain `sampled_numerical` scope.

Capture publication uses one latest artifact path, so another attempt can
replace it. `Current` records process-local publication identity rather than
monitoring external file edits. The session diagnostic receipt reports publication status separately
from token execution. A diagnostic write failure after commit leaves the token
committed exactly once. Complete captures establish internal evidence coverage;
external parity requires an independently produced, source-bound reference.

### V4.1 runtime knobs

| Variable | Values | Effect |
| --- | --- | --- |
| `FAK_V41_ACTIVATION_TRACE` | file path | Captures the latest committed `Session.Step` activation checkpoints (above). |
| `FAK_V41_ROUTED_TOPK` | unset, `1`..`6`, `auto` | Keeps the router's top N of the published top-6 routed experts and renormalises their weights. Fewer experts means fewer routed-expert bytes per token. Unset means 6. `auto` picks 5 when the GPU shares host RAM or has 16 GiB of VRAM or less, and 6 otherwise. It also picks 6 while no device probe is registered. Out-of-range values are refused (`ErrV41RoutedTopK`). Quality is not gated yet: 5 must pass `TestV41RoutedTopKQualityGate` (mean KL <= 0.006 against top-6, `FAK_V41_GGUF`) before it becomes a default. |

## `runtime-capabilities`: inspect the deployable runtime before payload load

```text
fak runtime-capabilities [--receipt-schema fak-runtime-capabilities/1|fak-execution-mode-receipt/1] [--backend NAME] [--prefer-backend NAME] [--fallback-policy pin_or_refuse|local_cpu_degraded] [--cpu-envelope ID] [--placement local_only|prefer_local|remote_allowed] [remote gate flags]
```

The default remains `fak-runtime-capabilities/1`. Opt into `--receipt-schema fak-execution-mode-receipt/1` for the uniform execution record. Its closed modes are `local_accelerator`, `local_cpu_degraded`, `remote_backed`, `offline_control_mock`, `offline_model_backed`, `control_only`, and `refused`; status and audit views carry explicit evidence states; independently observed views must agree or the receipt refuses, while the pre-payload projection marks both views `unwitnessed`. Model-backed records require exact engine, model, and local backend or remote provider evidence. A native/performance record is invalid unless `engine` is exactly `fak-native`, so engine substitution cannot masquerade as native execution. Unknown and unavailable facts are emitted as `unknown` or `unwitnessed`, not inferred.

`--execution-mode-fixture MODE` is available only with that opt-in schema. It emits deterministic schema coverage for one of the seven modes and stamps `witness.status: "fixture"` plus `witness.certification: "unwitnessed"`; it is not clean-host, device, provider, or model-execution evidence. Receipt collection is a bounded projection of the already-built capabilities report and performs no payload load or outbound probe.

Emits stable, machine-readable `fak-runtime-capabilities/1` JSON. The command performs no model-weight load and keeps three states separate: the executable runs, the governed control plane runs, and a fak-native model backend can execute for the requested policy. `--backend` remains an exact lookup: unknown, uncompiled, unavailable, or platform-unsupported backends return structured reasons and remediation without falling back to `cpu-ref` or another engine.

`--prefer-backend` is the explicit degraded-mode seam. When the preferred backend is unavailable, `--fallback-policy local_cpu_degraded` may select `cpu-ref` only if an exact `--cpu-envelope` row from `supported_cpu_envelopes` matches the host and the pre-load host-RAM budget clears. Unsupported or over-budget CPU fallback requests refuse before payload load, and the report emits a `local_cpu_degraded` receipt naming the requested backend, the selected `cpu-ref` path, the supported envelope, and the accelerator refusal reason. The optional `--goos`, `--goarch`, `--host-total-ram-bytes`, and `--host-free-ram-bytes` flags are diagnostic overrides for witness capture.

`--placement remote_allowed` adds an explicit remote admission path after an unavailable `--prefer-backend`; `local_only`, `prefer_local`, exact `--backend`, and pinned-native requests never use it. The caller must exactly match `--remote-target` with `--authorize-remote-target` and declare provider, engine, model, endpoint class/region when applicable, boundary state classes, egress, credential name/presence, TLS/proxy, reachability, timeout, retry ceiling, and budget. The machine-readable `remote_placement` receipt names local `fak` control-plane ownership and the remote execution trigger and gates. This command performs no outbound traffic and accepts no credential secret. It never silently chooses llama.cpp, Ollama, a provider, or a future fak cloud target.

The report includes `goos`, `goarch`, build tags, host memory, registered backend names/classes/tiers, portable `cpu-ref` status, supported CPU envelopes, `engine: "fak-native"` when execution is available, and `payload_compatibility: "supported" | "refused" | "not_checked"` for explicit CPU-envelope admission. This is distinct from `fak preflight`, which adjudicates a tool call against policy and grammar.
## `native-performance`: query the raw-model hill climb

`fak native-performance` renders the committed Qwen3.8-27B optimization graph as a
human checklist/table. It preserves the original Metal P32/T64 aggregate rungs and
adds independently attributable levers in separate pinned Metal and CUDA/A100
envelopes.

```bash
fak native-performance
fak native-performance --json
fak native-performance --baseline metal.command-buffer-amortization > baseline.json
fak native-performance --attach-receipt RECEIPT --system-baseline ATTESTATION --out NEXT
fak native-performance --compare baseline.json --candidate candidate.json
fak native-performance --profile profile.json
fak native-performance --profile-next profile.json
fak native-performance --gate gate-request.json
fak native-performance --next
fak native-performance --dot
```

`--json` emits the validated typed graph. `--next` deterministically prints the first
dependency-ready unwitnessed lever, its owning issue, and exact receipt requirement.
`--dot` emits deterministic Graphviz DOT with dependency/conflict edges and separate
envelope clusters; fak does not invoke Graphviz.

`--baseline LEVER` emits the versioned pre-change receipt template for that lever and
pinned envelope. `--compare BASELINE --candidate CANDIDATE` validates both receipts and
emits a deterministic JSON comparison. It refuses envelope/control drift, absent
repetitions or native execution identity, nonzero fallback, private path/host details,
and undeclared multi-axis changes. Templates contain `FILL_*` placeholders and are not
benchmark evidence until capture fills every required field and validation succeeds.

`--profile FILE` strictly decodes `fak-native-performance-profile/v1`, validates it, and
emits a deterministic bottleneck classification as JSON. `--profile-next FILE` also
returns the recommended lever and preserves any accepted `selection_override` in the
JSON result. These modes already select JSON output, require a nonempty path, and cannot
be combined with `--json` or another output mode. A recommendation that contradicts the
selected envelope's dependency-ready graph-order lever is refused unless
`selection_override` carries a positive issue number and a nonempty, scrubbed
issue-backed reason. A recommendation whose own dependencies are not enabled is never
returned as “next,” even with an override.

Profile execution must name `fak-native`, use zero fallback, and match the selected
envelope's `forward_path` exactly. The six phase starts are finite and non-negative,
durations are finite and positive, and phases may not overlap. Every backend counter is
required: count and capacity fields that form the capture are positive; non-negative
elapsed or achieved values may be zero only where zero is semantically meaningful; CUDA
occupancy stays in `[0,100]`, peaks are positive, and achieved values cannot exceed their
matching peaks.

The optional `counter_window` declares which interval the backend counters describe.
Its required non-null fields are `backend`, `phase`, `start_milliseconds`,
`duration_milliseconds`, and `decode_steps`. The backend must match the selected
envelope, the phase must be `steady-decode`, and both time bounds must exactly match
that phase. `decode_steps` must equal the envelope's decode-token count minus its
separately measured first token (63 for a 64-token decode). Malformed or mismatched
windows fail validation. An omitted or `null` window preserves a legacy profile's
counters but yields `insufficient-evidence`, low confidence, and no recommended lever;
`--profile-next` exits 1 without writing JSON. Older strict readers reject profiles
containing the new field; use a compatible reader for scoped captures.

Optional `host_launch_milliseconds` and `host_setup_milliseconds` inside the window
are independently measured, exclusive host durations, including explicit zero.
When either is present, `host_timing_source` must be `host-monotonic-exclusive`;
otherwise the source must be empty. Each duration is finite and non-negative, and
their sum cannot exceed the window wall time. Backend wait or synchronization time
also cannot exceed that wall time, but is checked separately rather than added to
host durations. GPU time is never subtracted from wall time to infer CPU time.

Only matching windows authorize bottleneck inference. A measured launch or setup
component at least 30% of wall time can select launch-bound or CPU-orchestration-bound
(launch wins a tie), followed by synchronization at 30%, then backend bandwidth or
compute evidence. Raw launch or command-buffer counts do not establish launch cost
or override measured device evidence. Weak device evidence without measured host
timing remains insufficient. The current modelbench lifecycle capture leaves the
window absent because its counters span multiple phases; it retains its full
execution and fallback receipts without asserting steady-decode timing.

Metal and CUDA counter blocks remain separate and are never normalized into a synthetic
cross-backend score. Manifest-declared `counter_comparisons` are unsupported in v1 and
fail closed. Dispatch attribution must either contain nonempty, single-lever records for
the selected envelope or use `attribution_unavailable` with one of the closed typed
reasons and a scrubbed detail; omission is not treated as unavailability.

Profile v1 requires the complete backend counter block and never substitutes a missing
counter with numeric zero. A capture tool that cannot expose a required counter may still
retain its scrubbed artifact, but it remains explicitly unclassified until a compatible
capture or a future typed counter-unavailability schema exists.

Each lever reports a stable ID, platform/envelope applicability, independent enabled
state and present/partial/absent status, dependency and conflict IDs, a
provenance-labelled expected planning effect, a separately receipt-backed witnessed
effect or `null`, owning issue, and next witness. Validation fails closed on cycles,
conflicts, cross-envelope edges, invalid applicability, duplicate IDs, and
expected/witnessed evidence conflation.

The command performs no model execution. Every execution envelope remains fak-native;
llama.cpp appears only as an explicitly selected parity/reference comparison. The
current 3.3 tok/s Metal fak-native witness and 6.966061 tok/s llama.cpp comparison
remain separately classified and only approximately comparable until #8697 captures
a joint matched receipt. CUDA #8635 targets are hypotheses, not measurements, and are
never combined with the Metal throughput curve. Graph semantics, the update checklist,
strict synthetic fixture status, and source provenance are in
[`NATIVE-PERFORMANCE-HILLCLIMB.md`](benchmarks/NATIVE-PERFORMANCE-HILLCLIMB.md).

## `bench system-baseline`: qualify one benchmark repetition

Wrap exactly one repetition, including its quiet pre-command baseline, and retain the
versioned attestation:

```bash
fak bench system-baseline --baseline-duration 2s --interval 250ms --max-sampler-duty-percent 10 --out system-rep-1.json -- <one benchmark repetition>
fak bench system-baseline --verify system-rep-1.json
fak native-performance --attach-receipt RECEIPT --system-baseline ATTESTATION --out NEXT
```

`--verify` strictly decodes and validates an existing attestation without running a
command. A `clean` verdict means the required CPU attribution is available and the
configured contamination ceiling was met; `investigate` means contamination was observed
or required attribution is unknown; `invalid` means the window or command cannot be used.
The attestation reports sampler wall duty separately for the baseline and command windows.
Duty above `--max-sampler-duty-percent` produces `investigate`; the wrapper never corrects
CPU or throughput for sampler cost and never silently drops a sample.

Run the attachment command once per repetition, passing each `NEXT` receipt as the next
call's `RECEIPT`; attestations append in repetition order. The first attachment upgrades a
legacy `fak-native-performance-receipt/v1` to the current schema (v3), and attachment refuses to overfill the
1:1 `system_baselines`/`repetitions` sequence. Each repetition stores the exact attached
attestation digest; digest mismatch or reuse is rejected.

A strict `fak-native-performance-gate-policy/v2` must set both
`require_system_baseline: true` and `allow_sampled_system_baseline: true` to accept the v1
sampler's `sampled_pid_ppid_tree` coverage. Without that explicit sampled-coverage opt-in,
even a valid `clean` attestation produces an `investigate` gate result.

By default the artifact contains aggregate data only. `--top-consumers` opts into as many
as five scrubbed executable-image and PID records; this is local, high-cardinality evidence
and should be omitted from public artifacts unless needed. V1 samples host totals and
PID/PPID-tree CPU and RSS on Linux and Windows. It does not yet capture PSI, cgroup or Job
Object accounting, GPU activity, or complete short-lived-descendant attribution.

## `dup cache-maintain`: bound the shared token-window cache

`fak dup cache-maintain` runs the same nonblocking retention seam used after a
cache-backed duplication index build. Human output and `--json` receipts include exact
before/after bytes and entry counts, removed entries, stale atomic-write temps, skipped
locked files, configured limits, and a typed verdict.

```bash
fak dup cache-maintain --repo .
fak dup cache-maintain --repo . --json
fak dup cache-maintain --repo . --max-bytes 268435456 --max-entries 10000 --temp-grace 24h --json
```

The default cache is under Git's common directory, bounded to 256 MiB and 10,000 JSON
entries; `.entry-*.tmp` files receive a 24-hour active-write grace. See
[`docs/token-cache.md`](token-cache.md) for environment overrides, concurrency behavior,
disable semantics, and rollback.

## `goal`: canonical intent across harnesses

`fak goal` keeps durable user intent separate from an execution root or session. Bind only stable identities explicitly supplied by a harness; never derive identity from a title, prompt, task, issue text, or registration ID.

```bash
# Create one canonical goal, then bind harness-native identities to it.
fak goal create --title "Improve fleet observability" --actor operator --authority user
fak goal bind --id goal_<hex> --namespace claude:goal --external-id <claude-goal-id> --actor claude --authority harness
fak goal bind --id goal_<hex> --namespace codex:goal  --external-id <codex-goal-id>  --actor codex  --authority harness

# Resolve at a launch boundary. Read env.FAK_GOAL_ID from the versioned JSON and
# export it for the child; an unknown or ambiguous binding exits nonzero.
fak goal resolve --namespace claude:goal --external-id <claude-goal-id>
```

Canonical lifecycle is separate from execution completion. New goals default to `independent_witness_required`: harness, agent, and operator assertions may be recorded elsewhere but cannot terminalize canonical truth. Supply a durable independent witness, and reopen explicitly before replacing an incompatible terminal outcome.

```bash
fak goal transition --id goal_<hex> --lifecycle achieved --evidence-class independent_witness --evidence-author <judge> --evidence-ref <artifact>
fak goal reopen --id goal_<hex> --evidence-author operator --evidence-ref <decision-record>
fak goal show --id goal_<hex> # includes append-only outcome_evidence
```

Inspect the exact execution topology behind a canonical goal without scanning the journal. The versioned JSON groups registrations by `root_registration_id` and preserves each runtime, session/thread, attempt, state, and witness field.

```bash
fak goal topology --id goal_<hex>
```

Historical roots stay unbound unless an operator supplies an independent witness. Preview the exact root records first, then apply; the command also records a typed `fak:session-root` binding in the canonical registry.

```bash
fak goal backfill-root --id goal_<hex> --root-registration-id <root-id> --witness <artifact-ref> --actor operator --authority operator-declared
fak goal backfill-root --id goal_<hex> --root-registration-id <root-id> --witness <artifact-ref> --actor operator --authority operator-declared --apply
```

The same lookup contract supports explicitly witnessed `fak:trajctl`, `github:issue`, and `dos:unit` bindings. An optional `--revision` selects one external revision; omitting it fails closed if several revisions match. Fak does not introspect Claude or Codex state automatically. If a harness supplies no stable identity, launch without `FAK_GOAL_ID` and the execution root remains explicitly unbound.

## `microcontextdemo`: bounded logical-context fabric

`microcontextdemo` is the research/demo CLI for one immutable agent base serving bounded physical model slots across 100, 1,000, and 10,000 logical contexts. It is a separate demo binary, so invoke it with `go run ./cmd/microcontextdemo` rather than as a `fak` subcommand.

```bash
# Offline LCD floor: deterministic scheduler/shared-base semantics, not model tokens/s.
go run ./cmd/microcontextdemo -selfcheck -contexts 10000 -workers 64

# Verify captured controlled witnesses.
go run ./cmd/microcontextdemo -verify-kernel-prefix-ab experiments/microcontext/s2b-gcp-inkernel-prefix-ab-pass-2026-08-07.json
go run ./cmd/microcontextdemo -verify-quality experiments/microcontext/s5-gcp-1000-cuda-outcomes-2026-08-07.json
go run ./cmd/microcontextdemo -verify-health-scorecard experiments/microcontext/s5-gcp-1000-cuda-health-scorecard-2026-08-07.json
```

Core live flags match `microcontextdemo -h`: `-endpoint`, `-model`, `-provider`, and `-hardware` declare endpoint provenance; `-contexts` and `-workers` separate logical orchestration from bounded physical execution; `-request-timeout` and `-run-timeout` bound calls and runs. The API-only admission envelope uses `-api-concurrency`, `-api-rpm`, `-api-tpm`, and `-api-spend-micros`. Real in-kernel compatibility batches use `-gguf`, `-compat-batch-hardware`, `-compat-batch-size`, and `-compat-batch-execution`.

All artifact modes have explicit `-verify-*` counterparts in `-h`. The research contract and claim boundaries are in [`docs/research/micro-context-fabrics.md`](research/micro-context-fabrics.md); captured artifacts are indexed in [`docs/research/README.md`](research/README.md).

## Use fak with your coding agent (Claude Code, Cursor, …)

If you drive a coding agent, fak fits in two ways:

- **In front of the model** — point your agent's `ANTHROPIC_BASE_URL` (or OpenAI
  base URL) at `fak serve`, and every tool call the model proposes is
  denied / repaired / quarantined by the kernel before your agent runs it. No
  agent-side changes; the Anthropic `/v1/messages` and OpenAI
  `/v1/chat/completions` wires are both adjudicated, and a dropped or repaired
  call comes back with an in-band `[fak]` note so the agent adapts instead of
  looping. Witnessed live on macOS + Windows with the real Claude Code CLI:
  [`DOGFOOD-CLAUDE.md`](https://github.com/anthony-chaudhary/fak/blob/main/DOGFOOD-CLAUDE.md) (one command — `scripts/dogfood-claude.sh`,
  or `scripts/dogfood-claude.ps1` on Windows).
- **As an MCP server** — `fak serve --stdio` exposes the kernel's verbs
  (`fak_adjudicate`, `fak_syscall`, `fak_admit`, …) as MCP tools, so your agent
  can ask the kernel for a verdict before it runs a tool, or screen a result it
  executed itself through the exfil floor. Copy-paste config + the tool catalog:
  [`examples/mcp/`](https://github.com/anthony-chaudhary/fak/tree/main/examples/mcp) (drop [`examples/mcp/.mcp.json`](https://github.com/anthony-chaudhary/fak/blob/main/examples/mcp/.mcp.json)
  in your project root for Claude Code).

Both put the **same reviewable capability floor** (`--policy floor.json`) on every
tool call. New here? The fastest "feel it" is the no-credential boundary below;
the fastest "use it for real" is the dogfood path above.

## Console settings

`fak console settings` is the dedicated view for persisted console preferences. It
lists every safe registry-backed setting even before `~/.fak/console.json` exists,
including its effective value, source, allowed options, and copyable set/reset
commands. Use this five-stage workflow:

```bash
# 1. Find the canonical settings pane in the console command map.
fak console help

# 2. Inspect effective values and whether each is built-in or saved.
fak console settings

# 3. Save one preference.
fak console settings --set-default issues.top=40

# 4. Reset that preference to its built-in value.
fak console settings --unset-default issues.top

# 5. Verify the effective value and source after either change.
fak console settings
```

The default file is `~/.fak/console.json`; `FAK_CONSOLE_FILE` changes it, and
`--path FILE` selects one file for a settings command. Mutations validate the full
configuration before atomically replacing that file with user-only permissions.
`fak console config` remains a compatibility alias, but help and pane discovery
advertise only `settings`. The [captured 72×24 render](https://github.com/anthony-chaudhary/fak/blob/main/docs/_witnesses/tui-settings/settings-render.txt)
shows a loaded file, built-in values, allowed options, copyable actions, and one
saved value without a key, model, network call, or GPU.

On the in-front-of-the-model path, an upstream rate limit **never sleeps past your
client**. fak absorbs short waits in-handler — the transient backoff schedule caps
at 30s, and a provider-named wait that fits under the ceiling is simply slept, which
is the right UX for a throttle. But when the honored wait is longer than a wrapped
client can hold a request open, sleeping is structurally uncompletable: your agent's
own request timeout (~300s for Claude Code) fires first, so the wait burns futile
client-side retries and then dies with an opaque timeout that names none of the
rate-limit truth fak already holds. Past the ceiling fak therefore stops retrying and
hands the truthful response downstream instead — the real upstream status (429, or
529 for an overload), the provider's own `Retry-After` header verbatim, and the
distinct `upstream_retry_ceiling` error code, so a Retry-After-honoring harness backs
off correctly and a supervisor can park the turn across the reset rather than
hammering it. `FAK_INHANDLER_WAIT_CEILING` sets the boundary (any Go duration,
default `90s` — safely under that ~300s client timeout — clamped to `[0, 1h]`; `0`
disables the ceiling and restores absorb-everything). The total retry budget
(`FAK_PLANNER_RETRY_BUDGET`, default 4h) still bounds the loop overall, but on this
proxy path it is deliberately **not** reachable in-handler: riding out a longer
window is a supervisor's job (`fak manage`), not a sleeping request handler's.

## Try the boundary first

Run the no-credential proof before reading the architecture:

```bash
go run ./cmd/fak policy --check examples/customer-support-readonly-policy.json
go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args "{}"
go run ./cmd/fak preflight --policy examples/customer-support-readonly-policy.json --tool search_kb --args "{}"
```

The policy denies the refund and allows the search.

## Try the live gateway

The boundary above is offline. To put the gate **in front of a real model** over
OpenAI-compatible HTTP, run `fak serve`: it fronts any OpenAI-compatible upstream
(Ollama / vLLM / llama.cpp / a cloud provider). By default `fak serve` is a **raw
inference pipe**: requests and tool calls/results pass through with zero interception
processing. Arm the tool guard with `--guard` (or `FAK_GUARD=on`) and every
`/v1/chat/completions` then denies / repairs / quarantines the tool calls the model
proposes and screens inbound tool results (secret/PII masking, injection quarantine)
before returning the survivors.

```bash
ollama serve &                         # any OpenAI-compatible server on :11434
ollama pull qwen2.5:1.5b
go run ./cmd/fak serve --addr 127.0.0.1:8080 \
  --base-url http://localhost:11434/v1 --model qwen2.5:1.5b
# from a second terminal:
curl -s http://127.0.0.1:8080/healthz                       # liveness
curl -s http://127.0.0.1:8080/metrics | head                # Prometheus scrape
```

Point any OpenAI client at `http://127.0.0.1:8080/v1`. `fak serve` also speaks the
Anthropic `/v1/messages` wire, exposes `/metrics` + `/debug/vars`, and takes
`--policy floor.json` + `--require-key-env VAR` to harden it. The tool-guard posture —
whether the router intercepts the tool plane at all — is **raw pass-through by
default**; `--guard` (env `FAK_GUARD`) arms tool-call adjudication + tool-result
screening, and the resolved posture is stated in the startup messages
([router tool-guard defaults](architecture/router-tool-guard-defaults.md)). The
context plane is raw by default too: no oversize tool-result paging
(`--ctx-paging`, env `FAK_CTX_PAGING`), no old-tool-result elision or
restore-tool injection (`--chat-elide`, env `FAK_CHAT_ELIDE`), and the per-lever
savers (`--ctx-view-budget`, `--compact-history-budget`, `--elide-result-bytes`,
`--elide-stale-reads`, `--vcache-anchor`, `--defer-cold-tools`) all default off —
each re-arms by name
([serving-router context-plane defaults](architecture/serve-context-plane-defaults.md)).
The gateway's own
lease-admission posture (what its floor does with a refused write after the kernel
allowed the call) is set by `--workspace-admission open|permissive|strict`
(default `open`: admit-and-log with `would_deny` forensic records; `permissive`
admits DEFAULT_DENY-class only; `strict` enforces every refusal; env:
`FAK_WORKSPACE_ADMISSION`). `--workspace-admission-permissive` remains as the legacy
compat lever (env: `FAK_WORKSPACE_ADMISSION_PERMISSIVE`); kernel policy denials are
never affected. One caveat worth
knowing up front: `stream:true` SSE is **synthesized from the finished,
already-adjudicated turn** — well-formed, but not true token-by-token streaming. (The
client's `max_tokens`/`temperature`/`top_p`/`stop` are now forwarded per request, so
long completions are no longer truncated.) Full walkthrough (Tiers 0–2):
[`GETTING-STARTED.md`](https://github.com/anthony-chaudhary/fak/blob/main/GETTING-STARTED.md).

> **Status: shipped & benchmarked** (release version comes from the single source of truth at
> the root [`VERSION`](https://github.com/anthony-chaudhary/fak/blob/main/VERSION) file). `go build`/`go vet`/`go test ./...` green across the
> internal packages, CI green, and the A/B benchmark gate passes. Confirmed not by self-report
> but by the DOS truth syscall (`dos_verify`): the shipped line runs from **`v0.1.0`** (the
> syscall skeleton, sha `c72ddf1`) through **`v0.2.0`** (model fusion + security substrate +
> gateway) and **`v0.2.1`** (gateway hardening + the turn-tax bench). Note: `dos verify` on
> the v0.2.0/v0.2.1 release-bump tags returns `shipped:false` because those commits touch only
> `VERSION` + release notes; the actual code ships across the commits each tag caps (see
> `../STATUS.md` §1 for the caveat). The truth syscall confirms the *code* ships, not the
> version bump — see `../docs/releases/`.
>
> **What v0.2 added on top of the v0.1 syscall skeleton** (each its own witnessed lane):
> a **real model fused into the kernel** (a pure-Go SmolLM2-135M forward pass, every rung
> proven bit-for-bit vs HuggingFace, then made parity-fast — `MODEL-BASELINE-RESULTS.md`);
> a **kernel-authored security substrate** (information-flow control, a trust/provenance
> classifier, plan-CFI, an effect-verifying witness gate, and a normalize-and-rescan
> admission driver — the kernel stops believing the model's self-reports); a **gateway**
> (`fak serve`) fronting the syscall boundary over OpenAI-compatible HTTP + MCP; a durable
> **session core-dump + context debugger + dream cleanup** (`recall` / `fak debug` /
> `fak dream` — a quarantine that survives the process boundary, plus an offline
> re-screen/prune pass, `RECALL-RESULTS.md` / `CDB-RESULTS.md` /
> `MEMORY-DREAM-CLEANUP-RESULTS.md`); and a dedicated
> **turn-tax benchmark** (`fak turntax`) pricing the extra error-code model turn the
> 1-shot kernel deletes. The `fak agent` verb still drives the **live** turn-count A/B
> (real Gemini + local Qwen2.5, transcript-hashed) — see `LIVE-RESULTS.md`.

### Live dashboards

The default listener serves a lightweight live dashboard at [http://127.0.0.1:8080/](http://127.0.0.1:8080/). It polls `/healthz` and `/metrics` every five seconds and keeps its last good values through a failed refresh.

**Rich dashboards are lazy.** Selecting one shows startup progress, reuses a healthy Grafana at `http://localhost:3000`, or asks Docker Compose to start the bundled `tools/grafana/docker-compose.yml` stack on demand. FAK does **not** start Docker Desktop or another Docker daemon. Once Grafana is ready, the same route redirects to the selected dashboard. No Docker or Grafana probe runs before the first click.

For an owned bundled start, FAK derives the Prometheus target from the gateway's actual bound listener. A gateway on `127.0.0.1:61666`, for example, is scraped through Docker's host bridge on port `61666`; FAK does not widen the gateway bind to `0.0.0.0` or otherwise expose it off-host. Startup writes a temporary Prometheus config and passes it to Compose through `FAK_PROMETHEUS_CONFIG`; the tracked `tools/grafana/prometheus.yml` remains unchanged.

Environment controls:

- `FAK_GRAFANA_URL=https://grafana.example` reuses an existing HTTP(S) Grafana endpoint instead of Docker.
- `FAK_GRAFANA_COMPOSE=/path/to/docker-compose.yml` selects a Compose bundle for on-demand startup. The bundle must retain the `${FAK_PROMETHEUS_CONFIG:-./prometheus.yml}` mount used by the shipped Compose file.
- `FAK_DASHBOARDS=off` disables only Rich dashboards; the lightweight live dashboard stays available.

Lifecycle and ownership:

- If Grafana is already healthy at `http://localhost:3000`, FAK adopts it without running Compose and leaves it running when the gateway exits.
- If the click starts the bundled Compose stack, that gateway owns it, stops it when the gateway exits, and removes its temporary Prometheus config after Compose is down.
- FAK never starts Docker Desktop. If Docker is stopped, start Docker and click again (or set `FAK_GRAFANA_URL`).
- After a Docker or host restart, restart Docker and the gateway, then click a rich dashboard again so the on-demand check/start path runs against the live gateway address.

Missing Docker, missing bundle files, an unavailable gateway listener address, startup errors, readiness timeout, and unsafe URLs render an actionable failure page instead of silently changing behavior.
## Syscall subsystem check — useful, not the headline KPI (call-mix-independent)

`fak bench --suite tau2-smoke` replays a frozen tool-call trace through the one
binary and times the **in-process tool-call adjudication boundary** against a
**spawned-hook baseline** measured on the same machine (the same `Fold` decide, two
transports — apples-to-apples):

```
in-process adjudication p50 : 2,427 ns
spawned-hook        p50     : 6.913 ms  (process-per-decide, this machine, n=100)
SUBSYSTEM CHECK (gate_primary): pass   (~2,849x fusion speedup)
```

This is a **subsystem regression sentinel**, deliberately **not** the headline
product KPI: it is independent of the tool mix — it times the adjudication fold,
not the workload, so a low vDSO hit-rate can never turn it red — but it does not
prove production readiness, model quality, serving throughput, or the 45x fleet
claim. (For speedup figures: 45× = Phase-0 batched-decode gate currently failing at
40.98×; ~60× = headline session wall-time vs naive stateless; ~1.5–4× = realistic
gain vs tuned warm-cache stack.) The vDSO hit-rate and token savings are reported
as **soft UPSIDE secondaries**, never the gate. See `STATUS.md` §2 and `CLAIMS.md`
(unit 82).

## `fak harness model-set`

`fak harness model-set` is the generated-harness model dependency lifecycle. It composes the shipped strict intent, normalized inventory, deterministic resolver, canonical lock, and startup-receipt packages; it does not download artifacts, contact providers, or construct model servers.

```bash
# Resolve the generated harness's role requirements into its build/init handoff.
fak harness model-set resolve \
  --intent harness.model-set.json \
  --inventory model-inventory.json \
  --out harness.model-set.lock.json

# Read and verify the lock without changing it.
fak harness model-set inspect --lock harness.model-set.lock.json --json

# Re-evaluate current witnessed facts at startup/CI and persist the decision.
fak harness model-set selfcheck \
  --lock harness.model-set.lock.json \
  --inventory model-inventory.json \
  --receipt harness.model-set.receipt.json \
  --as-of 2030-01-02T12:00:00Z
```

`resolve` defaults evaluation to the inventory's authored `as_of`, so identical inputs rerun byte-for-byte. It writes `harness.model-set.expectation.json` beside the conventional lock and publishes the canonical lock last as the commit point; an incompatible or malformed resolution never replaces the prior lock. Target defaults are the current Go OS/architecture with `accelerator=none` and `runtime=mixed-runtime`; generated cross-target builds should set `--os`, `--arch`, `--accelerator`, and `--runtime` explicitly. `--expectation` overrides the expectation-sidecar path.

`selfcheck` defaults `--intent` to `harness.model-set.json` and the expectation to `harness.model-set.expectation.json` beside the lock. It reads only local files, independently re-runs compatibility at `--as-of` (current UTC when omitted), writes a canonical receipt for both compatible and incompatible decisions, and never probes the network. Exit `0` means compatible, `3` means a typed incompatibility was captured in the receipt, `2` is usage, and `1` is invalid input or I/O. Unknown, stale, malformed, mismatched, or unresolved required facts fail closed. The receipt is the startup/CI gate; the lock remains unchanged.

`inspect` verifies the lock digest and optional receipt, then renders target, resolver, role selections, immutable artifact identities, rejection counts, and receipt status. It is read-only. `--json` schemas are `fak.harness-model-set-resolve/1`, `fak.harness-model-set-inspect/1`, and `fak.harness-model-set-selfcheck/1`.

## `fak ultracode`

`fak ultracode` is the first-class front door for a bounded concurrent coding-agent fleet. It routes through the canonical orchestration runtime with the `ultracode` profile fixed: workers require lane leases, checkable effects require independent readback, and a lead reconciles the results. Planning does not launch a model or spend tokens.

```bash
fak ultracode --task-text "implement two disjoint checks and reconcile them"
fak ultracode --task task.json --launch --json
fak ultracode status --json
fak ultracode --selfcheck
```

The offline selfcheck proves plan shape and safety invariants, not a speedup or intelligence gain. A real value claim needs paired single-agent and fleet runs over the same accepted-outcome workload, reporting wall time, billed/input/output/cache tokens, spend, and witness acceptance. Use `fak orchestration plan --profile off|auto|ultracode` when comparing profiles explicitly.

### `fak ultracode bench`

`fak ultracode bench` folds an identical single-agent/fleet pair into one replayable `fak-ultracode-paired/1` report:

```bash
fak ultracode bench --selfcheck
fak ultracode bench --pair paired-run.json --json
```

The report keeps concurrency, caching/token, and quality evidence separate, then couples them as accepted effects per wall second and per billed token. It emits `GAIN` only when both witnessed runs pass the same acceptance workload without retries, the fleet preserves quality, and both coupled efficiency axes improve. Unequal identities, outcomes, missing witnesses, or retries return an error or `ABSTAIN`; a faster but lower-quality or token-worse fleet returns `NO_GAIN`. The selfcheck is an offline fixture and is explicitly not live model-performance evidence.

## `fak orchestration status`

`fak orchestration status` joins the newest local orchestration launch receipt, worker process liveness, and JSONL turn progress into one read-only fleet view. Select an older launch with `--session ID`; use `--home DIR` when runtime artifacts live outside the current directory.

```bash
fak orchestration status
fak orchestration status --session 01a015da-c527-7ed0-b8e8-3e0d9b7da5ed
fak orchestration status --json
```

Human output leads with the run verdict and running/completed/exited counts. `--json` emits `fak.codex_orchestration_status.v1` with the same per-worker PID, process, log freshness, last-event, and turn-count evidence. The command observes workers; it does not stop, replace, or mutate them.

## `fak coordinate`: governed agentic compute

`fak coordinate` turns one harness task into a content-free whole-path plan and receipt. It joins harness-neutral task intent with managed context/cache actions, **fak-native** compute placement, serve admission/backpressure, required effects, and accepted outcomes. This is governed agentic compute: unlike a raw model-serving receipt, it proves the task-level controls and outcome evidence needed for acceptance. Raw-model-only input is therefore reported as insufficient and cannot yield an accepted receipt.

```bash
fak coordinate --demo        # deterministic built-in two-worker receipt
fak coordinate --json < in.json
```

Equivalent Claude, Codex, and fak-native inputs normalize to the same plan identity. The JSON schema is `fak.coordinate/1`; input and output carry identifiers and control metadata, not prompts, responses, or other task content. Unknown or malformed fields fail closed. Setting `coordination` to `false` delegates explicitly to existing harness behavior instead of claiming a coordinated result.
## `fak agent` response profiles

`fak agent --output-style <selection>` opts the owned agent loop into a named response shape. The default is `full` (no shaping). Run `fak agent profiles` or `fak agent profiles --json` to list shipped, reserved, and not-yet selections. The recommended concise compatibility setting is `caveman:medium`; it canonicalizes to the fak-authored `caveman:native:medium`. See [Response profiles](response-profiles.md) for intensity guidance, native-versus-original provenance, preservation rules, and the current harness boundary.

```bash
fak agent profiles
fak agent --output-style caveman:medium --task "Explain this failure"
fak agent --output-style full
```

Unknown or not-yet selections fail before the run. Response profiles do not change work policy or tool authorization.

`fak agent --work-profile standard|ponytail:{low|medium|high}` independently selects implementation-policy pressure. `standard` is the off/default state; `ponytail:*` expands to the fak-native canonical form. Mix it with `--output-style` without either axis implying the other. See [Work profiles](work-profiles.md).

## `fak agent` subagents and effort slider

`fak agent` enables kernel-mediated child subagent tools (`task_spawn`, `task_wait`, `task_status`, `task_cancel`) **by default** (`--subagents=true`). Subagents take advantage of in-process Context MMU zero-copy session branching, RadixKV prefix sharing (97%+ reuse), and continuous batching with stationary KV memory during tool execution.

The unified `--effort` slider sets both model thinking tokens and child task capacity:
- `low` / `fast`: 1 worker, 256 thinking tokens, single-pass execution.
- `medium` / `standard` (default): 2 active workers, 4 backlog, 1024 thinking tokens (adaptive).
- `high` / `rigor`: 4 active workers, 8 backlog, 2048 thinking tokens, 3-tier pipeline with repro test first.
- `ultra` / `ultracode`: 16 active workers, 64 backlog, 4096 thinking tokens, UltraCode mode across tree-disjoint lanes under `dos arbitrate` leases and conserved token envelopes.

```bash
# Default run with subagents on and medium/standard effort:
fak agent --task "Fix flaky test in internal/agent"

# High-rigor run with 4 workers and failing reproduction test first:
fak agent --effort high --task "Investigate deadlock in session table"

# Full UltraCode fleet mode across tree-disjoint lanes:
fak agent --effort ultra --task "Refactor gateway protocol adapters"

# Disable subagents for a single-agent sandbox run:
fak agent --subagents=false --task "Lint markdown docs"
```

See [Native Harness Subagents & Effort Slider](architecture/native-harness-subagents-default-and-effort-slider.md) for full architectural specifications, memory models, and empirical benchmarks.

## Verbs

The command surface has two executable boundaries. The shipped **`fak` runtime** is
the product — what an adopter or operator touches (`guard`, `manage`, `serve`, `agent`,
`run`, `preflight`, `policy`, `attest`, `audit`, `egress`, `info`, `session`,
`ps`/`top`, `signal`, `resume`, `doctor`, `recover`, `model`, `codex`, `ablate`,
`vcache`, `answer-shape`, `codelint`, `issues-solved`, `self-update`, `version`, `help`). `fak help` and `fak help --all` describe that
runtime. Repository workflows, scorecards, benches, and issue/docs tooling live
in the separate **`fak-dev`** executable; `fak-dev help` lists them. The legacy
`fak dev <verb>` spelling is a compatibility handoff to a sibling or
`PATH`-installed `fak-dev`, not a dev namespace linked into the runtime.

The deep verb documentation and the kernel map moved to linked sub-pages so
this reference stays the front door; every section is preserved verbatim:

- the per-verb deep catalog (idempotency, architecture, and the rest of the shipped runtime): [verbs.md](cli/verbs.md)
- the appended verb contracts (launch, workpattern, stale-work, skill compile, the study-* verbs, server, new-model): [verbs-extended.md](cli/verbs-extended.md)
- the out-of-band operator control plane (session, signal, ps, top): [operator-control-plane.md](operator-control-plane.md)
- the kernel map: file table, one-breath contract, witness-closed shipped table, honest limits, and wave-0 build history: [kernel-map.md](cli/kernel-map.md)

## `fak wip`: working-tree checkpoint/restore

`fak wip` gives a session a durable, gc-safe snapshot of its uncommitted tracked
changes under `refs/fak/wip/<session>` without touching the index, the working
tree, or any branch. The capture is deliberately tree-wide (peer edits included);
`--path` records what the session claims so a later `land` commits only those
paths. Full reference: `fak wip help`. Human sharing/hand-off guide:
[operator/wip-sharing.md](operator/wip-sharing.md).

| Subcommand | Purpose |
|---|---|
| `checkpoint` | Snapshot the tracked delta to `refs/fak/wip/<session>`; `--path` records claimed scope. |
| `status` | List live checkpoints graded REPLICATED / STALE_REMOTE / LOCAL_ONLY; `--fleet` enumerates peer hosts. |
| `sync` | Opt-in replication to a remote (push then fetch into `refs/fak/remotewip/<remote>/*`; `--push-only` / `--fetch-only`). |
| `restore` | Print the checkpointed delta as an apply-able diff, or `--apply` it onto the tree. |
| `land` | Turn a checkpoint into a real commit of the declared file set; refuses undeclared tree-wide snapshots. |
| `park` | Suspend owner-authorized dirty paths across in-place integration (dry-run by default). |
| `reconcile` / `adopt` | Decide DISCARD / RECLAIM / QUARANTINE for crashed sessions; `adopt` claims and materializes one. |
| `reap` | Delete checkpoints whose delta has landed in HEAD (`--census` reports only). |
| `queue` | Deterministic action queue with the exact next command for every checkpoint/worktree. |
| `inventory` | Read-only census of main WIP, ignored files, worktrees, residue, checkpoints. |
| `attribute` | Attribute every dirty hunk to the session that checkpointed it (OWNED / SHARED / ORPHAN). |

## `fak guard`

```text
fak guard [flags] [--] <agent command...>
```

Fronts an interactive or autonomous agent with the in-process capability floor, audit journal, and result quarantine. Proposed tool calls are checked before execution.

### Adjudication posture and policy configuration

`fak guard` defaults to `default_open` posture, allowing benign everyday development tools to run unhindered while blocking dangerous commands and frozen safety invariants. Strict default-deny is available for enterprise and compliance environments:

- `--posture default_open|fail_closed|admit_and_log`: adjudication posture (default `default_open`; overrides policy manifest posture; env: `FAK_GUARD_POSTURE`).
  - `default_open`: admits unlisted benign tools without requiring explicit allowlisting in manifests, while blocking dangerous gotchas, explicit deny rules, arg predicates, and frozen invariants.
  - `fail_closed`: strict default-deny floor; unlisted tools are refused with `DEFAULT_DENY`.
  - `admit_and_log`: telemetry/audit mode; admits read-shaped default-denied calls while logging `would_deny=DEFAULT_DENY`.
- `FAK_GUARD_POSTURE`: environment variable fallback for `--posture` (`default_open`, `fail_closed`, `admit_and_log`).
- `--policy <path>`: capability-floor manifest to enforce (default: built-in guard floor).
- `--dump-policy`: print the built-in guard capability floor (an editable manifest) to stdout and exit.
- `--dump-strict-policy`: print the strict fail-closed capability floor manifest (`posture: fail_closed`) to stdout and exit.

### Gateway lease admission

The kernel's capability floor decides whether a call may run in principle; the gateway's own lease-admission floor then decides whether this guarded session may write the named workspace tree *now* (unknown write footprint, unavailable authority, targets outside the workspace, or a peer lease holding the trees). Its posture is set by:

- `--workspace-admission open|permissive|strict`: gateway lease-admission posture (default `open`; env: `FAK_WORKSPACE_ADMISSION`).
  - `open` (going-forward default): admit-and-log — DEFAULT_DENY-class refusals **and** peer `LEASE_HELD` conflicts are admitted with `would_deny` forensic records after a kernel allow.
  - `permissive`: the legacy lever — DEFAULT_DENY-class refusals admitted; peer `LEASE_HELD` conflicts remain enforced.
  - `strict`: the legacy shipped default — every lease-admission refusal stands.
- `--workspace-admission-permissive`: legacy compat lever superseded by `--workspace-admission`; true resolves the mode to `permissive` when no explicit mode is set (env: `FAK_WORKSPACE_ADMISSION_PERMISSIVE`).

Kernel policy denials are never affected: lease admission only runs after a kernel ALLOW/TRANSFORM. An unknown `--workspace-admission` token fails loud at flag-parse time with the valid set.

### Dangerous Gotchas catalog and carveouts

Under `default_open`, `fak guard` evaluates command arguments against the fail-closed Dangerous Gotchas catalog (`internal/adjudicator/gotchas.go`), denying matching calls with `POLICY_BLOCK` (`by: monitor/gotchas`):

- **Destructive file deletions** (`destructive_deletion`): blocks recursive/forced deletions (`rm -rf`, `Remove-Item -Recurse -Force`, `shred`, `truncate`, `srm`) targeting workspace roots or project directories.
- **Raw disk/volume destruction** (`raw_disk`): blocks block device formatting or partition table manipulation (`mkfs.*`, `fdisk`, `dd` writing directly to `/dev/sd*` or raw storage).
- **Host/shell evasion** (`host_shell_evasion`): blocks pipe-to-shell remote code execution (`curl ... | sh`, `wget ... | bash`), fork bombs (`:(){ :|:& };:`), and subshell evasions.
- **Privilege escalation** (`privilege_escalation`): blocks local privilege escalation (`sudo`, `doas`, `su`, `Start-Process -Verb RunAs`).
- **Cloud/infra teardown** (`infra_teardown`): blocks destructive cloud/cluster operations (`terraform destroy`, `kubectl delete all`, `aws s3 rb --force`).
- **Critical system disruption** (`system_disruption`): blocks terminating system init (`kill -9 1`) or supervisor services (`pkill/killall systemd`).

#### Battle-tested carveouts

Legitimate developer workflows are preserved through precise carveouts:
- **Scratchpad roots (`FAK_GUARD_SCRATCHPAD_ROOTS`)**: recursive deletions strictly below declared scratchpad roots are permitted without prompting the operator.
- **Remote SSH sudo (`ssh host 'sudo ...'`)**: running sudo over remote SSH is permitted as it targets an explicitly designated remote system rather than escalating local workstation privileges.
- **Read-only terraform plan (`terraform plan -destroy`)**: permitted as a speculative read-only dry run.
- **Single literal file degradation**: force-only delete (no `-r`) of an explicit literal file falls through to the reversibility preview gate (`REQUIRE_WITNESS`) rather than hitting a blanket gotcha denial.

#### DOS verification & bytes-not-authored protection

- **Self-authored untracked files (`trace-authored-git-untracked`)**: files authored during the session carry write receipts and can be deleted without hold (`by: monitor/reversibility`).
- **Tracked / external files**: deletions of files not authored by the agent in this session require operator confirmation via the reversibility preview token (`REQUIRE_WITNESS`). See [`POLICY.md`](../POLICY.md) and [`docs/positive-workspace-management.md`](positive-workspace-management.md) for full architectural specifications.

### Child process-tree memory containment

On macOS (resident RSS) and Windows (commit charge), `fak guard` monitors and bounds wrapped agent child process trees to prevent runaway memory usage from impacting host stability. Default memory thresholds are host-sized: on macOS, derived from physical memory as `clamp(physical/4, 1GiB, 64GiB)` resident RSS; on Windows, a 64 GiB commit charge limit.

- `--child-max-memory-mb`: maximum wrapped-child process-tree memory in MiB (0 uses the host-sized default, which on macOS is derived from physical memory: clamp(physical/4, 1GiB, 64GiB))
- `--child-resource-poll`: poll interval for child process-tree resource accounting (default 1s)
- `--child-resource-journal`: optional JSONL path for child process-tree resource-containment receipts

## `fak ablate`

```text
fak ablate [--sweep vdso|all] [--trace TRACE.json] [--rungs] [--json]
```

Runs deterministic N-arm self-ablation sweeps over frozen tool-call traces to isolate token and latency deltas across runtime and policy levers.

## `fak vcache`

```text
fak vcache <status|prove|prove-telemetry|actions|apply-actions|score> [--json]
```

Virtual provider-cache governor and status interface: inspects warm prefix state, tracks planned and applied cache actions, and emits token-savings proof and refutation scorecards.

## `fak answer-shape`

```text
fak answer-shape --text <file|-> [--max-repeat FRACTION] [--max-chars N] [--json]
```

Evaluates consumer-facing output shape, verbosity, and repetition: witnesses whether a candidate answer loops or runs away, exiting non-zero on degeneration.

## `fak codelint`

```text
fak codelint PATH...
```

Write-time code linting over agent-written code (Go and JSON parsed in-process, Python/CUDA checked via toolchain), catching structural syntax and type errors.

## `fak study-inventory`

The `fak study-inventory` contract moved to
[docs/cli/verbs-extended.md](cli/verbs-extended.md#fak-study-inventory); its
report does not pretend to contain symbols or forge history.

## `fak session-audit posttool`

```text
fak session-audit posttool [--json] [--root DIR] [--cwd DIR|--here] [--max N]
```

Attributes the interval AFTER each tool result is recorded and BEFORE the next
model-emitted record in the native Codex rollout store (#10662): one span per
`tool_result_recorded → next_model_item`, with tool-execution time kept disjoint
from the post-tool gap, a per-span context band (`unobserved`, `lt10k`,
`10k_25k`, `25k_50k`, `50k_100k`, `gte100k`), a per-session call-ordinal bucket
(`1_20` through `gte201`), and a closed correlation vocabulary (`tool_slow`,
`stall_capped`, `compaction_in_gap`, `model_reasoning`). Gaps over the 300s
stall threshold are stall-capped exactly like the critical-path decomposition.
The default root is `~/.codex/sessions` (honoring `CODEX_HOME`), the flags
mirror `fak session-audit codex`, and reports export ids, tool names, closed
tokens, and numbers only. Attribution tokens are correlation aids over journal
timestamps, not causal latency measurements; see
[docs/notes/POSTTOOL-LATENCY-SPAN-2026-09-02.md](notes/POSTTOOL-LATENCY-SPAN-2026-09-02.md).

## `fak webbench serving`

```bash
fak webbench serving \
  --dataset testdata/webbench/sample-tasks.jsonl \
  --endpoints ours=http://127.0.0.1:8000/v1 \
  --concurrencies 1,2,4,8,16 \
  --batch-capacities ours=32 \
  --capacity-sources ours=declared-manifest \
  --engines ours=fak-native \
  --engine-receipts ours=rcpt_c3b5dc1b4e0f \
  --ttft-p99-budget-ms 2000 \
  --out _scratch/webbench-sweep.json
```

Evaluates endpoint serving capacity and latency curves across multiple concurrency points.
When `--concurrencies` is provided, it outputs an opt-in multi-concurrency serving sweep
(`fak.serving-sweep.v1`) binding each point to one workload digest, model, engine receipt,
and declared batch-capacity source. Single-point evaluation continues to emit `fak.serving-parity.v1`.
Flags include `--concurrencies`, `--batch-capacities`, `--capacity-sources`, `--engines`,
`--engine-receipts`, `--ttft-p99-budget-ms`, and `--itl-p99-budget-ms`. See [Model observability](benchmarks/model-observability.md).

## `fak worktree worker`

```bash
fak worktree worker <defaults|prepare|land|reap|gc|list|publish|recover> [flags]
```

Manages detached git worktrees for isolated worker execution under the repository's single-trunk discipline (#1334 / #3165). Workers edit and build inside private detached worktrees pinned at trunk HEAD, isolating `GOCACHE`, `GOTMPDIR`, and workspace files. Completed diffs are serialized and landed back to `main` as stamped, signed commits via an isolated index and compare-and-swap (CAS) update. See the complete operator guide and runbook in [Managed worker worktrees](managed-worker-worktrees.md).

### Safety defaults

All destructive or administrative operations fail open and default to dry-run or read-only modes:
- `reap --all-cold` defaults to a dry-run reporting would-reap worktrees; requires `--apply` or `FAK_WORKTREE_COLD_COLLECT=apply` to delete.
- `gc` defaults to `--dry-run`; requires `--apply` to force-remove dead-owner worktrees.
- `publish` requires explicit `--dry-run` or `--apply`.
- `recover` defaults to read-only candidate inspection; cleanup requires `--cleanup` and refuses unlanded refs unless `--force` is supplied. Remote cleanup requires default-branch ancestry proof and `--apply`.

### Sub-commands

- `defaults`: Inspect resolved defaults and active environment overrides without modifying repository or filesystem state (`fak.worktree.defaults.v1`).
  - `--json`: Emit machine-readable defaults report.
  - `--root <dir>`: Repository root (default: discovered from working directory).
- `prepare`: Create or reuse a detached worktree pinned at trunk HEAD (or `--base-sha`), stamped with owner PID and lane lease.
  - `--lane <name>`: Worker lane (required).
  - `--key <id>`: Worker unique key (required; issue number, session ID, or wave ID).
  - `--base-sha <sha>`: Commit SHA to pin the worktree at (default: trunk `HEAD`).
  - `--wt-root <dir>`: Worktree parent directory override (default: `FLEET_WORKER_WORKTREE_ROOT` or OS fallback).
  - `--lease-id <id>`: Lease identity for the owner stamp (default: `FAK_LEASE_ID` or `resolve-<lane>`).
  - `--owner-pid <pid>`: Owner PID to record in stamp (default: current PID).
  - `--capacity-reason <why>`: Advisory explanation when active worktrees exceed setpoint (50).
  - `--message <msg>`: Intended signed commit message for lifecycle tracking.
  - `--path <path>`: Explicit intended touch path (repeatable; required with `--message` for `LAND_READY`).
  - `--root <dir>`: Repository root.
- `land`: Apply the worktree diff-since-base onto trunk as a single verified commit using an isolated index and CAS update.
  - `--worktree <dir>`: Path to worker worktree (required).
  - `--base-sha <sha>`: Commit SHA the worktree was pinned at (diff base; default: `HEAD`).
  - `--msg-file <file>`: Commit message file for `git commit -s -F` (default: derived from worktree tip).
  - `--paths <path>`: Scope commit to specific paths (repeatable; default: entire diff).
  - `--verify <hook>`: Pre-land verification inside worktree (`off` or `go-build`).
  - `--core-lock-maintenance-witness <claim>`: Witness claim required when modifying core-locked paths.
  - `--recovery-remote <remote>`: Remote receiving candidate recovery ref before trunk CAS.
  - `--require-remote-recovery`: Refuse trunk CAS if remote read-back fails.
  - `--disambiguation-timeout-ms <ms>`: Disambiguation deadline (1..900000 ms; default 120000 ms).
  - `--unsafe-skip-symptom-witness`: Bypass mandatory fail-to-pass symptom witness for `fix(*)` commits.
  - `--symptom-timeout <duration>`: Budget for the `fix(*)` symptom witness (default: `10m`); a run the budget kills abstains as `SYMPTOM_TIMEOUT`. Only a refutation (e.g. `SYMPTOM_CANDIDATE_FAILED`, `SYMPTOM_PARENT_PASSED`) refuses with `SYMPTOM_UNWITNESSED`; an abstention lands with an `advisory: SYMPTOM_ABSTAIN_*` stderr line, and every witnessed land's JSON carries the closed token in `symptom_verdict`.
  - `--root <dir>`: Repository root.
- `reap`: Release clean worktrees within a deadline or perform bulk cold sweeps.
  - `--worktree <dir>`: Single worktree directory to remove (refuses dirty trees).
  - `--superseded-by <sha>`: Authorize removal of a dirty worktree if `<sha>` is on trunk and matches bytes.
  - `--max-wait <duration>`: Removal deadline (default: `10s`).
  - `--all-cold`: Bulk mode: enumerate all worktrees and reap cold ones (dead lease + past age floor + clean).
  - `--apply`: Mutate disk in bulk mode (dry-run by default).
  - `--age-floor-min <min>`: Grace floor in minutes for dead-lease worktrees (default: `30`).
  - `--even-if-unlanded`: In bulk mode, also delete worktrees held only by uncommitted work.
  - `--root <dir>`: Repository root.
- `gc`: Owner-stamped leak garbage collection for abandoned worktrees (dead owner PID + released lease).
  - `--max-age <duration>`: Minimum owner-stamp age (default: `30m`).
  - `--dry-run`: Report candidates without deleting (default).
  - `--apply`: Remove eligible worktrees and prune git admin entries.
  - `--root <dir>`: Repository root.
- `list`: Enumerate active worker worktrees and their lifecycle states.
  - `--json`: Emit structured lifecycle inventory (`fak-worker-worktree-lifecycle/1`).
  - `--capacity-reason <why>`: Record reason for retained capacity above setpoint.
  - `--remote <remote>`: Include scrubbed host snapshots from remote mirror.
  - `--fetch`: Refresh remote mirror before listing.
  - `--root <dir>`: Repository root.
- `publish`: Publish a scrubbed host lifecycle snapshot to a remote Git ref for cross-host observability.
  - `--remote <remote>`: Remote repository receiving the snapshot (required).
  - `--dry-run`: Validate publication without pushing (default).
  - `--apply`: Push snapshot to remote ref.
  - `--root <dir>`: Repository root.
- `recover`: Inspect crash-resume candidates under `refs/fak/worker-land/*` and clean up landed refs.
  - `--remote <remote>`: Remote to inspect (default: `origin`).
  - `--fetch`: Refresh remote recovery mirror before listing.
  - `--cleanup <ref>`: Delete one landed recovery ref (refuses unlanded refs).
  - `--force`: Permit deleting an unlanded recovery ref.
  - `--cleanup-remote <ref>`: Report or delete one remote recovery ref after default-branch ancestry proof.
  - `--apply`: Apply remote cleanup (report-only by default).
  - `--allow-peer`: Permit cleaning a peer's remote recovery ref.
  - `--worktree-name <name>`: Local worktree name for ownership verification.
  - `--root <dir>`: Repository root.

## `fak experiments`

Researcher experiment registry and scoped screening outcome ledger (`cmd/fak/experiments.go`).

```text
fak experiments list [--host <host>] [--registry <path>] [--json]
fak experiments query --model <m> --backend <b> [--registry <path>] [--json]
fak experiments register --id <id> --owner <o> --host <h> --models <m1,m2> --backends <b1,b2> [--artifact <path>] [--registry <path>] [--json]
fak experiments record --file <receipt.json> [--ledger <path>] [--json]
fak experiments lookup --file <identity.json> [--ledger <path>] [--json]
fak experiments native-performance evaluate|replay|decisions [flags]
```

`record` appends a scoped screening receipt (`fak-experiments-receipt/1`) to the ledger (default `experiments/receipts.jsonl`), and `lookup` resolves exact `(hypothesis, identity)` matches without generalizing across mismatched identities.

## `fak perf`

Read the latest serving performance records from the local ledger or a live server:

```text
fak perf [--ledger PATH | --url URL] [--n 50] [--json]
fak perf --compare-left REQUEST_ID --compare-right REQUEST_ID [--ledger PATH | --url URL] [--n 50] [--json]
```

The ordinary report remains unchanged. Explicit comparison selects two distinct,
unique request IDs within the selected recent window (at most 1024 records).
Both records must report successful HTTP status, no error, complete evidence, and
valid full token SHA-256 digests. Any supplied legacy digest must agree with the
full digest. Missing or duplicate IDs, failed or incomplete requests, missing or
invalid hashes, and conflicting evidence produce `unverified`; valid unequal
full hashes produce `different`. Short diagnostic prefixes and output text
fingerprints never establish token identity.

Comparison exits 0 only for `equal`, 1 for `different` or `unverified`, and 2 for
invalid selection flags. JSON uses `fak.bench-token-comparison.v1` and retains
the source, selected window, request IDs, outcome, and reason. Uniqueness applies
only inside that window. Equality describes recorded token digests; it does not
establish matching tokenizers, models, workloads, output quality, or performance.

## `fak performance-rsi-scorecard`

Scores and composes versioned empirical evidence for the Performance Recursive Self-Improvement (RSI) loop toward the unsaturated 100x target multiplier.

### Usage

```text
fak performance-rsi-scorecard -input <file.json> [-json] [-markdown] [-prior <prior.json>]
fak performance-rsi-scorecard compose -snapshot <name> [receipts...]
```

### Flags

Matching the live CLI output:

- `-input string`: versioned performance RSI evidence JSON (schema `fak-performance-rsi-evidence/1`).
- `-json`: render JSON report (schema `fak-performance-rsi-scorecard/1`).
- `-markdown`: render Markdown report table.
- `-prior string`: prior scorecard JSON to compare and emit delta trends.

Subcommand `compose`:

```text
fak performance-rsi-scorecard compose -snapshot <name> [receipts...]
```

- `compose -snapshot string`: snapshot name for the composed evidence. Assembles multiple independent, single-owner section receipts (`cycle`, `improvement`, `provenance`, `learning`, `hardware`) into a consolidated `fak-performance-rsi-evidence/1` payload.

Evaluates evidence across the 16 canonical performance-RSI dimensions, derives the dominant bottleneck via normalized ratio minimization, and reports loop-health grade and performance-RSI debt. For complete architectural specifications and evidence rules, see [Performance-RSI loop doctrine](notes/PERFORMANCE-RSI-LOOP-DOCTRINE.md) and [internal/perfrsiscore](../internal/perfrsiscore/README.md).

## `fak superloop trigger`

Evaluates pure, deterministic, fail-closed loop trigger readiness and emits a `fak-loop-trigger/1` decision receipt without mutating state.

### Usage

```text
Usage: fak superloop trigger [flags]
```

### Flags

Matching `fak superloop trigger --help`:

- `-capacity int`: available capacity (default `0`)
- `-cooldown duration`: minimum interval between runs (default `0s`)
- `-eligible int`: eligible demand units (default `0`)
- `-estimated-attention duration`: estimated operator attention cost (default `0s`)
- `-estimated-wall duration`: estimated wall-clock cost (default `0s`)
- `-evidence string`: comma-separated stable evidence references
- `-expected-value float`: expected useful movement (default `0`)
- `-json`: emit the trigger receipt as JSON
- `-loop string`: loop identifier (default `"super-loop"`)
- `-max-source-age duration`: maximum useful evidence age (default `5m0s`)
- `-observed-at string`: RFC3339 observation time (default now)
- `-oldest-age duration`: age of oldest eligible demand (default `0s`)
- `-overlap int`: other owners of the same effect (default `0`)
- `-required-capacity int`: capacity required (default `1`)
- `-service-window duration`: maximum useful demand age (default `0s`)
- `-since-last-run duration`: elapsed time since last completed run (default `0s`)
- `-source-age duration`: age of trigger evidence (default `0s`)
- `-value-floor float`: minimum useful movement (default `0`)

Precedence is evaluated fail-closed in order: demand (`NO_DEMAND`), freshness (`INPUT_STALE`), ownership (`ALREADY_OWNED`), capacity (`NO_CAPACITY`), cooldown (`COOLDOWN`), value floor (`BELOW_VALUE_FLOOR`), then deadline/readiness (`DEADLINE` / `DEMAND_READY`). Invalid or negative counts/durations, non-positive `--required-capacity`, blank `--loop` or `--evidence` items, non-RFC3339 `--observed-at`, and unexpected positional arguments exit `2`.
## `fak release`

Front door for release status, promotion planning, and release cutting (`cmd/fak/release.go`, `cmd/fak/release_status.go`).

```text
fak release [status flags...]
fak release status [--json] [--limit-commits 50] [--require-ci-green] [--force] [--skip-cut-plan] [--skip-gh] [--stable-window-days 3] [--check-ready]
fak release next [--sync] [--check] [--json]
fak release ship [--execute] [--json] [ship flags...]
fak release dispatch [--execute] [--wait] [--timeout 30m] [--json] [--ref main] [--plan-only]
fak release prplan [--json] [--base <ref>] [--head <ref>] [--check]
```

`fak release status` (also the default `fak release` verb) folds rolling release readiness, actionable CI base-red diagnosis, and stable-candidate soak state. Pass `--check-ready` to exit `1` unless the rolling release decision is `release`.
