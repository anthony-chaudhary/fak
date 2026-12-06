---
title: "fak engine init & fak engine dev: Live-Dev Inference Engine Kit"
description: "Generate a standalone 8-plane Go inference engine on pkg/enginekit (v1alpha1), run deterministic offline selfchecks, and hot-reload with parity and rollback gates via fak engine dev."
---

# fak engine init & fak engine dev

`fak engine init` generates a standalone Go inference engine project outside the `fak` checkout. The generated project imports only the public `pkg/enginekit` (`v1alpha1`) contract with zero `fak/internal/*` imports, pins its `fak` module version in `engine.lock.json`, runs deterministic offline selfchecks, and serves an agent-operable live-dev control plane (`fak engine dev`) with fail-closed human policy floors.

```text
fak engine init --dir ./my-engine --module example.com/my-engine --preset airgapped-cyber-enclave
cd ./my-engine
go run ./cmd/engine --selfcheck --json
go run ./cmd/engine --serve --addr 127.0.0.1:8080
```

## Core thesis: Live-Dev Inference Engine Framework

Most local and production inference workflows get stuck at one of two extremes:

1. **Fragile one-shot hero prompts:** ad-hoc scripts or generated one-off files that cannot be version-pinned, diffed, upgraded, or verified against policy floors.
2. **Rigid config-only classic inference servers:** static YAML/JSON flags that drop warm state on cold restarts and force you to fork the server whenever you need custom scheduling, KV-cache tiering, cybernetic control loops, or admission hooks.

`pkg/enginekit` (`v1alpha1`) provides a **Live-Dev Inference Engine Framework** where AI agents are the primary developer and operator across eight explicit planes, while human engineers lock fail-closed policy floors (`LockedFloors`, `ControlGuardrails`, `engine.lock.json`) and consume verified receipts.

## The eight root component planes

Every engine spec is built from typed targets and components across eight planes:

| Plane | Constant | Role |
|---|---|---|
| `hardware` | `PlaneHardware` | Target silicon, memory envelope, and execution backend |
| `model` | `PlaneModel` | Model family, quantization, context window, and weights profile |
| `kvmmu` | `PlaneKVMMU` | KV-cache paging, tiering, eviction, and prefix reuse |
| `scheduler` | `PlaneScheduler` | Admission control, batching, concurrency, and queue policy |
| `decoding` | `PlaneDecoding` | Token sampling, speculative/draft depth, and structured output |
| `cybernetics` | `PlaneCybernetics` | Closed-loop sensors (`TauMsPerTok`, `TTFTMs`, `KVPressure`), guardrails, and clamped control actions |
| `cyber` | `PlaneCyber` | Posture (`default_open` or `fail_closed`), locked safety floors, quarantine, egress, and tenant isolation |
| `surface` | `PlaneSurface` | External serving surface, CLI/HTTP/MCP projection, and telemetry |

## CLI surface

### Initialize an external engine

```text
fak engine init --dir <target> --module <module> [--preset <id>] [--fak-version <v>] [--json]
```

- `--dir <target>`: target directory outside the `fak` repo (created if missing).
- `--module <module>`: Go module path for the generated `go.mod`.
- `--preset <id>`: optional built-in gallery preset ID to seed `engine/spec.go` and `engine/hooks.go`.
- `--fak-version <v>`: explicit `github.com/anthony-chaudhary/fak` module version pin.
- `--json`: emit machine-readable JSON output for automation and CI.

### Browse, inspect, and selfcheck gallery presets

```text
fak engine gallery <list|show|init|selfcheck> [--id <preset>] [--dir <dir>] [--json]
```

- `fak engine gallery list [--json]`: list all built-in presets with audience and plane summaries.
- `fak engine gallery show --id <preset> [--json]`: inspect a preset's full target profile, capabilities, cyber floors, and cybernetics guardrails.
- `fak engine gallery init --id <preset> --dir <dir> [--json]`: initialize a new external engine pre-seeded with `<preset>`.
- `fak engine gallery selfcheck [--id <preset>] [--json]`: generate, build, and run offline selfchecks across the gallery presets (or one named preset) `[SW-VERIFIED]`.

### Run the offline engine matrix selfcheck

```text
fak engine selfcheck [--json]
```

Runs the offline conformance check from the `fak` checkout: generates an external engine, builds it, verifies `engine.lock.json` ownership and `SpecDigest` determinism, exercises fail-closed cyber floors and cybernetic guardrail clamping, and reports `[SW-VERIFIED]` results without requiring API keys, model weights, network access, or GPUs.

## Built-in gallery presets

Six presets ship out of the box as starting blueprints:

| Preset ID | Focus | Key characteristics |
|---|---|---|
| `consumer-16gb-128k` | Single-user local workstation | Fits a 16 GB memory envelope with 128k context tiering in `kvmmu` and conservative concurrency |
| `airgapped-cyber-enclave` | Zero-egress secure environment | `fail_closed` cyber posture with locked `zero_egress`, `quarantine`, `tenant_isolation`, and `signed_receipts` floors |
| `cybernetic-autotune-lab` | Closed-loop control experimentation | Active `cybernetics` policy with bounded `ControlGuardrails`, hysteresis, cooldown, and regression rollback |
| `edge-embedded-robotics` | Tight-latency embedded target | Small memory footprint, strict TTFT/step latency SLO, bounded batch and draft depth |
| `agentic-tool-native` | Multi-step coding and tool agents | Prefix-preserving `kvmmu`, structured `decoding`, and `surface` hooks for tool-call workloads |
| `multi-tenant-serving-fleet` | Shared multi-tenant serving | `tenant_isolation` locked floor, fair `scheduler` admission, and per-tenant turn receipts |

## Ownership and upgrade contract (`engine.lock.json`)

The generated project uses schema `fak.engine.lock/v1` in `engine.lock.json` to separate user-owned code from generator-managed scaffolding:

| Path | Owner | Behavior on re-init |
|---|---|---|
| `engine/spec.go` | `user` | Preserved byte-for-byte |
| `engine/hooks.go` | `user` | Preserved byte-for-byte |
| `engine/kernel.go` | `user` | Preserved byte-for-byte |
| `README.md` | `user` | Preserved byte-for-byte |
| `go.mod` | `generated` | Regenerated and pinned to `--fak-version` |
| `engine.lock.json` | `generated` | Regenerated with updated `SpecDigest` and provenance |
| `cmd/engine/main.go` | `generated` | Regenerated entrypoint |
| `generated/runtime.go` | `generated` | Regenerated `pkg/enginekit` wiring |

Re-running `fak engine init` on an existing directory refreshes only `generated` files and leaves every `user`-owned file untouched.

## `pkg/enginekit` (`v1alpha1`) programming model

### 1. Compose the spec in `engine/spec.go`

Use `enginekit.New(id, version)` and chain `WithHardware`, `WithModel`, `WithUseCase`, `WithComponent`, `WithCybernetics`, and `WithCyber`, then call `Build() (Engine, error)`:

- Components declare `ID`, `Plane`, `Requires []Capability`, `Provides []Capability`, and `Config`.
- `Build()` validates required fields, valid planes, unique `(plane, id)` pairs, and satisfied capability dependencies.
- `Build()` validates cybernetics guardrails (`min <= max`, positive cooldown and hysteresis when enabled).
- `Build()` enforces locked cyber floors fail-closed: if `Cyber.LockedFloors` includes `quarantine`, `zero_egress`, `tenant_isolation`, or `signed_receipts` while the corresponding boolean is false, `Build()` returns `&Error{Code: CodePolicyViolation}`.
- A built `Engine` is immutable and exposes `Spec() EngineSpec` and a deterministic SHA-256 `SpecDigest() string`.

### 2. Customize runtime hooks in `engine/hooks.go`

`enginekit.NewRunner(engine, hooks)` accepts optional `Hooks` (`AdmitCyber`, `Schedule`, `DecodeStep`, `ControlTick`). Any nil hook uses a deterministic offline default:

- `ExecuteTurn(ctx, TurnRequest)` runs admission, scheduling, decoding, and cybernetics control, returning a `TurnReceipt`. If `AdmitCyber` denies the request, execution fails closed.
- `ControlTick` outputs are always clamped through `ClampAction(action, guardrails)` so a hook cannot exceed `ControlGuardrails`.
- `Selfcheck(ctx, io.Writer)` runs an offline verification turn and emits NDJSON semantic events: `engine.locked`, `cyber.admitted`, `scheduler.admitted`, `decode.step`, `cybernetics.tick`, and `engine.receipt`.
- `NewHTTPHandler(r)` exposes an OpenAI-compatible serving surface (`GET /healthz`, `GET /v1/models`, `GET /v1/engine/schema`, `GET /v1/engine/spec`, `GET /v1/engine/events?stream=1`, `POST /v1/engine/mcp`, `POST /v1/chat/completions`) that enforces `AdmitCyber` fail-closed (`403 Forbidden`), maps scheduler rejections to `429 Too Many Requests`, and attaches `X-Fak-Engine-ID`, `X-Fak-Spec-Digest`, `X-Fak-Cyber-Decision`, and `X-Fak-Receipt-Digest` headers.

## Self-describing schema, 9-tool MCP control plane & RSI loop

`NewHTTPHandler(r)` exposes the agent-operable live-dev control plane:

- `GET /v1/engine/schema`: returns `EngineSchema` listing all 15 HTTP endpoints, 8 engine planes, live component states, and all 9 MCP tool definitions.
- `POST /v1/engine/mcp`: JSON-RPC 2.0 MCP endpoint exposing `engine_components`, `engine_reload`, `engine_reload_batch`, `engine_rollback`, `engine_spec`, `engine_telemetry`, `engine_metrics`, `engine_policy_apply`, and `engine_policy_revert`.
- `GET /v1/engine/events` (and `?stream=1` for SSE): streams structured `reload`, `rollback`, and `policy_transition` events in real time.
- `GET /v1/engine/telemetry`: live ring-buffered `TrafficObservation` (`avg`/`p95` TTFT and tau, KV pressure, workload/tenant counts, active `ExternalPolicy`).
- `GET` / `POST /v1/engine/rsi/policy` and `POST /v1/engine/rsi/revert`: inspect, apply, or revert an `ExternalPolicy`. Attempts to weaken `Cyber.LockedFloors` fail closed with HTTP `403` (`policy_violation`), while MCP `engine_policy_apply` returns HTTP `200` with JSON-RPC `isError: true`.

`pkg/enginekit/rsi` drives the closed observe → propose → apply → evaluate → keep/revert loop from outside the engine (`fak engine rsi --demo --json` `[SW-VERIFIED]`).

## Live-dev cold-start loop (`fak engine dev`) & CUDA PTX hot-swap

`fak engine dev` (`4933f17edf`) pairs content-hashed watching (`engine/kernel.go`), SSE event streaming (`/v1/engine/events?stream=1`), parity/regression gates, and telemetry polling into one zero-restart loop:

```text
fak engine init --dir ./my-engine --module example.com/my-engine --preset airgapped-cyber-enclave
cd ./my-engine
go run ./cmd/engine --serve --addr 127.0.0.1:8080
```

In a second terminal, launch `fak engine dev` against the running server:

```text
fak engine dev --url http://127.0.0.1:8080 --component decode-kernel --plane hardware \
  --source ./my-engine/engine/kernel.go --interval 250ms --parity --rollback-on-regression --json
```

The cold-start live-dev cycle (`[SW-VERIFIED]`) exercises four guarantees without restarting the server process:

1. **Discover:** `GET /v1/engine/schema` and `POST /v1/engine/mcp` (`tools/list`) return 8 planes, 15 endpoints, and 9 MCP tools.
2. **Human floor holds:** Weakening locked floors (`zero_egress`, `quarantine`) is rejected fail-closed with HTTP `403` (`policy_violation`) on `POST /v1/engine/rsi/policy` and JSON-RPC `isError: true` on MCP `engine_policy_apply`.
3. **Bad edits caught:** Parity-breaking edits emit a `reload` event with `status: "rejected"` (`candidate output digest mismatch`); latency-regressing edits emit `status: "rolled_back"` (`auto_rolled_back: true`) and keep the incumbent generation active.
4. **Clean reload applied:** Valid improvements pass parity, increment generation, and emit `status: "applied"` with a `HotReloadReceipt` — zero server restarts.

Explicit CLI verbs also drive one-shot reloads and rollbacks:

```text
fak engine reload --url http://127.0.0.1:8080 --component decode-kernel --source ./my-engine/engine/kernel.go --parity --rollback-on-regression --json
fak engine rollback --url http://127.0.0.1:8080 --json
```

- `--toolchain go|c-cc|nvcc-ptx`: selects the kernel build toolchain (`go` for Go worker binaries, `c-cc` for host C/C++, `nvcc-ptx` for CUDA PTX kernels).
- `--parity` and `--rollback-on-regression`: enforce output digest parity and latency non-regression before swapping generations.

### Committed RTX 5080 Live CUDA PTX Hot-Swap Witness (`[HW-WITNESSED]`)

On physical silicon (`fak#14656`, `fak@51d4c3b6c4`), `pkg/enginekit` `Runner` drove an in-process live CUDA PTX hot-swap via `cudaLibraryLoadData` / `cudaLaunchKernel` and MCP `engine_reload` (`--toolchain nvcc-ptx`) on an RTX 5080 (`sm_120`, `SmolLM2-135M-Instruct-Q8_0.gguf`, `max_tokens=64`):

- **Parity & throughput:** `64/64` greedy tokens matched (`426.54 -> 429.41 tok/s`, `63` live PTX launches, `14/14` device probes).
- **Zero weight re-upload:** `0 bytes` (`0 GiB`) weight re-upload across the swap (`272 -> 272` allocations, `538,060,032 B` resident).
- **Auto-rollback on broken PTX:** Rejected with `status: "rolled_back"` (`auto_rolled_back: true`, `slot_unload_errors: 0`) and `64/64` post-rollback token match.
- **Explicit scope caveat:** Covers the single-op `argmax_f32` PTX slot on uncaptured decode; `c-cc` host `dlopen` and larger multi-op CUDA-Graph-captured kernel hot-swaps remain separate scope. See [the RTX 5080 receipt](benchmarks/published/rtx5080-enginekit-live-cuda-hotswap-20261205/RESULTS.md).

## Epistemic integrity and witness boundaries

All offline selfcheck and `fak engine dev` stub-kernel runs (`fak engine selfcheck --json`, `fak engine gallery selfcheck --json`, `go run ./cmd/engine --selfcheck`) are `[SW-VERIFIED]` witnesses. They verify contract composition, capability resolution, `engine.lock.json` ownership, fail-closed cyber floor enforcement, guardrail clamping, and hot-reload parity/rollback mechanics without network, API keys, model weights, or GPUs.

Offline selfcheck results are never `[HW-WITNESSED]` throughput, latency, or memory-bandwidth claims. Real hardware performance claims require separate on-device measurements on physical silicon such as the [RTX 5080 live CUDA PTX hot-swap receipt](benchmarks/published/rtx5080-enginekit-live-cuda-hotswap-20261205/RESULTS.md).
