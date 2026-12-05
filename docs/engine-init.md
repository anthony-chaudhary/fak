---
title: "fak engine init: build a composable inference engine"
description: "Generate a minimal external Go inference engine on pkg/enginekit (v1alpha1), compose across 8 root planes, and run deterministic offline selfchecks."
---

# fak engine init

`fak engine init` generates a standalone Go inference engine project outside the `fak` checkout. The generated project imports only the public `pkg/enginekit` (`v1alpha1`) contract with zero `fak/internal/*` imports, pins its `fak` module version in `engine.lock.json`, and runs deterministic offline selfchecks with structured NDJSON semantic events.

```text
fak engine init --dir ./my-engine --module example.com/my-engine
cd ./my-engine
go build -o engine-bin ./cmd/engine
go run ./cmd/engine --selfcheck
go run ./cmd/engine --prompt "hello" --json
go run ./cmd/engine --serve --addr 127.0.0.1:8080
```

## Core thesis: the composable middle ground

Most local and production inference workflows get stuck at one of two extremes:

1. **Fragile one-shot hero prompts:** ad-hoc scripts or generated one-off files that cannot be version-pinned, diffed, upgraded, or verified against policy floors.
2. **Rigid config-only classic inference servers:** static YAML/JSON flags that expose a fixed set of knobs and force you to fork the server whenever you need custom scheduling, KV-cache tiering, cybernetic control loops, or admission hooks.

`pkg/enginekit` (`v1alpha1`) targets the middle ground. Developers and AI agents compose real Go code across eight explicit architectural planes, customize `engine/spec.go` and `engine/hooks.go`, and rebuild and selfcheck offline in seconds.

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
| `airgapped-cyber-enclave` | Zero-egress secure environment | `fail_closed` cyber posture with locked `zero_egress`, `quarantine`, and `signed_receipts` floors |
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
- `NewHTTPHandler(r)` exposes an OpenAI-compatible serving surface (`GET /healthz`, `GET /v1/models`, `GET /v1/engine/spec`, `POST /v1/chat/completions`) that enforces `AdmitCyber` fail-closed (`403 Forbidden`), maps scheduler rejections to `429 Too Many Requests`, and attaches `X-Fak-Engine-ID`, `X-Fak-Spec-Digest`, `X-Fak-Cyber-Decision`, and `X-Fak-Receipt-Digest` headers.

## External-agent RSI loop (`fak engine rsi`)

Even on pre-optimized hardware, real deployments face workload shifts, tenant/SLO tradeoffs, and user goals `x` that cannot be baked into the engine binary or handled by a static internal PID loop. `pkg/enginekit` exposes a fail-closed external-agent RSI surface on `NewHTTPHandler(r)`:

- `GET /v1/engine/telemetry`: live ring-buffered `TrafficObservation` (`avg`/`p95` TTFT and tau, KV pressure, workload/tenant counts, active `ExternalPolicy`).
- `GET` / `POST /v1/engine/rsi/policy`: inspect or apply an `ExternalPolicy` (`WorkloadRules` for prefix pinning, batch caps, token caps, KV-pressure shedding, plus `ControlOverrides` and `CustomParams`). Attempts to weaken `Cyber.LockedFloors` fail closed (`403 Forbidden`), and control actions are clamped by `ControlGuardrails`.
- `POST /v1/engine/rsi/revert`: roll back to the prior incumbent policy and control state.

`pkg/enginekit/rsi` drives the closed observe → propose → apply → evaluate → keep/revert loop from outside the engine, supporting any OpenAI-compatible inference endpoint (such as `fak serve` via `--agent-url`) or `fak engine rsi --demo --json` (`[SW-VERIFIED]`).

## Live Component & Kernel Hot Reload

Generated engines support live component and kernel hot reload in-process while serving traffic:

1. Initialize and launch with watch mode enabled:

   ```text
   fak engine init --dir ./my-engine --module example.com/my-engine
   cd ./my-engine
   go run ./cmd/engine --serve --addr 127.0.0.1:8080 --watch
   ```

2. Edit `engine/kernel.go` (or `engine/spec.go` / `engine/hooks.go`) and trigger a live reload with parity verification and automatic rollback on regression:

   ```text
   fak engine reload --dir ./my-engine --parity --rollback-on-regression --toolchain c-cc
   ```

   - `--toolchain c-cc|nvcc-ptx`: selects the native kernel compiler toolchain (`c-cc` for host C/C++ shared objects, `nvcc-ptx` for CUDA PTX kernels).
   - `--parity`: runs reference-vs-candidate output parity checks before swapping the active slot.
   - `--rollback-on-regression`: restores the previous active slot automatically if parity or latency checks regress.
   - `fak engine rollback --dir ./my-engine`: manually reverts to the prior verified slot.
   - `POST /v1/engine/mcp`: exposes live component, kernel reload, and rollback controls as MCP tool calls on the running serving surface.

## Epistemic integrity and witness boundaries

All offline selfcheck commands (`fak engine selfcheck --json`, `fak engine gallery selfcheck --json`, and `go run ./cmd/engine --selfcheck`) are `[SW-VERIFIED]` witnesses. They verify contract composition, capability resolution, `engine.lock.json` ownership, fail-closed cyber floor enforcement, guardrail clamping, and deterministic NDJSON event emission without network, API keys, model weights, or GPUs.

Offline selfcheck results are never `[HW-WITNESSED]` throughput, latency, or memory-bandwidth claims. Real hardware performance claims require separate on-device measurements on physical silicon.
