---
name: engine-creator
description: Create or customize a fak-native composable inference engine from a user's needs using pkg/enginekit (v1alpha1). Use when someone asks to build a custom inference engine, compose hardware/model/kvmmu/scheduler/decoding/cybernetics/cyber/surface planes, start from an engine gallery preset, or customize engine/spec.go and engine/hooks.go with offline selfcheck verification.
---

# /engine-creator — user need to rebuilt fak-native inference engine

Compose a standalone Go inference engine around `pkg/enginekit` (`v1alpha1`) with zero `fak/internal/*` imports, zero forked `cmd/fak` code, and no rigid config-only ceiling. `pkg/enginekit` occupies the middle ground between fragile one-shot hero prompts and static config-only classic inference servers: developers and AI agents write real Go code across eight explicit planes, customize `engine/spec.go` and `engine/hooks.go`, and rebuild and selfcheck offline.

The minimum successful run is an external directory that builds and passes offline selfcheck (`[SW-VERIFIED]`) after one user-owned customization.

## Intake: decide only what changes the engine

Write this five-line frame before editing:

- **For:** the operator or team running the inference engine.
- **Problem:** the workload, latency, memory, or policy gap they face now.
- **Today:** the next-best alternative (one-shot script or rigid config-only server) and its maintenance cost.
- **Better because:** the smallest observable improvement in `engine/spec.go` or `engine/hooks.go`.
- **Witness:** the exact build and selfcheck command that proves it.

Classify centrality as `Core`, `Enabling`, `Stewardship`, or `Peripheral`, then check all four project problems:

| Check | Engine question |
|---|---|
| P1 managed context | How should `kvmmu` and `model` handle context windows, prefix reuse, and memory tiers? |
| P2 net-true efficiency | Against which real baseline will latency, memory, or cost be compared once measured on hardware? |
| P3 bounded adaptation | Which `cybernetics` guardrails (`ControlGuardrails`) and `cyber` locked floors remain fail-closed? |
| P4 integrated operations | How will the user build, run, inspect NDJSON events, upgrade `--fak-version`, and recover it? |

Ask follow-ups only when an answer changes the hardware/model target, plane components, cyber floors, or witness. Prefer a runnable default over a questionnaire.

## Choose a track

### Track 1: Quick external engine (`fak engine init`)

Use this when you know the target directory and module path and want a clean baseline immediately.

1. Pick an external target directory outside `fak` and a Go module path.
2. Run:

   ```text
   fak engine init --dir <target> --module <module> [--preset <id>] [--fak-version <v>] [--json]
   ```

3. Read `<target>/engine.lock.json` (`fak.engine.lock/v1`) before editing. Edit only `user`-owned files:
   - `engine/spec.go` (hardware/model targets, use-case profile, components across the 8 planes, cybernetics guardrails, cyber locked floors)
   - `engine/hooks.go` (`AdmitCyber`, `Schedule`, `DecodeStep`, `ControlTick`)
   - `README.md`
4. Leave `generated` files untouched (`go.mod`, `engine.lock.json`, `cmd/engine/main.go`, `generated/runtime.go`).
5. Rebuild and run the offline selfcheck from inside `<target>`:

   ```text
   cd <target>
   go build -o engine-bin ./cmd/engine
   go run ./cmd/engine --selfcheck
   ```

### Track 2: Start from a gallery preset (`fak engine gallery`)

When the workload is known, inspect and seed from one of the six built-in presets:

```text
fak engine gallery list [--json]
fak engine gallery show --id <preset> [--json]
fak engine gallery init --id <preset> --dir <dir> [--json]
fak engine gallery selfcheck [--id <preset>] [--json]
```

Built-in presets:

| Preset ID | Intended workload |
|---|---|
| `consumer-16gb-128k` | Local 16 GB workstation with 128k `kvmmu` tiering |
| `airgapped-cyber-enclave` | `fail_closed` posture with locked `zero_egress`, `quarantine`, and `signed_receipts` |
| `cybernetic-autotune-lab` | Active `cybernetics` loop with `ControlGuardrails`, cooldown, hysteresis, and rollback |
| `edge-embedded-robotics` | Tight-latency embedded target with bounded batch and draft depth |
| `agentic-tool-native` | Prefix-preserving `kvmmu`, structured `decoding`, and tool-ready `surface` |
| `multi-tenant-serving-fleet` | `tenant_isolation` locked floor, fair `scheduler`, and per-tenant receipts |

### Track 3: Deep composition across the eight planes

Compose `engine/spec.go` with `enginekit.New(id, version)` across the eight root planes:

1. `hardware` (`PlaneHardware`): silicon target, memory budget, backend capability.
2. `model` (`PlaneModel`): model family, quantization, context limit.
3. `kvmmu` (`PlaneKVMMU`): KV-cache tiering, paging, eviction, prefix reuse.
4. `scheduler` (`PlaneScheduler`): admission, batching, concurrency bounds.
5. `decoding` (`PlaneDecoding`): sampling, draft/speculative depth, structured output.
6. `cybernetics` (`PlaneCybernetics`): sensors (`TauMsPerTok`, `FSpecMsPerTok`, `TTFTMs`, `KVPressure`), `ControlGuardrails`, and `ClampAction`.
7. `cyber` (`PlaneCyber`): posture (`default_open` or `fail_closed`) and `LockedFloors` (`quarantine`, `zero_egress`, `tenant_isolation`, `signed_receipts`).
8. `surface` (`PlaneSurface`): CLI/HTTP/MCP projection and NDJSON event emission.

Rules enforced by `Builder.Build()` and `Runner`:
- Every component's `Requires` capabilities must be satisfied by `EngineSpec.Capabilities` or another component's `Provides`.
- Duplicate `(plane, id)` pairs are rejected.
- Violating any entry in `Cyber.LockedFloors` fails closed with `CodePolicyViolation`.
- `ControlTick` actions are clamped by `ClampAction(action, guardrails)`.
- `AdmitCyber` denial fails closed before scheduling or decoding.

## Ownership, rebuild, and upgrade contract

- `engine.lock.json` (`fak.engine.lock/v1`) records `FAKModule`, `FAKVersion`, `ContractVersion` (`v1alpha1`), `SpecDigest` (SHA-256), `Preset`, and `Ownership`.
- Re-running `fak engine init` refreshes `generated` files (`go.mod`, `engine.lock.json`, `cmd/engine/main.go`, `generated/runtime.go`) and preserves `user`-owned files (`engine/spec.go`, `engine/hooks.go`, `README.md`) byte-for-byte.
- Run `fak engine selfcheck [--json]` from the `fak` checkout to verify the offline generator, lockfile contract, fail-closed cyber floors, and guardrail clamping.
- Rebuild the external engine after every `engine/spec.go` or `engine/hooks.go` change.

## Live Component & Kernel Hot Reload

- Launch a generated engine with live file watching: `go run ./cmd/engine --serve --addr 127.0.0.1:8080 --watch` (after `fak engine init`).
- Edit `engine/kernel.go` and apply a live swap with `--toolchain c-cc|nvcc-ptx`:
  ```text
  fak engine reload --dir <target> --parity --rollback-on-regression --toolchain c-cc
  ```
- Revert to the prior verified slot anytime with `fak engine rollback --dir <target>`.
- Invoke live reload, rollback, and component inspection remotely via `POST /v1/engine/mcp`.

## Epistemic integrity

- All offline selfcheck runs (`fak engine selfcheck --json`, `fak engine gallery selfcheck --json`, `go run ./cmd/engine --selfcheck`) are `[SW-VERIFIED]` witnesses. They prove contract composition, lockfile integrity, fail-closed policy enforcement, guardrail clamping, and NDJSON semantic event emission (`engine.locked`, `cyber.admitted`, `scheduler.admitted`, `decode.step`, `cybernetics.tick`, `engine.receipt`).
- Never claim `[HW-WITNESSED]` throughput, tokens/sec, TTFT, or memory-bandwidth numbers from an offline selfcheck. Hardware performance claims require separate measurements on physical silicon.

## Completion receipt

Close with scannable bullets:

- verdict first: `working` (`[SW-VERIFIED]`) or `not yet`;
- `For / Problem / Today / Better because / Witness`;
- external directory, preset (if used), `SpecDigest`, and pinned `module@version`;
- `user`-owned paths modified (`engine/spec.go`, `engine/hooks.go`, `README.md`);
- exact `go build` and `--selfcheck` / `fak engine selfcheck --json` evidence;
- explicit note that offline selfcheck is `[SW-VERIFIED]` (no `[HW-WITNESSED]` throughput claimed).

## References

- `docs/engine-init.md`
- `pkg/enginekit/` (`v1alpha1`)
- `docs/spine-first-defaults.md`
- `docs/standards/epistemic-integrity.md`
