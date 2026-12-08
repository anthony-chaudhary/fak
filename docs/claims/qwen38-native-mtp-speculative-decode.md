---
title: "Qwen 3.8 native MTP speculative decode — shipped mechanisms, simulated performance"
description: "Shipped MTP rollback, cache-coexistence, and Metal verification mechanisms; comparative throughput and hardware scaling remain simulated pending physical evidence."
---

# Qwen 3.8 native MTP speculative decode — shipped mechanisms, simulated performance

[← Claims index](../../CLAIMS.md)

> **Mixed-status claim.** The implementation mechanisms below retain their `[SHIPPED]` status.
> The 15.22 tok/s 4-way comparison and hardware-speedup values are `[SIMULATED]` fixtures:
> their advertised packet and raw evidence files are missing. See the
> [simulated-results discipline](../standards/simulated-results-discipline.md) and open
> measurement issue [#12239](https://github.com/anthony-chaudhary/fak/issues/12239).

- [SHIPPED] Recurrent state rollback (host-side) (`internal/compute/recurrent_rollback.go`): slot shadow rewind over Go `[]float32` state (no device allocation in this file) to the accepted token prefix. The D2H receipt fields (`D2HBytes`, `D2HEvents`, `ZeroD2HVerified`) are literal constants (`recurrent_rollback.go:211-213`), not counted transfers. No measured latency win over the host path is shown: the host comparator is a simulated 50 µs sleep plus copy (`recurrent_rollback.go:275`). Witness: `internal/compute/recurrent_rollback_test.go` `TestRecurrentRollbackAccuracy`, `TestRecurrentRollbackZeroD2H` (corrected 2026-12-07: constant receipt fields and a simulated host baseline; `TestRecurrentRollbackLatencyImprovement` only logs and asserts nothing).
- [SHIPPED] MTP cache coexistence and graceful fallback downgrade (`internal/model/mtp_cache_coexist.go`): supports prompt prefix reuse with MTP draft sessions. When divergence $\le$ `MaxRecurrentRollbackDepth` (default $K=4$), executes on-device recurrent rollback; when divergence exceeds rollback depth, executes graceful cold prefill fallback while preserving MTP readiness for subsequent turns. Witness: `internal/model/mtp_cache_coexist_test.go` `TestMTPCacheCoexistPromptDivergenceRollbackAndFallback`.
- [SHIPPED] unified-memory Metal MTP draft-verify-rollback loop (`internal/model/metal_mtp.go`, `internal/agent/inkernel_planner.go`): resident MTP candidate proposal generation, wide-M Metal verification dispatch, atomic Context-MMU page commit/rollback (`ctxmmu.CheckpointManager`), and greedy temperature-zero tripwires into an autonomous speculative decode loop. Integrated into `InKernelPlanner.generateReusedRecovering` with verified bit-exact token sequence identity against baseline autoregressive decode and prompt prefix cache coexistence. Witness: `internal/model/metal_mtp_test.go` `TestMetalMTPDraftVerifyRollbackLoop` and `internal/agent/inkernel_planner_test.go` `TestInKernelPlannerMetalMTP`.
- [SHIPPED] Wide-M Tail-Causal SDPA Metal 4 TensorOps and batched recurrent GDN (`internal/metalgemm/sdpa_nax_tile.go`): Multi-token speculative verification kernel ($M=16..24$) reading K/V tiles once per simdgroup pair with bit-exact parity against serial execution. The earlier memory-access figure is a count of K/V tile loads in the Go reference (one tiled load versus M scalar loads per tile), not measured memory traffic; the M=4 latency ratio is one unasserted log value from a single run with no stored receipt (corrected 2026-12-07: counted loads, not measured bandwidth; the 1.07 ratio and '>3.2' efficiency are unrecorded). Witness: `internal/metalgemm/sdpa_nax_tile_test.go` `TestMetalWideMSpeculativeVerification`.
- [SIMULATED] 4-way unified-memory MTP comparison fixture (`internal/macbench/mtp_comparison.go`, `cmd/fak/macbench.go`): the 15.22 tok/s fak-native value, 0.785 acceptance rate, and comparisons with llama.cpp, AX Engine, and MTPLX are constructor-generated fixture values, not observed Apple laptop measurements (corrected 2026-12-07: the 15.22 tok/s and 0.785 figures and all llama.cpp, AX Engine, and MTPLX ratios are struck; no speed comparison is supported). The advertised `experiments/benchmark/runs/by-machine/node-macos-a/20260908T160000Z-macbench-mtp/packet.json` and its digest-bound raw/quality files are not committed. The packets are regenerated deterministically (fixture/envelope class) by `fak macbench ensure-runs` and validated by `fak macbench validate-comparison` / `validate-agentic-mtp` under `make mac-perf`, so `make mac-perf` is a FIXTURE/envelope plus Metal-microbench gate, **not** a physical 4-arm MTP comparison. Physical promotion remains open in [#12239](https://github.com/anthony-chaudhary/fak/issues/12239).
- [SHIPPED] Multi-Token Prediction parameter tuning engine (`cmd/tunemtp`, `internal/mtptune`): automated search and profiling over draft depth $K \in \{1..8\}$ and acceptance probability curves. The engine and deterministic tests are shipped; the simulator's default grid optimum is $K=5$ (36.89 tok/s at P=0.60, no committed raw, a mean over the Code, Math, and JSON tasks; per-task K=5 values Code 40.05, Math 22.01, JSON 48.62 come from a local re-run of `cmd/tunemtp` with no committed raw); $K=4$ is top only when the grid is capped at K<=4 for the Code task (38.60 tok/s, no committed raw). No physical sweep exists (corrected 2026-12-07: K=4 ranking not reproduced by the default grid). Witness: `cmd/tunemtp/main_test.go` and `internal/mtptune/tune_test.go`.
- [SIMULATED] Modeled decode throughput on unified-memory APU LPDDR5X (assumed 200 GB/s bus, 13.55 GB weights, assumed coding acceptance $\rho \approx 0.82$): the simulator gives 38.60 tok/s at $K=4$ (Code, P=0.60; no committed raw) and emits no no-MTP baseline, so no speedup multiplier is supported. The earlier 2.35 ratio and 44.5 tok/s figures are struck; no physical run exists (corrected 2026-12-07: parametric model on assumed inputs). Witness: `docs/model/qwen38-native-mtp-envelope.md` and `internal/mtptune/tune.go`.

## Physical promotion gate

Promote either performance claim only after [#12239](https://github.com/anthony-chaudhary/fak/issues/12239)
commits the missing packet and digest-bound raw/quality evidence from the named physical host,
with exact artifact/runtime/prompt/cache identity, at least 20 observed samples per comparison
arm, fallback and rollback accounting, output-quality parity, and a successful
`fak macbench validate-mtp-comparison` readback. Independent read-back must also confirm that
fak-native—not a fixture constructor or external fallback—executed the measured path.

The physical 4-arm comparison remains **PENDING_HARDWARE**. On `node-macos-a` the blockers observed
against the expected arm targets are: AX Engine 7.2.0 is absent; MTPLX is 2.11.2 (not the expected
2.9.0) and reports the 27B model `can_run:false`; llama.cpp is 8200 (not the expected b3600) with no
`--spec-type draft-mtp`; and swap is near-exhausted (~18.9/20.5 GB), so the strict mtpbench runner
cannot clear its no-swap-growth gate. The software increment is verified by
`go test -v ./internal/macbench -run TestValidateMTPComparisonPacketNodeMacOSA` and a `make mac-perf`
exit 0, but that is fixture/envelope validation only, **not** a `[HW-WITNESSED]` performance claim.
