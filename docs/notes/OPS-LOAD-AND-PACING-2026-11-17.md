# Ops Load-Accounting and Adaptive-Pacing Doctrine

- **Date:** 2026-11-17
- **Program:** Ops load-accounting and adaptive pacing (#14474)
- **Related doctrine (linked, not duplicated):** #6432 (process-forest lifecycle), #11175 (anti-slowdown maintenance engine), #10633 (`epic(always-on)`: durable availability beyond process uptime), [`docs/fak/team-node-deployment.md`](../fak/team-node-deployment.md) §4 (`fak ops daemon` operator runbook).

A pause is a state, and a state that is not recorded is indistinguishable from a crash. Any fak maintenance loop that paces or defers work must record that state durably with a closed-vocabulary reason and surface it in `fak ops status`.

## 1. Three Drivers, Separated

Adaptive pacing separates three distinct mechanisms rather than collapsing them into one heuristic:

1. **Duty-cycle cap (always-true resource bound):** bounds the fraction of wall time the maintenance loop itself consumes (`MaxDutyPercent`). Because this measures only the daemon's own work and never suppresses a sweep permanently, it may **default on** with a conservative bound.
2. **Host-pressure overlay (fast reactive layer):** slows non-relief ticks when external host CPU/memory pressure is observed. Because reactive throttling can interact badly with shared hosts and relief phases, it must **default off** (explicit opt-in).
3. **Idle adjustment (slow cadence stretch):** lengthens the tick interval during sustained quiet periods when consecutive sweeps find nothing to reclaim or repair.

**Next checkable step:** Verify in `internal/ops` config tests that duty-cycle accounting defaults on while reactive host-pressure gating defaults off.

## 2. The Relief-Immutability Ruling

The maintenance loop's most expensive phases are **pressure relief**:

- `internal/ops/engine.go:56` (`SweepLocksAndWorktrees`) frees stale locks and cold worktrees.
- `internal/ops/engine.go:76` (`SweepProcessRunaways`) terminates runaway processes holding CPU/RAM.
- `internal/ops/engine.go:106` (`ReclaimCascade`) reclaims disk bytes under storage pressure.

Suspending these phases when the host is loaded makes the host *more* loaded. Therefore:

> **Rule:** Stretching the tick interval is legal; suppressing a relief sweep is not.

Relief phases remain runnable even when the pacing layer records a stretched cadence or reactive deferral on non-relief work.

**Next checkable step:** Pin an integration witness asserting `SweepLocksAndWorktrees`, `SweepProcessRunaways`, and `ReclaimCascade` still execute when pacing is active.

## 3. Measurement vs. Judgment

Measuring the loop's own CPU/wall cost and sweep yields is unconditionally correct and **default-on**. Acting on that measurement (stretching intervals, deferring non-relief phases) is a **policy** that must remain explicit, bounded, and reversible via flags/config.

**Next checkable step:** Ensure `fak ops status` renders measured duty cycle independently of whether pacing policy is armed.

## 4. `UNKNOWN` Is Not Pressure

Host availability observation is three-way: `MEASURED`, `UNKNOWN`, or `ERROR`.

- `DensityGovernor` (`internal/harnessres/governor.go:142`) sizes *new* worker waves; failing closed on `UNKNOWN` is safe because not launching another worker never worsens host load.
- The ops maintenance loop *reduces* host load; failing closed on `UNKNOWN` would disable cleanup whenever a platform probe is unavailable.

Therefore, `UNKNOWN` and `ERROR` probe states must never trigger a host-pressure pause. Only a `MEASURED` reading above an explicit threshold may arm the opt-in reactive overlay.

**Next checkable step:** Assert in unit tests that `UNKNOWN` and `ERROR` host-probe fixtures produce zero reactive pauses.

## 5. The Exit-Condition Law

Every deferral or pause must declare three invariants before it can be entered:

1. **Un-pause condition:** the exact observable predicate that clears the state.
2. **Bounded probe cadence:** how often the daemon re-checks that predicate while paused.
3. **Hard maximum pause:** an upper wall-clock bound after which the loop resumes regardless.

A pause with no declared exit is a stop.

**Next checkable step:** Reject any pacing state transition that omits a non-zero max-pause bound or probe cadence.

## 6. What Is Deliberately Left Open (Chosen, Not Measured)

All numeric defaults in the initial program are **chosen, not measured** on real fleet hosts (`[UNVALIDATED]` — do not cite as optimal):

- The initial default `MaxDutyPercent` (bounded and justified for safety, not fleet-tuned).
- The staleness threshold for `LIVENESS` heartbeats in `fak ops status`.
- Whether the reactive host-pressure layer should ever default on for a dedicated single-tenant node.
- Fleet-wide validation of tick stretch curves across Windows, macOS, and Linux nodes (see [`docs/fak/team-node-deployment.md`](../fak/team-node-deployment.md) §4).

**Next checkable step:** Collect real multi-day ops duty-cycle logs on a live team node before tightening any default threshold.

## 7. Falsifiers

The design is falsified if any integration witness observes:

1. A relief sweep (`SweepLocksAndWorktrees`, `SweepProcessRunaways`, or `ReclaimCascade`) suppressed while paused.
2. An `UNKNOWN` or `ERROR` host-probe state causing a pause.
3. A pause state that exceeds its declared hard maximum pause or lacks a durable record in `fak ops status`.
4. A pacing policy that activates yet fails to reduce measured non-relief loop cost over the test window.

**Next checkable step:** Run the `internal/ops` pacing witness suite against all four falsifiers whenever pacing logic or `docs/fak/team-node-deployment.md` §4 changes.
