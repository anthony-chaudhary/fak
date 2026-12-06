---
title: "Agent-queue migration map from dispatch-loop, goal-fleet, and supervisor tooling"
description: "Semantic differences, reuse boundaries, equivalent commands, dual-controller guards, compatibility, and rollback when migrating to fak agent-queue."
---

# Migrating to `fak agent-queue` from `dispatch-loop`, `goal-fleet`, and supervisor tooling

`fak agent-queue` (`internal/agentqueue`, `cmd/fak/agent_queue.go`) provides a desired-state queue controller over bounded worker pools (`PoolSpec`: `min`, `desired`, `max` with `0 <= min <= desired <= max`) stored in schema `fak.agentqueue.snapshot.v1`. Rather than adding a parallel unguarded executor, `fak agent-queue` delegates every accepted attempt to `fak dispatch tick` (`internal/agentqueue/actuator.go`) so DOS admission, lane leases, detached worktrees, `fak guard`, landing, and independent witnesses stay on one path.

## Semantic differences

| Dimension | `dispatch-loop` (`fak dispatch auto\|wave\|tick`) | `fak-dev goal-fleet` / `goal-launch` | DOS supervisor (`dos loop --enact` / `/dos-dispatch-loop`) | `fak agent-queue` (`reconcile\|run\|emit-reconciler`) |
|---|---|---|---|---|
| Work unit | Open GitHub issues routed to `dos.toml` lanes | Goal contracts directory or pointer file (`--contracts-dir`, `--pointer`) | Plan portfolio units (`PLAN-*.md`) or lane tasks | Durable `Intent` records separate from ephemeral `Attempt` records |
| Concurrency target | Host/seat caps plus `--max-wave` per tick | Sequential/bounded fleet execution via `goalrunner.RunFleetPlan` | Target lane worker count (`--target N`) | Declarative `PoolSpec` bounds (`min <= desired <= max`) per pool |
| Crash & restart recovery | Log scan over `.dispatch-runs/` PIDs | Per-worker timeout (`--timeout-min`) and run logs | Watchdog restart (`FleetSupervisorWatchdog`) | Explicit `reconcile-restart` dispositions (`ADOPT`, `REPLACE`, `HOLD`) |
| Execution substrate | `fak dispatch tick` + `fak guard` + worktrees | `goalrunner.LaunchDetachedWorker` (`--guarded=true` default) | `cmd/dispatchworker` (`/dos-dispatch-loop --lane`) | Delegates every start to `fak dispatch tick --target-issue ... --lane ...` |
| State durability | Stateless per-tick scan plus `.dispatch-runs/` artifacts | `.goal-runs` artifacts and contract results | DOS lease and plan state | Atomic snapshot file (`queue.json`) with CAS `generation` lock |

## Reuse boundaries (single guarded executor)

`fak agent-queue` owns only desired-state planning and queue state transitions:

- **Queue ownership (`internal/agentqueue`)**: `PoolSpec.Validate`, `Reconcile` (`Start` / `Hold`), `Store.Reserve` CAS generation locking (`<state>.lock`), `ReconcileRestart` process liveness inspection, and `ActuateReserved` reservation recording.
- **Reused verbatim (`fak dispatch tick` + `fak guard`)**: DOS admission and lane leases, managed detached worktrees (`internal/workerworktree`), `fak guard` capability floor (`cmd/fak/guard_agentqueue_handoff.go`), landing, `.witness` / `dos commit-audit` resolution (`cmd/fak/dispatch_agentqueue_witness.go`), and cleanup.

`ActuateReserved` constructs `fak dispatch tick --target-issue <N> --lane <lane> --lease-id ... --live --json` and passes launch identity only through `FAK_AGENTQUEUE_STATE_PATH`, `FAK_AGENTQUEUE_ATTEMPT_ID`, and `FAK_AGENTQUEUE_NONCE`. The `fak guard` wrapper validates that handoff and removes those three variables before launching the wrapped agent.

## Equivalent old and new commands

### Plan / dry-run capacity before spawning

Legacy:

```bash
fak dispatch route --json
fak dispatch auto --json
fak-dev goal-fleet --contracts-dir contracts/ --dry-run --json
```

`fak agent-queue`:

```bash
fak agent-queue reconcile --state queue.json --json
```

### Execute one bounded pass or single issue

Legacy:

```bash
fak dispatch tick --target-issue 101 --lane docs --lease-id start:docs --live --json
```

`fak agent-queue` (using a `queue.json` snapshot containing the `docs` intent for issue `101`):

```bash
fak agent-queue run --state queue.json --once --reconcile-restart --json
```

### Recover orphaned attempts after host or controller restart

Legacy (manual log/PID inspection plus watchdog):

```bash
fak dispatch progress --json
```

`fak agent-queue`:

```bash
fak agent-queue reconcile-restart --state queue.json --json
fak agent-queue reconcile-restart --state queue.json --apply --json
```

### Unattended scheduler registration

Legacy (`FleetIssueDispatch` / `FleetSupervisorWatchdog` OS tasks):

```text
FleetIssueDispatch -> fak dispatch auto
```

`fak agent-queue`:

```bash
fak agent-queue emit-reconciler --target taskscheduler --state queue.json --interval 1m --reconcile-restart
fak agent-queue emit-reconciler --target systemd --state queue.json --interval 1m --reconcile-restart
fak agent-queue emit-reconciler --target launchd --state queue.json --interval 1m --reconcile-restart
```

## Guards rejecting contradictory dual controllers

Running two top-level controllers concurrently against the same snapshot or lane is fenced at four layers so capacity cannot be double-claimed:

1. **Snapshot CAS generation & file lock (`internal/agentqueue/store.go`)**: `Store.Reserve(ctx, expectedGeneration)` acquires `<state>.lock` (`flock.TryLock`) and rejects stale reconcilers with `ErrGenerationConflict` when another controller already advanced `Generation`.
2. **Pre-spawn fencing nonce (`cmd/fak/guard_agentqueue_handoff.go`)**: `validateDispatchAgentQueueHandoff` verifies `attempt.State == AttemptLaunching`, matching `Nonce`, `PID == 0`, zero `StartedAt`, fresh `LaunchDeadline`, and matching `Issue`/`Lane`. A duplicate or late launcher fails before spawning a child.
3. **Witness & lineage fencing (`cmd/fak/dispatch_agentqueue_witness.go`, `internal/agentqueue/lineage.go`)**: `resolveDispatchAgentQueueWitness` validates schema `fak.agentqueue.dispatch.v1`, exact `AttemptID`/`Nonce`/`Issue`/`Lane`/`Stem`, and managed worktree path (`workerworktree.IsWorkerWorktree`); `Store.ResolveWitnessHeld` returns `ErrFenced` on conflicting terminal results, and lineage verification returns `ErrLineageMismatch`.
4. **Operational exclusivity**: Do not run `FleetIssueDispatch` (`fak dispatch auto`), `FleetDOSDispatchWatchdog` (`dos loop --enact`), or `fak-dev goal-fleet` concurrently on the same lane or issue cohort as `fak agent-queue run` / `emit-reconciler`. Partition by lane or disable the legacy scheduled task before enabling the emitted reconciler.

## Compatibility path and rollback

### Phased compatibility path

1. **Non-queue coexistence**: Legacy `fak dispatch tick` runs without a `.agentqueue` sidecar continue working unchanged; `resolveDispatchAgentQueueWitness` treats `os.ErrNotExist` on `<stem>.agentqueue` as a legacy non-queue worker.
2. **Read-only validation**: Run `fak agent-queue reconcile --state queue.json --json` and `reconcile-restart --state queue.json --json` against a trial snapshot while legacy loops keep ownership.
3. **Single-tick handoff**: Drain or pause overlapping `FleetIssueDispatch` / `goal-fleet` runs for the target lane, then run `fak agent-queue run --state queue.json --once --reconcile-restart --json`.
4. **Scheduled reconciliation**: Install the scheduler artifact emitted by `fak agent-queue emit-reconciler`.

### Rollback procedure

1. **Stop the queue controller**: Disable or remove the scheduler unit emitted by `fak agent-queue emit-reconciler` (or terminate `fak agent-queue run`).
2. **Let active guarded ticks finish**: In-flight workers already run inside `fak dispatch tick` + `fak guard`, so they complete landing and `.witness` / `dos commit-audit` verification normally without queue-loop intervention.
3. **Preserve or inspect state**: Keep `queue.json` for post-mortem (`fak agent-queue reconcile-restart --state queue.json --json`) to see which attempts were `ADOPT` / `REPLACE` / `HOLD`.
4. **Restore legacy driver**: Re-enable `fak dispatch auto` (`FleetIssueDispatch`), `fak-dev goal-fleet`, or `dos loop --enact` on the drained lane.
