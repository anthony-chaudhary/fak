---
title: "State durability taxonomy"
description: "Six-rung state durability ladder, orthogonal process persistence and upgrade strategy axes, and four-way disambiguation of 'durable' in fak."
---

# State durability taxonomy

Never label a system "durable" or "ephemeral" in the abstract. A deployable
component has distinct **state durability** (what survives replace/upgrade),
**process persistence** (what survives crash or reboot), and **upgrade strategy**
(how changes roll out).

## Four-way disambiguation of "durable"

| Axis | Question | Canonical owner |
|---|---|---|
| **State durability** (`#state-durability-class`) | What happens to state when the component is replaced or upgraded? | `pkg/deploykit` `DurabilityClass` |
| **Process persistence** (`#process-persistence`) | Does the OS supervisor keep the process alive across crash or reboot? | `pkg/deploykit` `ProcessPersistence` |
| **Memory durability** | Does a fact survive a session or window boundary? | `internal/ctxmmu` / `docs/shared-state-ladder.md` |
| **Commit durability** | Is a change an ancestor of `origin/main`? | `git merge-base --is-ancestor` |

## State durability class

`pkg/deploykit.DurabilityClass` defines six closed rungs in ascending
preservation order (`Rank()` 0..5):

### `ephemeral`

Purely transient runtime state (in-memory traces, KV cache, spot compute VMs,
live request buffers). Safe to discard and recreate (`AllowsDestructiveReplace() == true`).

### `derived-rebuildable`

Materialized outputs deterministic from committed source or specs (compiled
binaries, `model-briefs`, generated indexes). Safe to discard and rebuild from
`rebuild_from`.

### `declarative-config`

Desired-state configuration owned by a spec or git source (`fak.toml`, client
settings, router config, systemd unit text). Reconciled via `converge-in-place`.

### `soft-stateful`

Local operational state that improves continuity or auditability across restarts
(attempt journals, live tuning overrides, cadence cursors, TSDB metrics,
non-authoritative leases). Must be preserved across routine swaps (`RequiresPreserveAcrossReplace() == true`),
but is not irreplaceable financial/identity truth.

### `identity-preserved`

Cryptographic keys, machine identity, WireGuard/tunnel credentials, or persistent
host subvolumes. Loss breaks trust or identity; never `recreate` destructively.

### `stateful-durable`

Authoritative transactional or financial state (credit/grant ledgers, tenant
keystores, webhook fulfillment records). Requires `stateful-migrate` and an
explicit migration gate (`--allow-stateful-migration` in `fak-sync up manifest`).

## Process persistence

`pkg/deploykit.ProcessPersistence` is orthogonal to state durability:

- `oneshot`: runs to completion and exits (CLI tools, build steps, apply verbs).
- `ephemeral-process`: bound to an interactive or un-supervised lifetime (e.g. a local dashboard process with no OS restart unit).
- `supervised-resident`: managed by an OS supervisor (systemd, launchd, Windows SCM, or cadence wake) that restarts on crash or reboot.

A `supervised-resident` process can still have `ephemeral` state (e.g. a stateless
decode worker), and a `oneshot` tool can mutate `stateful-durable` state.

## Composite surfaces and the ceiling invariant

Real systems mix surfaces (for example a router with ephemeral in-memory traces,
a derived binary, declarative startup config, and a soft-stateful journal).
`DurabilitySpec.StateSurfaces` names each surface explicitly and enforces the
**ceiling invariant**: a parent component's `DurabilityClass.Rank()` must be
greater than or equal to every child `StateSurface.Class.Rank()`.
