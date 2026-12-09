---
title: "soft-stateful state - deploy:soft-stateful-state identity"
description: "Local operational state (attempt journals, live tuning overrides, cadence cursors, TSDB) preserved across routine swaps without full schema migration. Scope: deploy:soft-stateful-state. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# soft-stateful state

**Meaning:** Local operational state (attempt journals, live tuning overrides, cadence cursors, TSDB) preserved across routine swaps without full schema migration.

## Do not conflate with

- **ephemeral state:** Soft-stateful operational journals should be preserved across routine swaps; ephemeral state is freely discarded.
- **stateful-durable state:** Soft-stateful state is operational continuity; stateful-durable state is authoritative ledger or billing truth requiring migration gates.

## Query this identity

```console
$ fak disambiguation query "soft-stateful state" --scope-kind "deploy" --scope-value "soft-stateful-state" --json
```

## Identity

- **Scope:** `deploy:soft-stateful-state`
- **Aliases:** none
- **Owner:** `deploykit / deploykit`
- **Lifecycle:** `current`
- **Rollout:** `on`

## Freshness

- **Verdict:** `fresh`
- **Reason:** `SOURCE_CURRENT`
- **Checked at:** `2026-12-08T00:00:00Z`
- **Probe:** `lifecycle-source/1`

## Source witnesses

- `pkg/deploykit/durability.go` (go-source, revision `lifecycle-source/1`, checked `2026-12-08T00:00:00Z`; probe `fak-disambiguation-lifecycle-source`)

[Back to the disambiguation index](../INDEX.md)
