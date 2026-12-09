---
title: "ephemeral state - deploy:ephemeral-state identity"
description: "Purely transient runtime state (in-memory traces, KV cache, spot compute) that can be discarded and recreated without migration. Scope: deploy:ephemeral-state. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# ephemeral state

**Meaning:** Purely transient runtime state (in-memory traces, KV cache, spot compute) that can be discarded and recreated without migration.

## Do not conflate with

- **derived-rebuildable state:** Ephemeral state is discarded outright; derived-rebuildable state is deterministically regenerated from committed sources.
- **soft-stateful state:** Ephemeral state can be dropped on any restart; soft-stateful operational journals and cursors should be preserved across routine swaps.
- **stateful-durable state:** Ephemeral state is disposable; stateful-durable state is authoritative truth requiring gated stateful migration.

## Query this identity

```console
$ fak disambiguation query "ephemeral state" --scope-kind "deploy" --scope-value "ephemeral-state" --json
```

## Identity

- **Scope:** `deploy:ephemeral-state`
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
