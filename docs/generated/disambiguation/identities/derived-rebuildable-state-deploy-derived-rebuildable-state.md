---
title: "derived-rebuildable state - deploy:derived-rebuildable-state identity"
description: "Materialized artifacts (binaries, model briefs, indexes) deterministically rebuilt from committed sources rather than migrated. Scope: deploy:derived-rebuildable-state. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# derived-rebuildable state

**Meaning:** Materialized artifacts (binaries, model briefs, indexes) deterministically rebuilt from committed sources rather than migrated.

## Do not conflate with

- **ephemeral state:** Derived-rebuildable artifacts regenerate from a named source stamp; ephemeral state has no source to rebuild from.
- **stateful-durable state:** Derived-rebuildable artifacts can be replaced from trunk; stateful-durable data cannot be rebuilt from git.

## Query this identity

```console
$ fak disambiguation query "derived-rebuildable state" --scope-kind "deploy" --scope-value "derived-rebuildable-state" --json
```

## Identity

- **Scope:** `deploy:derived-rebuildable-state`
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
