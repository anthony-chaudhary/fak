---
title: "stateful-durable state - deploy:stateful-durable-state identity"
description: "Authoritative transactional or financial state (credit ledgers, tenant keystores, fulfillment records) gated by stateful-migrate. Scope: deploy:stateful-durable-state. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# stateful-durable state

**Meaning:** Authoritative transactional or financial state (credit ledgers, tenant keystores, fulfillment records) gated by stateful-migrate.

## Do not conflate with

- **ephemeral state:** Stateful-durable state requires gated migration; ephemeral state is disposable.
- **derived-rebuildable state:** Stateful-durable state cannot be rebuilt from git; derived-rebuildable artifacts regenerate deterministically.
- **soft-stateful state:** Stateful-durable state is authoritative transactional truth; soft-stateful state is operational continuity.
- **identity-preserved state:** Stateful-durable state requires migration gating; identity-preserved state protects host keys and credentials across swap.

## Query this identity

```console
$ fak disambiguation query "stateful-durable state" --scope-kind "deploy" --scope-value "stateful-durable-state" --json
```

## Identity

- **Scope:** `deploy:stateful-durable-state`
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
