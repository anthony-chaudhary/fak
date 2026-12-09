---
title: "identity-preserved state - deploy:identity-preserved-state identity"
description: "Cryptographic keys, machine identity, tunnel credentials, and preserved subvolumes that must survive reimage or swap. Scope: deploy:identity-preserved-state. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# identity-preserved state

**Meaning:** Cryptographic keys, machine identity, tunnel credentials, and preserved subvolumes that must survive reimage or swap.

## Do not conflate with

- **stateful-durable state:** Identity-preserved state protects host keys and credentials across swap; stateful-durable state requires explicit schema or data migration.

## Query this identity

```console
$ fak disambiguation query "identity-preserved state" --scope-kind "deploy" --scope-value "identity-preserved-state" --json
```

## Identity

- **Scope:** `deploy:identity-preserved-state`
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
