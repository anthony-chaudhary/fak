---
title: "state durability class - deploy:state-durability identity"
description: "A six-rung classification (ephemeral, derived-rebuildable, declarative-config, soft-stateful, identity-preserved, stateful-durable) of what happens to a component's state across replace or upgrade. Scope: deploy:state-durability. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# state durability class

**Meaning:** A six-rung classification (ephemeral, derived-rebuildable, declarative-config, soft-stateful, identity-preserved, stateful-durable) of what happens to a component's state across replace or upgrade.

## Do not conflate with

- **process persistence:** State durability governs whether data survives replace or upgrade; process persistence governs whether an OS supervisor restarts the process.

## Query this identity

```console
$ fak disambiguation query "state durability class" --scope-kind "deploy" --scope-value "state-durability" --json
```

## Identity

- **Scope:** `deploy:state-durability`
- **Aliases:** durability class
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
