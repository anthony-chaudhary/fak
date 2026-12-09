---
title: "process persistence - deploy:process-persistence identity"
description: "Whether a deployable runs as a oneshot command, an ephemeral-process, or a supervised-resident daemon; orthogonal to whether its state is durable. Scope: deploy:process-persistence. Includes its nearest contrasts, owner, lifecycle, freshness, and exact fak query command."
---

# process persistence

**Meaning:** Whether a deployable runs as a oneshot command, an ephemeral-process, or a supervised-resident daemon; orthogonal to whether its state is durable.

## Do not conflate with

- **state durability class:** Process persistence governs crash/reboot restart behavior; state durability governs whether state survives replacement or requires migration.

## Query this identity

```console
$ fak disambiguation query "process persistence" --scope-kind "deploy" --scope-value "process-persistence" --json
```

## Identity

- **Scope:** `deploy:process-persistence`
- **Aliases:** process liveness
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
