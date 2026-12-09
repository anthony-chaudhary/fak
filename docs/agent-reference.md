# Agent Reference (`fak`)

> Reference details moved out of [`AGENTS.md`](../AGENTS.md) to keep the always-on agent prefix compact.

## First Proof & Build Walkthrough

```bash
go build -o fak ./cmd/fak
./fak preflight --policy examples/customer-support-readonly-policy.json --tool refund_payment --args "{}"   # -> DENY (POLICY_BLOCK)
./fak preflight --policy examples/customer-support-readonly-policy.json --tool search_kb     --args "{}"   # -> ALLOW
```

Full walkthrough: [`docs/repro-packet.md`](repro-packet.md). Build profiles: [`docs/dev-tooling.md`](dev-tooling.md#build-profiles).
Common gates: `make build`, `make smoke`, `make test-fast`, `make mac-perf`, `make test-race`, `make test`, `make ci`.

## Proof-by-Default Matrix

Match the proof artifact to the failure class before claiming a fix:
- **TUI / visual**: captured render-witness test (e.g. `cmd/fak/watchdog_autoheal_test.go` `TestWatchdogAutohealKeepsAgentPaneClean`) plus before/after screenshot for live UIs.
- **Logic / behavior**: repro test that fails before the fix and passes after.
- **Runtime / CLI / integration**: real path execution via `fak validate --mine <paths> --smoke`, `make smoke`, `make dogfood-test`, or `make test-integration`.
- **Hardware / performance**: physical silicon witness (`fak hil`, `make mac-perf`, on-device GPU receipt); simulations are early indicators only.
- **Shipped claims**: witnessed commit (`dos verify` + `(fak <leaf>)` trailer); keep proof artifacts under 5 MiB (`TestRootModuleZipBudget`).

## Kernel Refusal Recovery Details

```bash
dos man wedge <TOKEN> --explain  # summary, category, fix, and references
fak recover <TOKEN>              # dry-run recovery plan (--execute to apply; --list for all)
```

For transient locks (`MERGE_IN_PROGRESS`, `COLLISION_RISK`, `LOCK_BUSY`), run `git restore --staged`, inspect `dos top`, checkpoint with `fak wip checkpoint`, or pivot to a disjoint subtask. For `FILE_ADMISSION` or `POLICY_BLOCK`/`SELF_MODIFY`, use sanctioned Go tools or escalate the bounded path. Verify setup with `python tools/extend_preflight.py` and [`CONTRIBUTING.md`](../CONTRIBUTING.md). File genuine wrong refusals or workflow catch-22s with `fak complain` ([`docs/notes/CONCEPT-AGENT-FRICTION-COMPLAINT-CHANNELS-2026-06-29.md`](notes/CONCEPT-AGENT-FRICTION-COMPLAINT-CHANNELS-2026-06-29.md)).

## Doc Map

| Need | Read |
|---|---|
| CLI reference & install tiers | [`docs/cli-reference.md`](cli-reference.md) · [`GETTING-STARTED.md`](../GETTING-STARTED.md) · [`LEARNING-PATH.md`](../LEARNING-PATH.md) |
| Mac local models & integrations | [`docs/fak/mac-local-models.md`](fak/mac-local-models.md) · [`docs/integrations/`](integrations/) · [`examples/mcp/`](../examples/mcp/) |
| Policy floor & extending kernel | [`POLICY.md`](../POLICY.md) · [`examples/README.md`](../examples/README.md) · [`EXTENDING.md`](../EXTENDING.md) · [`ARCHITECTURE.md`](../ARCHITECTURE.md) |
| SOTA prior art & prose scorer | [`docs/sota/README.md`](sota/README.md) · `fak score negframe --suggest` |
| Feature status, claims, benchmarks | [`docs/supported/features.md`](supported/features.md) · [`CLAIMS.md`](../CLAIMS.md) · [`STATUS.md`](../STATUS.md) · [`BENCHMARK-AUTHORITY.md`](../BENCHMARK-AUTHORITY.md) |
| Full doc map & contributor contract | [`llms.txt`](../llms.txt) · [`CONTRIBUTING.md`](../CONTRIBUTING.md) · [`docs/ROLLBACK.md`](ROLLBACK.md) |
