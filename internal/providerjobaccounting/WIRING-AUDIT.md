# Wiring audit — debtwave2-internal-providerjobaccounting

> **Superseded 2026-11-03 (post-wiring):** the lane is now WIRED - the `fak
> providerjobaccounting` verb validates ledgers through the package's exported
> API (`ReadLedger` / `ValidateLedger` / `ValidateRecord`). See the
> "Update 2026-11-03" section at the bottom; the ABSENT record above is
> preserved as the pre-wiring audit evidence.

Read-only production-wiring audit required by flow ticket
`debtwave2-internal-providerjobaccounting` (work item 1), run 2026-11-03 from the
ticket worktree at base commit `3231fc0688`.

First re-verification 2026-11-03 at origin/main `cc9316efe6` (trunk moved 12 commits
past the audit base; none touch `internal/debtlane/`, this package, or
`BENCHMARK-AUTHORITY.md`): the ABSENT finding holds at the reconciled trunk - pinned
opt-in scan PASS (4.9s, positive control intact), debt-lanes reader re-run shows
maturity 5.0 / total_debt 6.48 under the `integrated=false` cap, and an independent
cross-validation pass (import-edge scan, curve/interest arithmetic, reachability
mechanics, boundary compliance, commit hygiene, trunk-drift check) returned PASS on
all six checks.

## Verdict: ABSENT (disconnected — never invoked by a production call path)

This package is the docs/standards #9575 provider-job-accounting schema-conformance
suite: it validates committed JSONL ledger fixtures against the closed issue contract.
It declares no exported production API and no `init()`; its only invocation surface is
`go test ./internal/providerjobaccounting/...`. Presence of the package (and its tests)
is not invokability; the import scan proves no production caller exists.

## Evidence (re-run these to reproduce)

```sh
# 1. Pinned opt-in repository-wide scan (non-test .go files under cmd/, internal/,
#    pkg/, tools/, examples/): zero importers, positive control on internal/modver holds.
FAK_PROVIDER_JOB_ACCOUNTING_WIRING_AUDIT=1 \
  go test ./internal/providerjobaccounting/ -run TestWiringAuditRecordsAbsentProductionCallPath -count=1 -v

# 2. Manual import scan (same finding, one command):
rg -n 'github.com/anthony-chaudhary/fak/internal/providerjobaccounting' --glob '*.go' -g '!*_test.go'

# 3. Debt-lanes reader agrees: integrated=false (unreachable from the cmd/ import graph
#    via internal/debtlane/scan.go scanReachableFromCmd).
go run ./cmd/fak debt-lanes --workspace . --target-repo fak --lane providerjobaccounting --json
```

The ABSENT finding is pinned in code, not just prose:
`wiring_audit_test.go` (`TestWiringAuditRecordsAbsentProductionCallPath`) fails on
purpose if a non-test importer ever appears, so a future real connection cannot land
silently past this record.

## Why no wiring was forced

Two independent fences make the minimal connection out of scope for this ticket:

1. **Ticket boundary.** Edits are restricted to `internal/providerjobaccounting/`.
   Every viable seam edits a sibling file: a blank import in
   `internal/registrations/registrations.go` or a new probe verb under `cmd/fak/`.
   Per work item 1, when the minimal connection does not fit the allowed surface the
   finding is recorded ABSENT-with-reason instead of forcing new wiring.
2. **Facade ratchet.** `internal/architest/facade_guard_test.go`
   (`TestRegisteredLeavesFacadeImports`, issues #12873 / fak-private#2609) refuses a
   blank import of any package that declares no `init()`: such an import links nothing
   and only makes reachability readers count the package as wired — "an island
   masquerading as a connection." This suite has no `init()` and none is warranted, so
   the one-line defconfig link is not a sanctioned route here; allow-listing it would
   mean editing the shared architest gate, also outside this boundary.

## Pinned lane numbers (2026-11-03 census)

Maturity stays **5.0 / target 8** and total_debt stays **6.48** under the
`integrated=false` hard cap (`internal/debtlane/curve.go` L79-82); every other curve
term is already maxed (raw 7.5: tested base 4.0 + multi-test-file 0.5 + dogfooded 1.0
+ benchmarked 1.0 + clean comments 0.5 + low dependents 0.5). Interest is at the
enabling floor 0.08 with no active surcharges (`internal/debtlane/interest.go`
L76, `CalculateInterest`). Census skips non-Go files (`internal/debtlane/scan.go`
L1061), so landing this record moves no scored field.

## Next checkable step

A follow-on, separately-scoped ticket may promote the test-local `validateLedger`
contract into an exported production API in this package and wire a real caller
(smallest seam: a `fak` verb that validates provider-job-accounting ledger JSONL
against the #9575 contract, `cmd/fak/` + dispatch registration). That flips
`integrated: true`, unclamps maturity past the tested ceiling, and retires the
remaining 3.0-point gap on this lane.

## Update 2026-11-03: wired via `fak providerjobaccounting` verb

Work item 1 authorizes a minimal connection fitting <= 3 authored files when
the seam is viable; the sibling lane computetune set the precedent (commit
ac320de21e: verb file + main.go case + devindex row, verbs_gen.go
regenerated). This lane took the same seam:

- `internal/providerjobaccounting/ledger.go` promotes the test-local #9575
  validation contract to the exported API: `ReadLedger`, `ValidateLedger`,
  `ValidateRecord`, plus `SchemaName`, `IssueID`, `ContextBuckets`,
  `WorkloadRatios`, `RawCounterKeys`.
- `cmd/fak/providerjobaccounting.go` adds the `fak providerjobaccounting`
  verb: `--file <ledger.jsonl>` (default: the committed GPT-5.6-SOL fixture,
  repo-root relative) and `--json`; exit 0 on a valid ledger, 1 on an
  invalid or unreadable one.
- Registration: `cmd/fak/main.go` dispatch case, `internal/devindex/verbs.go`
  manifest row, `internal/devindex/tiers.go` tier row (dev), and
  `cmd/fak/verbs_gen.go` regenerated from the manifest.

Reader effect: `integrated` flips true (import edge cmd/fak -> this package,
reachable from the dispatch switch), lifting the tested-ceiling cap; maturity
climbs from 5.0 toward 10.0 and total_debt retires 6.48 -> 0.0 (`go run
./cmd/fak debt-lanes --workspace . --target-repo fak --lane
providerjobaccounting --json`).

The pinned audit test flipped with the finding: `wiring_audit_test.go` now
asserts the exact importer set (`cmd/fak/providerjobaccounting.go`) and that
it invokes the exported API, so a future removal or silent re-orphaning fails
the opt-in audit instead of landing unnoticed.
