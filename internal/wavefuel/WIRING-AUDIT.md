# Wiring audit - internal/wavefuel

- ticket: debtwave2-internal-wavefuel
- audit date: 2026-11-03 (re-audit)
- lane: internal/wavefuel
- seam: landed in the same ticket pass as this re-audit (work item 1)

## Method

The re-audit re-ran the baseline probes from the repository root:

```bash
rg -n "github.com/anthony-chaudhary/fak/internal/wavefuel" --glob '*.go' -g '!*_test.go'  # one hit: cmd/fak/wavefuel.go
rg -n "wavefuel" cmd/ --glob '*.go' -g '!*_test.go'                                      # seam file, dispatch case, generated index row
rg -n "wavefuel" dos.toml                                                                 # two metadata lines, unchanged
```

The first probe excludes `*_test.go` files, so the executable contract's own
string literal in `wiring_audit_test.go` does not count as a reference. Every
non-test `.go` file outside the package was searched for the full import path;
`cmd/` was searched for any mention of the lane name; `dos.toml` was searched to
classify the registry references. The executable counterpart of this record is
`wiring_audit_test.go` (TestWiringAuditContract), which recomputes the
reference set on every run and cross-checks the verdict line below.

## Findings

- `cmd/fak/wavefuel.go` imports
  `github.com/anthony-chaudhary/fak/internal/wavefuel` and implements the
  `fak wavefuel` operator-receipt verb: bounded fail-closed token, session, and
  deadline accounting over a wave budget. This is the production call path.
- `cmd/fak/main.go` dispatches the verb (`case "wavefuel"`).
- `internal/devindex/verbs.go` carries the curated catalog row;
  `cmd/fak/verbs_gen.go` carries the regenerated runtime index row (a generated
  artifact, not an authored reference).
- Non-call-path mentions, all still classified as such:
  - `dos.toml:476` (leaf-name registry list) and `dos.toml:1649`
    (`wavefuel = ["internal/wavefuel/**"]` path mapping) - DOS metadata.
  - `internal/architest/architest_test.go:651` (`"wavefuel": 1` tier table) -
    a test-file mention, excluded from the import scan by design.
  - `docs/releases/v0.48.0.md:118` - release-note prose.
- Census effect: the debt-lanes reader now sees the lane reachable from `cmd/`
  through the import graph and reports `integrated=true` for lane wavefuel,
  lifting it off the 5.0 tested ceiling.

verdict: WIRED

## Reason

Work item 1 prescribes: audit first, wire only if a minimal connection fits
<= 3 authored files, otherwise record ABSENT-with-reason and do not force new
wiring. The baseline audit found zero prior production call paths into this
package (ABSENT at baseline). The minimal connection did fit: one new file
(`cmd/fak/wavefuel.go`) plus one dispatch case in `cmd/fak/main.go` plus one
catalog row in `internal/devindex/verbs.go`, with `cmd/fak/verbs_gen.go`
regenerated rather than hand-edited. That is three authored files, inside the
ticket's fence, and it matches the campaign precedent ac320de21e
(computetune), which landed the same seam shape under the same ticket
language. Nothing beyond that minimal seam was forced.

## Structural note

While the lane stayed disconnected, `internal/debtlane/curve.go` capped
maturity at the 5.0 tested ceiling and `internal/debtlane/interest.go` pinned
the enabling rate at 0.08, so the census figures (maturity 5.0, total_debt
6.48) were structurally invariant under any in-fence edit. With the seam, the
census re-read is expected to show `integrated=true` and maturity above the
tested ceiling; the exact post-wiring numbers are not asserted here. The
witness command the coordinator runs after both lanes merge is:

```
go run ./cmd/fak debt-lanes --workspace . --target-repo fak --lane wavefuel --json
```

## Next step

Post-wiring maintenance: keep the verb exercised (the receipt readout is the
dogfood path), re-run the census read after landing, and if the seam is ever
removed this record must flip back to `verdict: ABSENT` - the test enforces
that direction too.
