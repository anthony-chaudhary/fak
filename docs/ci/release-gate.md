# Release gate: what a public release is gated on

Status: decided 2026-12-01. Applies to `fak release dispatch --execute --wait`
(`release-cadence.yml`).

## Decision

A public release is tagged only when the **release gate** job set in
`ci-fast.yml` is green on the exact cut commit. Nothing else blocks a tag.

| Job (ci-fast, `intent=release`) | Protects users from |
|---|---|
| `build-vet-fast` | a tree that does not build or vet on linux/amd64; a broken tier graph; a broken checksum verifier |
| `release-platform-build` (5 legs) | a shipped platform that does not compile through `scripts/build.sh` (linux/amd64, linux/arm64, darwin/amd64, windows/amd64 with CGO off; darwin/arm64 with cgo on macOS, as `release-artifacts.yml` ships it) |
| `release-smoke` | a binary that builds but does not start: `fak version` carries `VERSION`, `fak backends` lists `cpu-ref` |
| `release-core-tests` | a regression in the packages behind the first commands a user runs (list: `.github/ci-release-core-packages.txt`) |
| `release-gate` | the verdict: red unless every job above is `success`; seals `ci-fast-release-gate-<run>-<attempt>` (`fak.ci-release-gate.v1`) |

`tools/release_tag.py` admits a release dispatch only on that artifact
(`verified: true`, exact sha, trunk ref, run id/attempt, the fixed
`required_jobs` list) plus an unchanged `ci-fast.yml` blob between the run head
and the tested commit.

## What is advisory for a release

- The full `go test ./...` shards and buckets (`go-test-shard`) and their
  aggregate verdict `build-vet-test-fast`. On a release dispatch they still run
  and still upload provenance, but carry job-level
  `continue-on-error: needs.candidate.outputs.ci_class == 'release'`, so they
  cannot turn the run red. `release_tag.py` reports the full-suite provenance
  under `advisory` and never refuses on it.
- `ci.yml` (coverage, `gates-a..d` doc/claim/scorecard hygiene, `-race`,
  head snapshot). It is trunk hygiene. No release reads it.

On push and pull-request runs nothing changes: the full suite is the fast trunk
gate, exactly as before.

## Rationale

- **The gate must answer one question: does the shipped thing work?** Build on
  every shipped platform, vet, start the binary, and test the code a user hits
  first. That is what a broken release costs a user.
- **Whole-repo tests are mostly about the repo, not the binary.** Most of the
  ~860 internal packages are fleet, bench, doc, ratchet and live-tree tooling.
  Their tests catch drift that matters to maintainers, and they break for
  reasons unrelated to what ships. The v0.62.0 cut needed about 20 unrelated
  test repairs before ci-fast went green. That is a trunk-hygiene cost, paid in
  release latency.
- **Hygiene still gets enforced.** Push/PR ci-fast keeps the full suite as the
  trunk gate; a red there is fixed on trunk, not on the release path.
- **Smaller gate, faster signal.** The gate set is a few minutes of wall time,
  so a queued or slow runner pool delays a release by minutes, not hours.

## Making the cut robust

- **Release notes vs managedocs.** Versioned notes
  (`docs/releases/vX.Y.Z.md`) quote historical commit subjects verbatim and are
  immutable once cut, so `internal/managedocs` skips them in the retained
  occurrence audit. Hand-added exact-line allowlist entries for old notes were
  removed. Other `docs/releases/*` files stay scanned.
- **Slow or queued CI.** `release_tag.py` waits on deadlines, not poll counts:
  up to 20 min for the dispatched run to appear (`--appear-timeout`,
  `FAK_RELEASE_CI_APPEAR_TIMEOUT`) and up to 150 min for it to finish
  (`--ci-wait-timeout`, `FAK_RELEASE_CI_WAIT_TIMEOUT`). Transient `gh` errors
  are retried. A deadline ends in a typed `PENDING` refusal with a recovery
  hint, never an exception. `release-cadence.yml`'s job timeout covers the
  worst case.
- **Upload race.** The tag push starts the upload workflows before
  `release_publish.py` creates the release page. Two fixes:
  - `release_publish.py` waits for the remote tag, retries transient `gh`
    failures, treats a release that exists after a failed create as success,
    and never raises; the cadence publish step retries it.
  - The shared upload action (`.github/actions/release-upload`, input
    `wait-seconds`, default 900 s so it fits the 30 min upload jobs) and the
    `checksums` release-page wait in `release-artifacts.yml` (30 min) wait for
    the page instead of 2 min, so uploads succeed regardless of publish timing.
    The action never creates the release itself (wrong notes, early Latest).
  - If publish fails anyway: `python tools/release_publish.py --version X
    --execute`, then re-run the failed upload jobs.

## `ci.yml`: keep as advisory, not deleted, not merged

- It is the only home of coverage merge, `gates-a..d`, the `-race` matrix and
  the head snapshot build. Deleting it would delete those checks.
- About 25 tests and the README badge pin it by name. Deleting it is a
  cross-repo churn that buys nothing for releases.
- Merging its gates into ci-fast would re-grow ci-fast into the slow, brittle
  gate this decision removes from the release path.
- Action taken: its header states it is advisory; release tooling gates only on
  ci-fast's release gate. Its long-standing red is a trunk-hygiene backlog item,
  not a release blocker.

## Changing the gate

- Add a package to the core list only if its tests are fast, hermetic (no
  network, GPU or live tree) and guard code a release user runs.
- Adding a job to the gate means adding it to `release-gate.needs`, the
  sealed `required_jobs`, and `RELEASE_GATE_REQUIRED_JOBS` in
  `tools/release_tag.py`; the workflow test keeps them equal.
