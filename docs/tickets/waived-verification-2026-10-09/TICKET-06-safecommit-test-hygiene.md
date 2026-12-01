# TICKET-06: safecommit real-git tests red after waived test-hygiene commits

## Current state

Covered commits: 365456b1e23 safecommit skipped-ref warnings; 1422aebebfd real-Git noncommit refs; 1ac2b1f42a7 canonical Go check declarations; 8c7b45c4dda, 230ad541ddb sessionctl; 94565f4dfb0 stepobs; 9705aa98a85 agent; cb2abedb667 model shape checks; eeaf26cd83d ctxmmu bulk clearing; 86d6dfdf87d cached scorecard owner lookups; b57f7aea858 pinned CUDA mirror images; 513e7f8a821 docs.

Green at `24033b4080f`: sessionctl, stepobs, ctxmmu, envconfiglint, tools.

Red in `internal/safecommit`:

- `TestPeerWIPAttributionBounded/real-git`: "fixture fast-import: exit status 1".
- `TestPeerWIPLiteralFilterPreservesRealGitOwnership`: context deadline exceeded.

Out of scope: `internal/agent` `TestReadEngineCompanionSymlinkLaunderingGuard` fails because this Windows host refuses symlink creation. That is a host-environment gap dating from 2026-10-02, not caused by this group.

## Working spine

1. Rerun `internal/safecommit` alone with `-count=3` to separate a load flake from a regression.
2. If it is a regression, bisect from 61d65787a5d and fix with fail-before/pass-after tests.
3. Record before/after numbers for the two perf commits.
4. Confirm the pinned CUDA image digests resolve.

## Witness

`go test -count=3 ./internal/safecommit/` exit 0, plus benchmark numbers.

## Witness evidence (current trunk)

- Trunk head `d44188f15f0`: `go test ./internal/safecommit/ -count=3 -v -timeout 40m` exit 0 in 565.9s, `ok ... 565.896s`, zero `--- FAIL`. Log kept outside the repo.
- Root cause of the earlier reds was the fixture git-spawn context deadline (fixed by the `fixtureCtx` hunks in `internal/safecommit/peerwip_test.go` and `peerwip_noncommit_git_test.go`, already on origin/main via 73682ea67b). No further safecommit code change was needed.

## Perf deltas (before/after, same host)

- `94565f4dfb0` (stepobs, test-only): `go test ./internal/stepobs/ -run TestSnapshotLatency -count=1 -v`. Parent test file via `-overlay`: package 0.033s. HEAD: package 0.037s. Each test 0.00s both sides. No production code changed, so no runtime delta is expected; the numbers are within noise.
- `86d6dfdf87d` (tools scorecard cache): `python -X utf8 tools/code_slop_scorecard_test.py`. Parent (105/105 passed): 4.11s wall. HEAD (118/118 passed, includes the new cache-bound regression): 3.89s wall. Wall-clock measured while the safecommit witness was loading the host, so treat as indicative only.

## Pinned CUDA digests

- `nvcr.io/nvidia/cuda:12.6.2-devel-ubuntu22.04@sha256:1c253f72...7298` and `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860...7e97` both resolve: `docker manifest inspect` exit 0 for each (`b57f7aea858`).

## Done condition

- [x] safecommit green, or root-caused with an issue filed. (Green at `d44188f15f0`, `-count=3` exit 0.)
- [x] Perf deltas recorded. (See Perf deltas above.)
