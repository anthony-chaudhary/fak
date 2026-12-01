# ci-fast blocker handoffs

These are brittle or low-value tests found while getting public `ci-fast` on `main`
green after v0.62.0. Each entry was hardened just enough to stop flaking trunk.
Deciding whether to delete or demote a test belongs to the test-prune lane, not to
the lane that hardened it.

## 2026-12-01 triage (post v0.62.0)

- `internal/compute` `TestDiskInfoReportsCallerAvailableBytes` (red in run 46617344916).
  - It compares live `statfs` free space on a shared runner.
  - The bd6c15f8c0 bracket still demanded exact equality when the two endpoint readings
    matched, so a transient change that reverted between the reads still failed.
  - Hardened: retry until the value lands inside the `Bavail` bracket. The final attempt
    allows a small slack, capped below the root-reserve gap, so reporting `Bfree`
    still fails.
  - Prune candidate: the assertion depends on host disk churn. A pure unit test of the
    `Bavail*Bsize` arithmetic would carry the same meaning.
- `internal/gateway` `TestObservationRequestsProgressMerge` (red in run 46607374453).
  - The touch check allowed only a 1 ms margin against an HTTP round trip.
  - Hardened: the first tick is aged 50 ms, and the touch must strictly lower the age.
    The failure message also printed a pointer; it now prints the value.
- `internal/model` `TestQwen35SplitDeviceBand*` (red in run 46686922315,
  "K layer 7 max abs diff 0.0043 > 2e-05").
  - The failure is deterministic on runners without AVX-512: `FAK_QKERNEL=avx2`
    reproduces the exact CI diff locally.
  - The plain non-split batched prefill of the same 8-layer fixture drifts identically,
    so the split route is not at fault. The cause is the AVX2 lanes=8 tile GEMM reducing
    in a different order than the decode GEMV.
  - Hardened: on AVX2 only, the test pins the legacy GEMM, which is bit-identical to
    decode (`qwen35_split_device_band_amd64_test.go`).
  - The cleanup also restored SDOT to force-on (+1) instead of its prior value, which
    leaked state to later tests. It is fixed here. About 60 sibling tests share the
    pattern and are left for prune or a model-lane sweep.
  - Pre-existing, not CI-relevant: under `FAK_QKERNEL=scalar` the hybrid Q4K prefill
    parity tests miss the 1e-5 K tolerance by about 1e-6.
- `internal/ggufload` heap corruption, `fatal error: found pointer to free object`
  (seen once, run 46627010059).
  - NOT fixed: this is a real memory-safety signal, not a brittle test.
  - Candidate writers: raw-address unsafe code over Go memory in
    `inkling2loop_ram_tier_linux.go` (madvise/mlock), `inkling2loop_upload_readahead.go`,
    and `inkling2loop_expert_lru.go`. Any of the 44 `t.Parallel` tests in the binary
    could also be the writer.
  - `inkling2loop_kv_dtype_test.go` also mutates the package global
    `inkling2KVHalfRequested` without synchronization.
  - Next step: `-gcflags=all=-d=checkptr` plus `GOGC=1` stress on that package.

## Non-product reds (other owners)

- Scheduled `Publish source docs`: the `pagescheck freshness` check reports
  `docs/launch/positioning-brief.md` due for its 90-day review. Earlier failures were
  SEO scores below 94.0. This is docs content, not code.
- Scheduled `blockers-feed`: the workflow requires a `blocked` label that the repo
  lacks. This is workflow config (owned by the ci-release-scope lane).
