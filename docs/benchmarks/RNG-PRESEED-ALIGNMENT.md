# RNG Preseed Alignment for Synthetic Benchmark Prompts

This note specifies the RNG preseed alignment contract for synthetic random-corpus prompt generation in head-to-head benchmarks against vLLM and SGLang.

## Why draw order matters

When comparing two serving engines or load generators on synthetic random prompts under the same `--seed`, prompt lengths (ISL/OSL) and token-window offsets must match byte-for-byte. If one generator draws sequence lengths lazily per turn while another pre-generates all lengths upfront, the RNG streams diverge after the first request even when both use the same PRNG algorithm and seed.

## Preseed draw order contract

For random-corpus workloads using range-ratio sequence distributions:

1. **Preseed sequence lengths first:** Pre-generate all `N` pairs of `(ISL, OSL)` upfront from the seeded PRNG stream before generating any prompt text.
2. **Preseed token offsets from the same stream:** Immediately after sequence-length preseed, draw `N` token-selection offsets from `[0, vocab_size)` using the same PRNG stream state.
3. **Initialize prefix pools after offset draws:** Build any shared prefix pool *after* the offset draws complete so prefix-token draws land at the exact stream position after the offsets.
4. **Match PRNG algorithm by baseline style:**
   - **vLLM style:** PCG64 (`numpy.random.default_rng` equivalent).
   - **SGLang style:** MT19937 (`numpy.random` equivalent).

## Boundary & status

- This document records the cross-engine RNG draw-order alignment contract for `cmd/loadgen` benchmark comparisons.
- No `cmd/loadgen` code changes are included in this documentation leaf; `TestPreseedAlignment` in `cmd/loadgen` is tracked separately from `docs/benchmarks/`.
