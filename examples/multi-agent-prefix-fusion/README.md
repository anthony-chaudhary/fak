# Multi-Agent Prefix Fusion Demo & H2H Benchmark

Turnkey runnable example demonstrating `fak`'s cross-agent cold-prefix fusion (`internal/radixkv.PrefixFlightGroup`) combined with multi-turn radix KV reuse (`internal/radixkv.Tree`), alongside a matched OpenAI-compatible HTTP head-to-head harness for comparing `fak serve`, SGLang, and vLLM.


## Start here

Read `main.go` first: it is the small core that wires the prefix-fusion flight group and the radix tree. Everything below the 1-command run is the optional H2H harness.

## Runtime and determinism

- Runtime: the 1-command run completes in seconds on a warm Go cache; the live H2H benchmark takes longer and is opt-in.
- Determinism: the synthetic workload is seeded, so a re-run of the offline demo is repeatable and byte-identical.

## 1-Command Run

Offline in-process witness (zero GPU, API key, or network required):

```bash
go run ./examples/multi-agent-prefix-fusion
```

Machine-readable receipt and correctness gate:

```bash
go run ./examples/multi-agent-prefix-fusion -check -json
```

Run the unit and mock-endpoint h2h tests:

```bash
go test -count=1 ./examples/multi-agent-prefix-fusion/...
```

## Live H2H Benchmark vs SGLang / vLLM

Pass any combination of live `/v1/chat/completions` endpoints to drive the exact same concurrent `N`-agent x `T`-turn shared-prefix workload across engines:

```bash
go run ./examples/multi-agent-prefix-fusion \
  -agents 5 -turns 10 -model your-model \
  -fak-url http://127.0.0.1:8080/v1/chat/completions \
  -sglang-url http://127.0.0.1:30000/v1/chat/completions \
  -vllm-url http://127.0.0.1:8000/v1/chat/completions \
  -json
```

## What It Measures and Honest Scope

- **Cross-agent prefix fusion (`fak_prefix_fusion`)**: All `N` concurrent cold agents coalesce on turn 1 (`1` leader prefills `prefix + suffix`; `N - 1` followers adopt the cloned prefix KV and prefill only their divergent suffix), then reuse their warm chains on turns `2..T`. Every turn's output logits are verified **bit-identical** (`max|Δ| = 0`) to a fresh full-prefill oracle.
- **Warm per-agent KV baseline (`warm_per_agent_kv`)**: Models independent per-agent warm KV caches (prefills `prefix` once per agent, `N x prefix + N x T x suffix`).
- **Naive stateless (`naive_stateless`)**: Re-prefills full accumulated history every turn (context only, not the competitive baseline).
- **Provenance**: In-process synthetic-model counts and timings are `[SW-VERIFIED]` Go receipts, not GPU throughput evidence. The published `50 x 5` fleet speedup (`19 min` vs `78 min` warm per-agent KV = `4.11x`, `60.35x` vs naive stateless) lives in [`experiments/session/headline-qwen-50x5.json`](../../experiments/session/headline-qwen-50x5.json); see [`docs/notes/IN-BATCH-PREFIX-FUSION-MEASUREMENT-2026-10-04.md`](../../docs/notes/IN-BATCH-PREFIX-FUSION-MEASUREMENT-2026-10-04.md) for the chunked/hybrid integration boundary.
