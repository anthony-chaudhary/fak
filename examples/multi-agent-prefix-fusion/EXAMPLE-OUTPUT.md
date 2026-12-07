# Example output

Captured with:

```bash
go run ./examples/multi-agent-prefix-fusion
```

Exit status 0. The run is in-process and offline (no GPU, API key, or network).
Token counts and the coalescing line are deterministic; `wall_ms` varies with the
host and between runs, so read the timings as one sample, not a benchmark.

```text
fak multi-agent prefix-fusion demo [SW-VERIFIED] (agents=5, turns=10, prefix=256, suffix=32)

arm                     prefill_tok    total_tok    elim_frac    wall_ms  max|diff|
fak_prefix_fusion              1856        21600       91.41%   7176.941          0
warm_per_agent_kv              2880        21600       86.67%   6859.901          0
naive_stateless               21600        21600        0.00%  10780.306          0

coalescing: leaders=1 followers=4 (bit-identical=true)
prefill token savings: 1.55x vs warm per-agent KV, 11.64x vs naive stateless
published 50x5 fleet ref (experiments/session/headline-qwen-50x5.json): 19 min vs 78 min warm KV (4.11x), 60.35x vs naive
```

How to read it: `max|diff|` is the largest logit difference against a fresh
full-prefill oracle; `0` means bit-identical. `coalescing: leaders=1 followers=4`
means one agent prefilled the shared prefix and four adopted its KV.
