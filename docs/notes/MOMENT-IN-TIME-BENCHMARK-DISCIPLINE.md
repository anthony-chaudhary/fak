# Moment-in-Time Benchmark Discipline

Benchmark results are point-in-time empirical receipts bound to a specific binary revision, hardware/driver state, backend regime, and workload configuration—never static architectural guarantees.

## 1. Receipt Grounding & Regime Disclosure

- Every performance claim must cite the run date, runtime revision, and machine-readable receipt path.
- Always disclose the active execution regime (backend engine, precision/KV format, concurrency, and whether any acceleration path is disabled or in fallback mode).
- Specify engineering targets as absolute physical floors (latency ceilings, throughput floors, bandwidth utilization), never as relative speedup ratios over a degraded baseline.

## 2. Same-Path Quality Evaluation

Quality checks (perplexity, greedy-token identity, downstream evaluations, and determinism) **must** execute on the exact timed serving codepath—same engine, kernel dispatch flags, KV format, sampler, and request path. A speed gain measured on an optimized path paired with a quality check run on a separate reference or fallback path proves nothing about the served path and is rejected.

## 3. 11-Line Decode Budget Decomposition

Before proposing or landing a decode optimization, decompose the per-regime step budget into its 11 named cost lines and assign the proposal to explicit target line(s):

1. Weight bytes / dequant bandwidth (dense + active routed experts + LM head)
2. KV-cache read/write/append traffic
3. Attention score/softmax/value accumulation
4. FFN / MoE gate-up-down compute & routing
5. Norms, RoPE, residual & activation elementwise ops
6. Output projection & sampling / grammar mask / token draw
7. Host scheduling, batch assembly & token/IPC bookkeeping
8. Kernel launch, graph replay & stream synchronization overhead
9. Inter-device / EP / TP collective communication
10. Host-device staging, copy & memory-management overhead
11. Lifecycle control (draft/speculative verify, preemption, KV eviction/restore)

**Dependency-graph caveat:** Timeline lines can overlap across host/device streams or compute/copy engines, and kernel fusion often *moves* work between lines rather than eliminating it. Always measure end-to-end wall ms/token on the critical path alongside line deltas.

## 4. Composition Table for Stacked Levers

Never sum isolated projected gains across independent experiments. Record stacked optimizations in an explicit composition table carrying:

1. Per-lever measured gain and confidence interval on the shared baseline
2. Target decode-budget line(s)
3. Expected cross-lever interactions (e.g., quantization changes speculative acceptance length; a faster verifier shifts optimal draft length)
4. Stacked validity gates
5. The smallest confirming end-to-end measurement
