---
title: "fak vs llama.cpp head-to-head: CPU performance axes"
description: "Measures fak against llama.cpp on CPU across single-stream decode, prefill, batched throughput, and shared-prefix, with an honest parity-vs-gap verdict per axis."
---

# LLAMACPP-HEADTOHEAD-RESULTS — fak vs llama.cpp across every performance axis, measured

> **The honest verdict up front: on the CPU axes with committed raw, fak is a single-stream
> decode peer of llama.cpp (1.12× behind), not a faster one.** The GPU parity figure below
> is not backed by a committed raw artifact, so it does not settle whether a pure-Go kernel
> can match a hand-tuned engine (corrected 2026-12-07: the earlier "decode parity on the RTX
> 4070, the idea is simply false" wording had no committed raw for either side).
>
> - With a reusable CUDA graph, fak reports a decode figure (f32, SmolLM2-135M, WSL+CUDA) on a consumer GPU
>   with no llama.cpp comparison figure: the earlier matched pair is struck (corrected 2026-12-07;
>   no committed raw on either side; see `GPU.md` §3b).
> - This document measures the **CPU** axis on a no-GPU box. Single-stream decode is 1.12×
>   behind, prefill at P=256 with one thread is 12.5× behind (both from committed
>   `comparison.json`). **Batched throughput is not ratio-supported** (no matched batch size,
>   no committed llama.cpp raw; see Axis 3). fak is not shown to be 2× *faster* than
>   llama.cpp on this CPU. The residual is hypothesised to be a **hand-tuned-assembly /
>   GEMM-tiling boundary**, not profiled here.
> - It records the full CPU head-to-head, including two axes the prior model docs never
>   measured against llama.cpp: **batched throughput** (not solidly measured; no committed raw
>   at a matched batch size) and **cross-agent shared-prefix** (a preliminary, settings-dependent
>   probe with no committed raw, flagged below as an OPEN work item, not a conclusion). A direct
>   **turns × agents** harness measures the multi-turn shape against llama.cpp directly instead
>   of inferring it from fak's no-reuse ablation. The realistic sweep targets 10-80 turns and
>   8-20 agents. The first 10-turn/8-agent probe in the committed compare artifact shows fak
>   1.613× ahead (inputs not committed). It also records the one bit-identical optimization this
>   investigation shipped (per-step allocation elimination in the Q8 batched decode).
>
> Model: SmolLM2-135M. Box: 16-core/32-thread Zen5, no GPU. Precision: Q8_0 (apples-to-apples;
> Q4_K_M where noted). llama.cpp = `llama-cpp-python` 0.3.30 CPU wheel (what
> `pip install llama-cpp-python` gives). All fak benchmarks run via WSL on Windows (native exec is WDAC-blocked here).
>
> **Cross-arch companion:** `M3-LLAMACPP-RESULTS.md` reruns the single-stream comparison on Apple M3 Pro
> (arm64) with Qwen2.5-1.5B. Its canonical same-box run has llama.cpp CPU ahead at equal threads
> (corrected 2026-12-07: see that file for the raw-backed figures).
> Reproduce: `internal/model/bench_llamacpp_batched.py`, `bench_llamacpp_shared_prefix.py`,
> `internal/model/bench_llamacpp_turn_agents.py`, `cmd/batchbench`, `cmd/fleetserve`,
> `BenchmarkStepBatchQ`. Committed raw JSON under `experiments/model-baseline/`:
> `comparison.json` (single-stream, both sides) and `batch-decode-q8.json` (fak-only), plus
> `turn-agent-realistic/probe-compare.json`. The llama.cpp batched, shared-prefix and
> turn-agent raw outputs and the probe input JSONs are not committed (corrected 2026-12-07).

## The measured axes

| axis | llama.cpp | fak | verdict |
|---|---|---|---|
| **single-stream decode** (1-thread, Q8_0) | 6.91 ms/tok | 7.75 ms/tok | parity: fak **1.12× behind** (`comparison.json`; memory-bandwidth-bound) |
| **single-stream prefill** (P=256, 1-thread, Q8_0) | 74.7 ms | 931.8 ms | fak **12.5× behind** (`comparison.json`; the earlier 0.337 vs 0.346 ms/tok "parity" has no committed raw, corrected 2026-12-07) |
| **batched decode throughput** (peak, 32-thread) | ~2816 tok/s at B=256, no committed raw | 2916 tok/s at B=960, no committed raw; committed `batch-decode-q8.json` peaks at 862 tok/s (B=512) | UNVERIFIED: no matched batch size, no ratio claimed (corrected 2026-12-07) |
| **cross-agent shared-prefix** (peak agents/s, P=1024 D=32) | withdrawn, no committed raw (see the shared-prefix probe note below) | withdrawn, no committed raw | OPEN: no ratio claimed (see Axis 4) (corrected 2026-12-07: probe values removed from this row) |
| **turns × agents bounded-long baseline** (P=1024 T=40/80 A=8/20 D=32 R=48, reps=1) | 1.59-2.71 agent-turns/s, no committed raw | 0.58-0.87 agent-turns/s, no committed raw | no ratio claimed (corrected 2026-12-07) |

The single-stream decode row matches the committed `comparison.json` (`q8_parity`). The
single-stream prefill row uses the committed P=256 totals from its `rows`. The batched and
shared-prefix rows are **new** measurements that the prior narrative did not check against
llama.cpp, and neither has a committed, matched-batch raw.

## Axis 3 — batched throughput: not ratio-supported (the narrative correction)

`MODEL-BATCHING-RESULTS.md` framed fak's multi-user batched decode (862 tok/s aggregate at
B=512, "44.9× the unbatched f32-serial baseline") as the throughput win for "the vLLM regime
llama.cpp doesn't target," and **never measured llama.cpp's own batched decode.** The fak
side does batch: the committed `experiments/model-baseline/batch-decode-q8.json` peaks at
862.2 tok/s at B=512 (826 at B=256). `bench_llamacpp_batched.py` drives llama.cpp's low-level
multi-sequence batch API (the same continuous-batching path `llama-server`'s parallel slots
use). Its table has no committed raw (the script output is not in `experiments/model-baseline/`),
so it is UNVERIFIED (corrected 2026-12-07):

| B | llama.cpp Q8 agg tok/s (no committed raw) | llama.cpp Q4 agg tok/s (no committed raw) |
|---:|---:|---:|
| 1 | 170 | 233 |
| 8 | 1164 | 1273 |
| 16 | 1754 | — |
| 32 | 2263 | — |
| 256 | 2816 | 2828 (B=128) |

llama.cpp's batched aggregate was measured up to B=256 at ~2816 tok/s (no committed raw). A
B=512 point was not reported, so its true peak is unknown (corrected 2026-12-07). The fak Q8
batched lane is reported at **2916 tok/s** at B=960 under `cmd/batchbench -quant -reps 4
-decode-steps 16` (32 workers), after the allocation, attention, SwiGLU, and Q8 tile dispatch
fixes below. That figure has no committed raw. Because the batch sizes differ and neither side
has a committed raw at a matched batch size, **no parity, lead, or ratio is claimed on this
axis** (corrected 2026-12-07).

## Axis 4 — cross-agent shared-prefix: OPEN WORK ITEM (do not treat as settled)

> **Status: preliminary, settings-dependent — a work item to verify, NOT a settled
> conclusion.** The numbers below come from a *single-config* probe and hinge on
> *non-default* llama.cpp settings with known edge-case constraints. Do not cite this as a
> definitive refutation of the cross-agent-KV-reuse thesis until it is verified robustly
> (multiple configs, larger scale, a real `llama-server` parallel-slot run — not just the
> `llama-cpp-python` low-level wheel — and a check that it is not fragile/version-specific).

The repo's cross-agent-KV-reuse thesis positions "compute a shared prefix once, reuse its KV
across agents" as something fak's kernel-owned KV does that "a per-slot serving engine
structurally cannot." I built fak's explicit path for this — `NewBatchFromPrefix` (prefill
once → `KVCache.Clone` into all C agents → batched decode, proven bit-identical by
`TestBatchFromPrefixMatchesIndependentPrefill`) — expecting a structural win. A probe then
**suggested** llama.cpp may do it too, but only under specific settings:

With `kv_unified=true` (**off by default** — the default partitions `n_ctx` per sequence and
needs C separate prefix prefills) + `llama_memory_seq_cp` (which **asserts `is_full`** on a
partial buffer in this build), one probe reported llama.cpp prefilling the shared prefix once
and sharing it into all C sequences before batched decode (`bench_llamacpp_shared_prefix.py`).
That probe has no committed raw. Its per-C agents/s table is **withdrawn** and not reproduced here, for lack of a committed raw
file on either side (corrected 2026-12-07).

**If** this holds up under the verification above, llama.cpp would get cross-agent prefix
sharing and batched decode at once. Either way, the part that **does** stand: fak's `Clone`
deep-copies, so each agent can independently `Evict` a poisoned span from its own KV, whereas
`seq_cp` shares cells (no copy-on-write here) — a **security/correctness** capability whose
throughput cost versus `seq_cp` is not measured in committed raw (corrected 2026-12-07).

## Axis 5 — direct turns × agents realistic sweep

The missing direct comparison is now executable. `cmd/fleetserve` accepts `-turns` and
`-result`, so fak runs the same shape the llama peer does: shared prefix once, T assistant
decode bursts, and per-agent result-token ingestion between turns. The llama side is
`internal/model/bench_llamacpp_turn_agents.py`, using `kv_unified=true` +
`llama_memory_seq_cp` and the low-level multi-sequence batch API. `tools/fak_llama_turn_agent_compare.py`
folds the two raw JSONs.

The old P=256/T=1-2 smoke grid is now treated as wiring-only evidence. A realistic agent run
is more like 10-80 turns across 8-20 live agents, but an 80-turn run cannot keep fat
per-turn result blobs in an 8k semantic sequence. The benchmark therefore uses two canonical
profiles and one cheap probe:

| profile | P | T grid | agents | D | R | reps | max per-agent ctx | purpose |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `probe` | 1024 | 10 | 8 | 32 | 64 | 1 | 1920 | quick validation cell, not canonical |
| `interactive` | 2048 | 10,20 | 8,12,16,20 | 64 | 256 | 3 | 8192 | active agents with fat tool/result context |
| `long` | 1024 | 40,80 | 8,12,16,20 | 32 | 48 | 3 | 7376 | long agents with compacted/rolled context |
| `bounded-long` | 1024 | 40,80 | 8,20 | 32 | 48 | 1 | 7376 | endpoint baseline when the full long grid is too slow |
| `mac-longer` | 2048 | 80,120 | 8,12,16,20 | 32 | 16 | 1 | 7792 | longer native-node probe for the Mac payload |

The per-agent context column is the semantic sequence length. The llama peer uses one unified
KV arena, so the total KV allocation also scales with agent count; that is storage geometry,
not a claim that a single agent sees more than the listed context.

Reproduce from repo root:

```bash
python tools/run_turn_agent_realistic_sweep.py --profile probe
python tools/run_turn_agent_realistic_sweep.py --profile bounded-long
python tools/run_turn_agent_realistic_sweep.py --profile interactive
python tools/run_turn_agent_realistic_sweep.py --profile long
```

`--profile all` runs both canonical grids. Use `--dry-run` first to print the exact commands
and context estimates without spending the run time.

`bounded-long` skips the no-reuse ablation (`fleetserve -ablation=false`) because the endpoint
baseline only needs fak reuse vs llama.cpp, and the no-reuse path makes the long/high-agent
cells several-hour runs on this host. FAK was run under WSL for this baseline; Windows-native
long cells repeatedly terminated without JSON after several minutes, matching the repo's
standing guidance to use WSL for fak model benchmarks on this workstation.

The compare artifact treats llama.cpp as the tuned reference, not as a naive/no-reuse arm.
`tools/fak_llama_turn_agent_compare.py` keeps `fak_reuse_speedup_vs_noreuse` only as an
internal ablation field and writes `fak_current_vs_tuned_reference` as the headline ratio.
If we want to discuss our own future tuning headroom, pass an explicit
`--candidate-tuning-mult <x>`; the generated `fak_projected_vs_tuned_reference` field is a
projection until a measured tuned FAK artifact replaces it.

Bounded long-context endpoint result (no committed raw for these cells; no ratio is claimed,
corrected 2026-12-07):

| T | agents | fak agent-turns/s | llama.cpp agent-turns/s | fak / llama |
|---:|---:|---:|---:|---:|
| 40 | 8 | 0.663 | 1.920 | not claimed |
| 40 | 20 | 0.874 | 2.713 | not claimed |
| 80 | 8 | 0.581 | 1.650 | not claimed |
| 80 | 20 | 0.643 | 1.587 | not claimed |

Earlier realistic probe result (`experiments/model-baseline/turn-agent-realistic/probe-compare.json`;
the input JSONs are not committed):

| T | agents | fak agent-turns/s | llama.cpp agent-turns/s | fak / llama | fak reuse vs no-reuse |
|---:|---:|---:|---:|---:|---:|
| 10 | 8 | 4.367 | 2.707 | 1.613× | 1.371× |

The earlier 1.242 / 5.677 / 0.219× row, and its claim that fak reuse was slower than no-reuse,
had no committed artifact and conflicts with `probe-compare.json`, so both are withdrawn
(corrected 2026-12-07). The committed artifact shows fak's reuse path at 1.371× the no-reuse
throughput at T=10/A=8. The bounded-long table has no committed raw and is not used for a
ratio.

## What shipped: bit-identical allocation elimination in Q8 batched decode

The first performance lever this investigation could pull **without** forfeiting the bit-identity
trust property: `BenchmarkStepBatchQ -benchmem` showed each Q8 batched decode step allocated
**34 MB at B=32 / 133 MB at B=128** (≈13k allocs) — the per-step allocation/GC the batching doc
named as a measured gap-to-roofline component. Every projection output and intermediate panel
is a fixed `[B, width]` shape each step, so they are now reused via `qGemm8Into` (the
buffer-writing form of the GEMM) + a per-`BatchSession` `batchDecodeBuf`:

Two controlled, same-box A/B measurements (the change isolated, nothing else varied). These
numbers are the author's measurements; neither arm has a committed raw file in the tree
(corrected 2026-12-07):

| measurement | before (allocating) | after (buffer reuse) | delta |
|---|---:|---:|---:|
| `BenchmarkStepBatchQ` alloc, B=32 | 33.9 MB/step | **0.94 MB/step** | **−32.9 MB/step** |
| `BenchmarkStepBatchQ` alloc, B=128 | 132.9 MB/step | **0.97 MB/step** | **−131.9 MB/step** |
| `BenchmarkStepBatchQ` time, B=128 | 234.7 ms | 208.2 ms | −26.5 ms |
| `batchbench` Q8 aggregate peak (B=512) | 1132 tok/s | **1247 tok/s** | **+115 tok/s** |

It is **bit-identical** (a found-and-fixed bug en route: `attnDecodeBatch` accumulated into
`attnOut` via `saxpy` without zeroing — correct with a fresh buffer, wrong with a reused one;
now zeroed before accumulation, which is bit-identical to the old fresh-make behaviour). The
full `internal/model` suite passes uncached, including the Q8 gate
(`TestBatchedDecodeQMatchesF32`) and every f32 bit-identity rung. The throughput gain is modest
(**+115 tok/s**, author's measurement) because decode is hypothesised to be **memory-bandwidth-bound**
(streaming Q8 weights) — GC was only part of the gap; the *allocation* reduction itself (33.9 to 0.94 and 132.9 to 0.97 MB/step)
is the larger structural win (GC-pause tail latency, memory footprint, sustained throughput under
pressure). The prior `MODEL-BATCHING-RESULTS.md` peak of 862 tok/s was measured under heavier
fleet load, so the honest attribution of this change is the same-box 1132→1247 tok/s, not
862→1247. The committed `batch-decode-q8.json` shows 862.2 tok/s at B=512 on that prior run.

Follow-on decode work then moved the batched Q8 peak from 1247 tok/s to **2916 tok/s** (no
committed raw): cached Q8 tensor pointers, grouped Q/K/V and gate/up GEMM dispatch through
B=1024, fused GQA attention score/value helpers, AVX-512/AVX2 fdot/saxpy helpers, parallel
SwiGLU, and a Q8-only fast SwiGLU path that still clears `TestBatchedDecodeQMatchesF32`.
`cmd/batchbench` now sweeps the discovered high-throughput region by default
(`...768,896,960,1024`) so the parity point is visible without hand-picking B.

## Why 2× is not reachable, and what would (and wouldn't) help

- **The residual is hypothesised to be a hand-tuned-assembly boundary** (not profiled here).
  llama.cpp's GGML int8 GEMM is register-blocked, FMA-fused, micro-optimized assembly. fak's
  tile kernel is pure Go-assembly that *deliberately avoids FMA* to stay bit-identical to a
  scalar reference. Matching GGML's MAC/ns is the suspected gap on the compute-bound (large-B /
  prefill) phases.
- **FMA** would plausibly buy ~1.3× on the GEMM phase (an estimate, no committed raw), but (a)
  it forfeits the bit-identity property, and (b) per the AVX-512≈AVX2 finding, **does not help the
  memory-bandwidth-bound decode** much — it helps compute-bound prefill, which
  `MODEL-BASELINE-RESULTS.md` ACT5 already drove to parity.
- **Q4** would halve decode's streamed bytes in principle, but no fak Q4 measurement is
  committed, so no Q4 parity is claimed (corrected 2026-12-07).
- **No measured axis in committed raw shows pure-Go fak 2× faster than GGML llama.cpp.** The
  largest fak-ahead ratio in committed raw is 1.613× (4.367 vs 2.707 agent-turns/s, one
  turn-agent probe at P=1024 T=10 A=8; `probe-compare.json`; inputs not committed). fak's
  defensible edge is not established as speed. It is the kernel-owned KV's *provable per-agent*
  security operations (`Evict`/`Clone` with bit-exact, policy-driven semantics) — a correctness
  property llama.cpp's shared/LRU KV does not offer, whose throughput cost is not measured in
  committed raw (corrected 2026-12-07).

## Bottom line

- **Single-stream:** decode 1.12× behind (7.75 vs 6.91 ms/tok, 1 thread); prefill at P=256 with
  one thread 931.8 vs 74.7 ms (fak 12.5× behind). Both figures are from the committed
  `comparison.json`. The earlier "parity (1.03×)" prefill claim is withdrawn.
- **Batched:** not ratio-supported. The 2916 tok/s (B=960) and ~2816 tok/s (B=256) figures have no
  matched-batch committed raw (Axis 3).
- **Cross-agent shared-prefix:** an OPEN work item. A preliminary probe suggested llama.cpp's
  `kv_unified`+`seq_cp` may do prefix-once + batched decode too, but it depends on non-default
  settings, has no committed raw, and is not yet verified robustly (Axis 4).
- **Direct turns × agents:** the bounded-long endpoint numbers have no committed raw and no ratio
  is claimed. The only committed turn-agent probe (T=10, A=8) shows fak at 1.613× llama.cpp
  (inputs not committed). No speed win or loss is established on this axis (corrected 2026-12-07).
- **Shipped:** `NewBatchFromPrefix` (bit-identical cross-agent prefix-clone) + per-step
  allocation elimination in the Q8 batched decode (34–133 MB/step → <1 MB per step (33.9 and 132.9 MB/step before at B=32 and B=128),
  +115 tok/s batched throughput by the author's measurement, every rung still green).
- **Corrected:** the prior-doc implication that *batching* is a fak performance win over
  llama.cpp is not supported by committed raw; the batched comparison at matched batch size is
  unverified. The parallel *cross-agent KV reuse* question is left OPEN (preliminary probe,
  settings-dependent; verify before concluding). fak's real differentiator is provable per-agent
  KV security, a correctness axis, not a speed one.
