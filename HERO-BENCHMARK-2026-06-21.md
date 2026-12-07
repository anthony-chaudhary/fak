# fak — Hero Benchmark Comparison (v2; baselines corrected 2026-12-07)

## Audit correction (2026-12-07)

- **Fleet 19.0 min vs 78 min 'tuned SOTA' (4.1× less work), 'the same reuse discipline SGLang, vLLM, and OpenAI prompt caching ship'** → BACKED_CONFOUNDED → the 78.3-min arm is fak's own kernel in warm-KV mode; no SGLang or vLLM run exists. Corrected: fused 19.0 min vs fak's own per-agent arm 78.3 min. Evidence: `experiments/session/headline-qwen-50x5.json`.
- **'The 4.1× isolates cross-agent reuse, not kernel speed'** → CONTRADICTED → the gap combines prefill reuse (25,920 → 17,728 prefill tokens, 1,818,954 → 686,756 ms) with batched decode (2,878,394 ms serial vs 452,093 ms batched). Evidence: same JSON, `arm_B_per_agent_kv` and `arm_C_fak_fused`.
- **Single-stream prefill 'about 0.12× vs llama.cpp CPU, apples-to-apples' (1.5B 0.101–0.15×, 7B 0.123×); decode ladder 0.39× to 0.53×** → CONTRADICTED → at equal 12 threads, Qwen2.5-1.5B Q8_0 prefill is 240.4 vs 412.5 tok/s (0.58×) and decode 38.1 vs 52.4 tok/s (0.73×); no 7B CPU llama run is committed. Evidence: `experiments/model-ladder/qwen25-1.5b-q8-cpu-parity-m3pro.json`.
- **Single-stream decode Qwen2.5-7B Q8: fak 8.7 tok/s vs llama.cpp Metal 17.3 tok/s (0.50×), 'fastest single-stream decode on this box'** → UNBACKED → llama.cpp Metal 17.6 tok/s is an inline run with no committed raw output, fak is CPU-only (device confound), and 'fastest' is struck. Evidence: `experiments/model-ladder/modelbench-qwen25-7b-q8.json`.
- **'Against a Metal GPU: 0.083× (7B prefill)... collapses toward the 0.10–0.12× CPU-vs-CPU figure'** → UNBACKED → fak CPU-only 16.1 tok/s vs llama.cpp Metal 192.9 tok/s (different devices; llama raw not committed); the CPU-equivalent collapse is struck because no 7B CPU llama run exists.
- **Qwen3.6-27B prefill (AMD Vulkan): fak 14.86–31.34 tok/s vs llama.cpp Vulkan 5.20–9.95 tok/s, 1.88–3.15×, bolded as a win** → BACKED_CONFOUNDED → fak arm is CPU-only and llama arm is GPU; across P16–P1024 llama is 5.2–14.6 tok/s and the ratio is 1.88–3.25×; not a kernel-to-kernel win. Evidence: `experiments/qwen36/qwen36-perf-gate-amd-20260619.json`.
- **SGLang RadixAttention 'Parity': fak hits 86.7% (= 100% of optimal)** → UNBACKED → no SGLang run; 86.7% is fak's own 30-request agents workload (FCFS 62.1%); 'parity' is struck. Evidence: `experiments/radixattention/radixbench-qwen2.5-1.5b-q8-agents-fresh-20260619.json`.
- **RadixAttention live prefill speedup 6.95× listed as a SOTA-baseline win** → BACKED_CONFOUNDED → the baseline is fak's own no-reuse full prefill (85,602.706 ms vs 12,314.752 ms with reuse); not a SOTA system. Evidence: same JSON.
- **Marginal value over a tuned warm per-agent cache (B vs C): 2.4–2.7× on top of an already-warm cache** → UNBACKED → STRUCK: no committed SmolLM2 T=8/16 artifact; the sibling sweep cells were retracted in `BENCHMARK-AUTHORITY.md` F1. Row removed from the leaderboard.
- **'Every row is against the best already-shipped SOTA, not a naive strawman'** → CONTRADICTED → only the three llama.cpp rows are measured comparisons against a named system; the fleet and KV-reuse rows compare with fak's own arms, FCFS scheduling, or literature bands. Each llama.cpp row carries a device, thread, or quantization confound.
- **x86 Zen5 per-token raw-compute slope 'reaches parity (1.03×)'** → BACKED_CONFOUNDED → 16-core Zen5, SmolLM2-135M Q8, single-thread per-token prefill slope 0.346 vs 0.337 ms/token, llama-cpp-python 0.3.30 CPU wheel; not measured on arm64 or at 1.5B–7B. Evidence: `docs/benchmarks/LLAMACPP-HEADTOHEAD-RESULTS.md`.
- **llama.cpp reaches 72B (CPU) / ~32B (Metal); Qwen3-30B-A3B runs at 50 tok/s on llama.cpp** → UNBACKED → STRUCK: no committed measurement on this box; the only citation is the scorecard that cites this doc.
- **Lineage: fak app_version 0.30.0; headline artifacts at commits 2bbda6f / 92896a4 / 34c74f4** → UNBACKED → the three commits do not resolve in the fak or fak-private clones; artifacts carry app_version 0.24.0 (radixbench, 7B modelbench) and 0.31.0 (CPU parity refresh, commit 374776a, which does resolve).

**Date:** 2026-06-21 · **Status:** ✅ v2 shipped · **Authority:** every number here traces to
[`BENCHMARK-AUTHORITY.md`](BENCHMARK-AUTHORITY.md) (commit + JSON artifact).

> **Generated, not hand-maintained.** This file is rebuilt from
> [`tools/hero_benchmark.data.json`](tools/hero_benchmark.data.json) by
> [`tools/hero_benchmark_gen.py`](tools/hero_benchmark_gen.py). Edit the data file and rerun the
> generator when a benchmark changes — do not hand-edit this doc or the two SVGs.

> **The frontier-lab move, done honestly.** When a frontier lab ships a model it leads with one
> headline number, a hero chart against its stated baselines, and a table of benchmarks with
> its own number **bolded where it wins** — each cell the **absolute measured score** (e.g.
> "77.2%"), the competitor's score beside it, *not* a "5× better than a weak baseline" claim —
> and the good ones also show the benchmarks they *lose*
> (Opus 4.5 led SWE-bench / Terminal-Bench / ARC-AGI-2 but trailed Gemini 3 Pro on GPQA and
> Humanity's Last Exam). This is that comparison for `fak` — with the same honesty: we bold where we
> win and we show, un-bolded, the two benchmarks where we lose.

---

## What this benchmark actually measures (read this first)

`fak` is **not a frontier model** and **not a faster model server**. So the hero number is *not* a
SWE-bench resolve rate and *not* raw tokens/sec — comparing it on those would be the dishonest
apples-to-oranges con. `fak` is an **agent-serving kernel**, and the axis it is built to win is
**agent-fleet serving efficiency**: how much of a multi-agent, multi-turn workload's *shared* prefill
work it can do **once** instead of every turn, for every agent.

The named serving systems — SGLang, vLLM, llama.cpp — are the reference points. Corrected 2026-12-07:
only the llama.cpp rows were measured on this box; SGLang and vLLM were not run. The fleet baseline is
`fak`'s **own** per-agent warm-KV arm on `fak`'s own kernel (both arms, kernel held constant). The
19.0 vs 78.3 minute gap mixes prefill-token reuse with batched decode, so it is not reuse alone; the
next section spells that out.

---

## The headline

![Hero: fak does the fleet's shared work once, not every turn](visuals/53-hero-benchmark-comparison.svg)

> On a realistic **50-turn × 5-agent** run (Apple M3 Pro, Qwen2.5-1.5B Q8), `fak` serves the fleet in **19.0 minutes** with its fused arm. Its own per-agent warm-KV arm (same kernel, serial decode, both arms live) needs **78.3 minutes** on the identical forward pass. No SGLang, vLLM, or OpenAI prompt-cache run was measured on this box (corrected 2026-12-07: the baseline is fak's own arm, not a named SOTA system). The gap combines prefill-token reuse (25,920 → 17,728 tokens) with batched decode (2,878 s serial vs 452 s batched), so it is not reuse alone (corrected 2026-12-07). Every comparison here is against fak's own arms or a literature band, as stated per row.

Both arms run the **identical Q8 forward pass** and emit **bit-identical tokens** (`TestBatchedDecodeMatchesSerial`, `TestBatchFromPrefixMatchesIndependentPrefill`) — so the gap is **not a numerics shortcut**. *(Commit `2bbda6f` does not resolve in the checked clones as of 2026-12-07; artifact `headline-qwen-50x5.json` is in-tree.)*

```mermaid
---
config:
  theme: base
---
xychart-beta
    title "Total time to serve the 50×5 fleet (minutes — lower is better)"
    x-axis ["fak warm-KV (own arm)", "fak fused"]
    y-axis "Minutes" 0 --> 200
    bar [78, 19]
```

---

## What the 19.0 vs 78.3 min gap is measured against (and its ceiling)

The **78.3-minute arm is `fak`'s own Q8 forward pass** run in a per-agent warm-KV serving discipline — **not a measured competitor process**. No SGLang, vLLM, or OpenAI prompt-cache run exists for this workload (corrected 2026-12-07). Both arms run end-to-end live on one shared kernel: their decode wall-clocks are byte-identical (2,878,394 ms) and the no-reuse arm's decode is *defined* as the warm arm's live decode, so the kernel is **held constant** across arms. The fused arm's decode is 452,093 ms, so **the gap includes batched decode, not only prefill reuse** (prefill is 1,818,954 ms for the warm arm vs 686,756 ms for the fused arm). `fak`'s single-stream kernel is itself **unoptimized** (on the Qwen2.5-1.5B CPU parity run at equal 12 threads, decode is 38.1 tok/s vs llama.cpp 52.4 tok/s; see the not-leading section), and the baseline holds that *same slow kernel* constant. The result is a comparison against fak's own per-agent serving discipline, not against a SOTA implementation. A uniform kernel speedup would shrink the absolute minutes of **both** arms; whether the ratio survives one is untested here (`WHY-REUSE-WINS-2026-06-21.md` §4 is a private companion, not published).

**Its ceiling, and the next step.** The 78.3 / 19.0 min gap blends a measured prefill-token reduction (25,920 → 17,728 tokens, 1.46×) with batched decode (2,878 s serial vs 452 s batched). The shared-prefix component alone is bounded by the agent count (about 5×: the warm arm prefills the shared prefix once **per agent**, `fak` once **for the fleet**), but that bound covers only the shared-prefill slice, not the end-to-end ratio. Separately, `radixbench` shows live prefill at 6.95× of a 7.50× token ceiling on Qwen2.5-1.5B, measured against fak's own no-reuse prefill (85.6 s to 12.3 s on the 30-request workload), not a SOTA system. The arm64 register-blocked GEMM tile ([tracked](https://github.com/anthony-chaudhary/fak/issues)) is **currently unshipped**.

---

## The chart: fleet serving time against stated baselines

The 78.3-minute bar above is **fak's own per-agent warm-KV arm**. The three systems below are cited as literature reference points for the same discipline; **none was run on this box** (corrected 2026-12-07). `fak` adds the one reuse a per-agent cache **structurally cannot take** (in fak's own accounting): **cross-agent prefix fusion** — one copy of the shared system-prompt + tool-schema prefix serves the whole fleet, instead of one copy per agent.

| # | Stated baseline | What it ships (the floor) | Where `fak` sits |
|---|---|---|---|
| **1** | **SGLang (RadixAttention)** | Per-request radix prefix cache; published **50–99%** hit-rate band (literature, other workloads) | **Not measured against SGLang.** `fak` hits **86.7%** on its own 30-request agents workload (FCFS 62.1%, 100% of its computed optimum); the SGLang band is not re-run here (corrected 2026-12-07: 'parity' struck) |
| **2** | **vLLM (Automatic Prefix Caching)** | Automatic per-agent prefix reuse from the front (literature reference; not run here) | fak's fused arm serves the fleet in **19.0 min vs 78.3 min** for fak's own per-agent warm-KV arm; **no vLLM run was made** (corrected 2026-12-07: 'SOTA win' struck) |
| **3** | **llama.cpp (raw throughput)** | Single-stream decode on Metal: **17.6 tok/s** for Qwen2.5-7B Q8 (inline run; raw output not committed) | `fak` decodes the same 7B at **8.7 tok/s on CPU only** (device differs; not like-for-like, corrected 2026-12-07). Single chat → llama.cpp; the fleet number above is against fak's own arm |

**Read:** #1 and #2 were not run on this box, so no measured win over them is claimed; the 78-min floor is
`fak`'s own warm-KV arm. #3 is the only measured llama.cpp comparison, and `fak` trails there on CPU-only runs.

---

## Benchmark leaderboard (stated baselines)

![Benchmark leaderboard: fak's number bolded where it beats the stated baseline](visuals/54-hero-benchmark-leaderboard.svg)

Six rows, each `fak` against a stated baseline. The **absolute measured number leads**; the multiplier is a parenthetical reference (model-card style). **`fak`'s number is bolded only where its row beats the stated baseline**; rows 4 and 6 trail and row 5 is device-confounded. The SGLang and vLLM rows were struck: neither system was run on this box (corrected 2026-12-07). No row is a measured win over a named SOTA system run here.

| # | Benchmark | Regime | Stated baseline | `fak` result | Lead? |
|---|---|---|---|---:|:---:|
| 1 | **50-turn × 5-agent fleet serving time  (front-page headline)** | agent fleet | fak's own per-agent warm KV arm: 78.3 min (not a SOTA run) | **19.0 min (fused arm)** | ✅ |
| 2 | **KV-cache hit rate  (FCFS → cache-aware)** | kv reuse | fak FCFS scheduling: 62.1% (SGLang 50–99% band is literature, not run) | **86.7% (100% of own computed optimum)** | ✅ |
| 3 | **RadixAttention live prefill speedup  (Qwen2.5-1.5B)** | kv reuse | fak no-reuse full prefill: 85.6 s (30 requests) | **6.95× (12.3 s with reuse; 93% of the 7.50× token ceiling)** | ✅ |
| 4 | Single-stream decode  (Qwen2.5-7B Q8) | single stream | **llama.cpp Metal b9707: 17.6 tok/s (inline run; raw not committed)** | 8.7 tok/s  (CPU only; device differs) | — |
| 5 | Qwen3.6-27B prefill (AMD Vulkan) | single stream | **llama.cpp Vulkan (GPU): 5.2–14.6 tok/s across P16–P1024** | 14.9–31.3 tok/s (CPU only; 1.88–3.25× across lengths; arms differ) | — |
| 6 | Single-stream prefill  (Qwen2.5-1.5B Q8_0, CPU, 12 threads) | single stream | **llama.cpp CPU 541bf3762 (build 8200): 412.5 tok/s at prompt 256** | 240.4 tok/s (0.58× of llama.cpp CPU, prompt 256) | — |

> **Only the llama.cpp rows (4–6) are measured comparisons against a named system run on this box, and each carries a device, thread, or quantization confound. The fleet and KV-reuse rows compare fak with its own arms or with literature bands** (corrected 2026-12-07: the earlier 'every row is against the best already-shipped SOTA' claim is struck). A bolded number means fak beats the stated baseline on that row.

---

## Where `fak` does **not** lead (the honest fence)

The same way Opus 4.5's announcement showed GPQA and Humanity's Last Exam where it trailed Gemini 3 Pro, here is where `fak` trails the llama.cpp comparisons, stated plainly, not buried:

- **Single-stream decode:** on Qwen2.5-7B Q8, `fak` CPU-only decodes **8.7 tok/s** vs llama.cpp Metal's **17.6 tok/s** (different devices; raw llama output not committed; corrected 2026-12-07 from 17.3). On the Qwen2.5-1.5B CPU parity run at equal 12 threads, `fak` decodes **38.1 tok/s** vs llama.cpp **52.4 tok/s** (0.73×); with each engine at its best thread count, 38.1 vs 68.7 tok/s (0.55×). The earlier 0.39×–0.53× ladder used mismatched threads and precision and is struck. No 7B CPU llama run is committed.
- **Single-stream prefill on Apple M3 Pro:** at equal 12 threads on Qwen2.5-1.5B Q8_0, `fak` prefill is **240.4 tok/s** vs llama.cpp **412.5 tok/s** at prompt 256 (0.58×). Corrected 2026-12-07: the earlier ~0.10–0.15× and 0.12× figures used mismatched threads and precision, and the 7B CPU ratio is unmeasured. `fak` trails due to a missing register-blocked int8 GEMM tile ([tracked](https://github.com/anthony-chaudhary/fak/issues)). On x86 Zen5, a single-thread per-token prefill slope on SmolLM2-135M Q8 is **0.346 ms/token** for fak vs **0.337 ms/token** for llama.cpp (1.03×, llama-cpp-python 0.3.30 CPU wheel; not measured on arm64 or at 1.5B–7B). **Against a Metal GPU (different devices, not apples-to-apples):** `fak` CPU-only reaches 16.1 tok/s vs llama.cpp b9707 Metal 192.9 tok/s at 7B prompt 256 (raw llama output not committed); the CPU-equivalent collapse is struck because no 7B CPU llama run exists. **On AMD Vulkan (Qwen3.6-27B),** `fak` CPU prefill is **1.88–3.25×** llama.cpp Vulkan (GPU) across P16–P1024; the arms differ in device and quantization path, so this is not a kernel-to-kernel win (row 6).
- **Model-size ceiling on this box:** `fak`'s faithful ceiling is **7B** on 36 GB (GGUF dequant-to-f32 OOMs above; two arch families fail at load — [tracked](https://github.com/anthony-chaudhary/fak/issues)). Sparse activation (MoE) is the lever, and `fak` doesn't load it yet. (Corrected 2026-12-07: the llama.cpp 72B / 32B ceiling and the 50 tok/s Qwen3-30B-A3B figure have no committed measurement on this box; struck.)

**The synthesis:** *one chat → use llama.cpp (the measured single-stream rows); an agent fleet → the fleet numbers are fak against its own arms, not against SOTA systems.* Never cross-compare the single-stream and fleet rows.

---

## Lineage

| field | value |
|---|---|
| **UTC** | 2026-06-21 |
| **machine** | `node-macos-a` — Apple M3 Pro (6P+6E, 36 GB unified, ~150 GB/s), arm64, macOS 26.5 |
| **fak** | app_version per artifact (0.24.0 radixbench and 7B modelbench; 0.31.0 CPU parity refresh 374776a); headline commits `2bbda6f` / `92896a4` / `34c74f4` do not resolve in the checked clones (corrected 2026-12-07: commit provenance unverified) |
| **SOTA ref** | llama.cpp `b9707` (Metal reference row only); llama.cpp `541bf3762` (build 8200) for the CPU parity rows; SGLang RadixAttention (arXiv:2312.07104) literature band; vLLM Automatic Prefix Caching (not run) |
| **harnesses** | `cmd/{modelbench,radixbench,sessionbench,fleetbench}` (fak) · `llama-bench` (llama.cpp) |
| **bit-exactness** | `TestBatchedDecodeMatchesSerial`, `TestBatchFromPrefixMatchesIndependentPrefill`, `internal/radixkv` split-reuse == recompute (max\|Δ\|=0) |

> **Regime rules (per [BENCHMARK-GOVERNANCE.md](BENCHMARK-GOVERNANCE.md)):** the deterministic metrics (token speedup, hit rate, cell counts) are hardware-independent and reproduce the committed JSON bit-for-bit; only the live wall-clocks are single-box and authoritative as *within-run ratios*.

---

## Traceability — every hero number to its source

| Benchmark | `fak` | Commit | Artifact / doc |
|---|---|---|---|
| 50-turn × 5-agent fleet serving time  (front-page headline) | 19.0 min (fused arm) | `2bbda6f` (does not resolve in the checked clones) | experiments/session/headline-qwen-50x5.json |
| KV-cache hit rate  (FCFS → cache-aware) | 86.7% (100% of own computed optimum) | `92896a4` (does not resolve in the checked clones) | experiments/radixattention/radixbench-qwen2.5-1.5b-q8-agents-fresh-20260619.json |
| RadixAttention live prefill speedup  (Qwen2.5-1.5B) | 6.95× (12.3 s with reuse; 93% of the 7.50× token ceiling) | `92896a4` (does not resolve in the checked clones) | experiments/radixattention/radixbench-qwen2.5-1.5b-q8-agents-fresh-20260619.json |
| Single-stream decode  (Qwen2.5-7B Q8) | 8.7 tok/s  (CPU only; device differs) | `34c74f4` (does not resolve in the checked clones) | experiments/model-ladder/modelbench-qwen25-7b-q8.json |
| Qwen3.6-27B prefill (AMD Vulkan) | 14.9–31.3 tok/s (CPU only; 1.88–3.25× across lengths; arms differ) | `c98eddff` | experiments/qwen36/qwen36-perf-gate-amd-20260619.json · docs/benchmarks/QWEN36-AMD-VULKAN-RESULTS.md |
| Single-stream prefill  (Qwen2.5-1.5B Q8_0, CPU, 12 threads) | 240.4 tok/s (0.58× of llama.cpp CPU, prompt 256) | `374776a` | experiments/model-ladder/qwen25-1.5b-q8-cpu-parity-m3pro.json · fak/MODEL-LADDER-VS-SOTA-2026-06-21.md (private companion, not published) |

---

## Reproduce

```bash
# Headline (the hero number): 50-turn × 5-agent serving time on Qwen2.5-1.5B Q8
FAK_WORKERS=6 go -C fak run ./cmd/sessionbench -hf <qwen2.5-1.5b-hf> -prefix 2048 -turns 50 -agents 5 -decode 32 -result 64

# Prefix-cache reuse (RadixAttention hit rate + live speedup vs the 7.50× ceiling)
go -C fak run ./cmd/radixbench -dir internal/model/.cache/qwen2.5-1.5b -quant

# The honest fence: single-stream fak vs llama.cpp on the same Q8 weights
go -C fak run ./cmd/modelbench -hf <qwen2.5-7b-hf> -lean -decode-reps 6 -prefill-reps 3
llama-bench -m <qwen2.5-7b-q8_0.gguf> -ngl 99 -t 6 -p 256 -n 64
```

---

## See also

- `WHY-REUSE-WINS-2026-06-21.md` (private companion — not published) — the **why** behind this hero: reuse is a *different class* of optimization (work-elimination, not work-acceleration) — exact, training-free, and composes on top of every per-token trick. Argues it and fences where it's overstated.
- `MODEL-LADDER-VS-SOTA-2026-06-21.md` (private companion — not published) — the full two-regime ladder (single-stream **and** multi-agent value stack) this hero distills.
- [`fak/BENCHMARK-AUTHORITY.md`](BENCHMARK-AUTHORITY.md) — single source of truth for every committed number.
- [`RADIXATTENTION-RESULTS.md`](docs/benchmarks/RADIXATTENTION-RESULTS.md) — SGLang RadixAttention hit-rate method (no parity claimed).
- [`docs/explainers/sota-optimizations.md`](docs/explainers/sota-optimizations.md) — the 10 tuned-SOTA optimizations `fak` sits on top of.
