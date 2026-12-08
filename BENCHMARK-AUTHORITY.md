# BENCHMARK AUTHORITY — Single Source of Truth

**Audience:** evaluators deciding which current `fak` result is applicable, what tuned alternative it was measured against, and how to inspect or reproduce its evidence.

## README hardware freshness contract

The front page is intentionally limited to one latest row each for Mac, AMD, and NVIDIA.
`docs/benchmarks/hardware-latest.json` is the compact consistency authority for those three
rows: its `as_of`, exact row text, observed date, and indexed receipt path must match
`README.md`. A publisher that adds or supersedes a platform receipt must update both files in
the same change. History and envelope-specific results remain on the benchmark index pages.
The standard CI and `make scorecard-ratchet` gates run the real freshness audit, so receipt
publication cannot leave the front page silently stale.
`tools/hero_sweep.data.json`, `visuals/61-hero-benchmark-sweep.{svg,png}`, and `README.md` are
likewise bound to `hardware-latest.json` by `hero_sweep_sync` in `tools/readme_freshness_audit.py`:
when a new material record (`>= 5%` or fence flip) beats a hero panel, run `fak readme record`
(which invokes `python tools/hero_sweep_gen.py` to regenerate both the `.svg` and 2× `.png` stamped with `fak-svg-sha256`).

## Current Qwen performance

- [Qwen performance index](docs/benchmarks/QWEN-PERFORMANCE-INDEX.md) — the canonical cross-hardware route for accepted highlights, receipts, result classes, and remaining gaps.

## Evaluator route: result first, method second

These are **scoped results**, not a universal speedup claim. Match your workload and hardware before quoting one; use the tuned baseline as the headline comparison.

| Evaluation question | Current scoped result | Tuned baseline and scope | Evidence route |
|---|---|---|---|
| **What is the public multi-agent reuse headline?** | **4.1× vs tuned** for a 50-turn × 5-agent Qwen2.5-1.5B Q8 session; the same run is 60.3× vs naive stateless serving. | Tuned per-agent KV is the decision-grade baseline; naive stateless is context, not the headline alternative. | Inspect `headline-qwen-50x5.json` in the [primary-number table](#quick-reference-primary-numbers), then follow its detailed row and reproduce route. |
| **Is the native CPU forward faster than llama.cpp CPU?** | **No:** decode is **0.55–0.73×** and prefill@256 is **0.58×** on the recorded M3 Pro run. | llama.cpp CPU `-ngl 0`, build 8200; 0.55× compares each engine's best thread setting, while 0.73× uses an equal 12-thread budget. | Inspect `model-ladder/qwen25-1.5b-q8-cpu-parity-m3pro.json` and the canonical first row below. |
| **What does prefix reuse achieve on the model ladder?** | RadixAttention reports **4.58× → 6.95×** live speedup for SmolLM2-135M through Qwen2.5-1.5B Q8. | Fresh recompute on the same four-model ladder; this is a prefix-reuse result, not an end-to-end universal serving result. | Inspect `radixbench-*-agents-fresh-20260619.json`, then use the sheet's RadixAttention detail and reproduce command. |

**Default choice:** start with the **tuned-baseline 4.1× multi-agent row** when evaluating the public reuse headline. Choose the CPU-parity or prefix-reuse row only when that narrower workload matches your question.

**Next action — verify one applicable row:** open its named committed artifact, confirm that its model, hardware, workload, and tuned baseline match your case, then run that row's linked reproduce command before quoting the result.

**Route context:**

- **Mode:** the rows above cover different benchmark modes—multi-agent session accounting, native CPU forward parity, and prefix-reuse prefill. A result applies only to its named mode and artifact configuration.
- **Generation:** this is the current authority across generation horizons; [the horizon view](docs/generation-benchmark-authority-view.md) separates `gen/now` from next and future evidence.
- **Lifecycle:** this is a living evidence sheet. A newer committed artifact or an entry under [Tombstoned/Outdated Claims](#tombstonedoutdated-claims) supersedes an older number.
- **Support boundary:** committed artifacts and reproduce commands support the scoped observations. They do not imply an unmeasured model, backend, hardware, concurrency level, or production SLO; grade any broader claim with the [net-true-value standard](docs/standards/net-true-value.md).

For benchmark governance, contribution rules, and historical rationale, use the methodology routes below; they do not replace the scoped result table.

> **Why this exists.** This repo contains many benchmark results across different axes (raw throughput, reuse efficiency, session value-add, etc.). This document is the **authoritative index** of all committed benchmark claims, with traceability to source commits and artifact files. **Any number claimed elsewhere must trace back to an entry here.**

> **📋 Process:** See **[BENCHMARK-GOVERNANCE.md](BENCHMARK-GOVERNANCE.md)** for the DOS-centric process that creates, verifies, and publishes these claims. This file is the *what* (the numbers); Governance is the *how* (the discipline).

> **🗂 Sheet directory:** [docs/benchmarks/README.md](docs/benchmarks/README.md) is the navigation index of every per-run sheet under `docs/benchmarks/` — results, runbooks, and pending/gated plans, grouped by theme. A number on a sheet is authoritative only once it has a row here.

> **🏆 Presentation layer:** **[HERO-BENCHMARK-2026-06-21.md](HERO-BENCHMARK-2026-06-21.md)** is the frontier-lab-style *hero comparison* (v1) built **from** this authority — headline number, top-3 SOTA chart, top-10 leaderboard with fak bolded where it wins (and the two single-stream losses shown plainly). It claims no new numbers; every figure traces to a row below.

> **🧭 Horizon view:** [docs/generation-benchmark-authority-view.md](docs/generation-benchmark-authority-view.md) is the generation-aware *view* over the rows below — it slices each number by horizon, witness type, and promotion relevance so a reader can tell whether a row proves **current value** (entitled horizon `gen/now`: captured, reproducible, baseline named, provenance-labeled) or **future potential** (everything else, cited only with the fence the row already states). It claims no new numbers and adds no provenance vocabulary. A `gen/future` row is not a weaker row — spec-decode's bit-exact ceiling outwitnesses many wall-clock ratios — and a current-value row may record a **loss**. Design memo (issue #1669); not a gate.

> **🧠 The *why*:** `WHY-REUSE-WINS-2026-06-21.md` (not published) (v1) argues — and stress-tests — *why* these reuse numbers matter more than the headline alone: reuse is a **different class** of optimization (work-elimination on the `N` axis, not work-acceleration on the `κ` axis), so it's **exact, training-free, and composes multiplicatively** on top of every per-token trick. Follows the v2 SOTA-only framing — leads with the absolute competitive number (**19.0 min vs 78 min = 4.1× less work**, the earlier marginal figure is STRUCK (corrected 2026-12-07: no current artifact supports it)), shows **no naive-loop numbers**, and centers cross-agent reuse as the layer that is `fak`'s. No new numbers; fences where the "works across everything / no fine-tuning" framing is overstated (and where addressable reuse, [#228](https://github.com/anthony-chaudhary/fak/issues/228), widens it).

**Last updated:** 2026-11-27
**Status:** Living document — update when new model results ship

> **🔁 Provenance vs. public reproducibility (read before you `git show` a commit below).**
> The **Commit** column records the *private-lineage* result commit each number first shipped in.
> Those short-SHAs predate the public **v0.30.0** squash (`1029e37`) and **do not resolve in a
> public clone** — treat them as provenance, not as a public reproduce handle. What an outsider
> actually re-runs in this repo is the committed **artifact** (the JSON / `.md` under
> `experiments/…` and `docs/benchmarks/…`, all tracked here) plus the **Reproduce** command. The
> artifact + command are the verifiable anchor; the SHA is lineage. (A few historical paths below
> dropped their old monorepo `fak/` subdir prefix — the real tracked path is `experiments/…` /
> `docs/benchmarks/…`. Limitation shown plainly rather than left for you to trip on.)

---

## Quick Reference: Primary Numbers

| Claim | Number | Model | Baseline | Commit | Artifact |
|---|---|---|---|---|---|
| **fak CPU Q8 single-stream vs llama.cpp CPU (M3 Pro)** — CANONICAL | **decode 0.55–0.73× (fak 38.1; llama 68.7 @−t6 → 52.4 @−t12) · prefill@256 0.58× (240.4 vs 412.5)** | Qwen2.5-1.5B Q8, M3 Pro (uncontended) | llama.cpp CPU −ngl 0, build 8200 (`541bf3762`) | _this commit_ | `model-ladder/qwen25-1.5b-q8-cpu-parity-m3pro.json` ← **single source; read, don't hardcode** — 2026-06-23 refresh (HEAD `374776a`, fak 0.31.0). Conservative fence = decode **0.55×** (each engine at its best thread config); equal 12-thread budget = 0.73×. The prior inline `0.58×/0.45× (71.9/547)` cited a non-existent commit and mixed a llama −t6 decode with an older-build prefill — reconciled in `docs/notes/MAC-BENCH-REFRESH-2026-06-23.md` |
| **RadixAttention live speedup (model ladder)** | **4.58× → 6.95×** (one Apple M3 Pro run; the live ratio is hardware-dependent: the same 135M workload measured 3009 → 1157 ms on Windows x86_64; corrected 2026-12-07: upward trend is single-box) | SmolLM2-135M → Qwen2.5-1.5B Q8 | Full re-prefill | `92896a4` | `radixbench-*-agents-fresh-20260619.json` |
| RadixAttention token speedup | 7.50× | all four models (Q8) | Token count | `92896a4` | Same (`prefill_token_speedup`) |
| RadixAttention hit rate | 86.7% (FCFS 62.1% → cache-aware) | all four models (Q8) | Cache hits | `92896a4` | Same (100% of optimal) |
| **Speculative decode — bit-exact + deterministic verify-pass token count (not wall-clock)** ([#402](https://github.com/anthony-chaudhary/fak/issues/402), epic [#529](https://github.com/anthony-chaudhary/fak/issues/529)) | **E(K=4) = 1.00 (full-reject) → 5.00 (full-accept ceiling = K+1) committed tokens per target forward; closed-form E(K=4) reaches 2 at acceptance a≈0.52 (E(0.53)=2.04) and 3 at a≈0.74; lossless=true (speculative output token-identical to plain greedy)** | Synthetic CPU target+draft pair (PreNorm), draft K=4, no GPU | Plain greedy decode (E = 1 real token / target forward) | _this commit_ | `experiments/spec-decode/spec-decode-effective-e-20260625.json`. **DETERMINISTIC verify-pass token count** — E = real tokens committed per target forward, the closed-form `polymodel.EffectiveTokensPerVerify(K, a)` evaluated at the **MEASURED** acceptance `a` (real-draft a=1.00 → E=5.00; adversarial a=0.00 → E=1.00 with 96 bit-exact `KVCache.Evict` rollbacks). **NOT wall-clock tokens/sec**: there is no GPU here, so no on-hardware tokens/sec speedup is claimed (corrected 2026-12-07: no artifact backed the earlier on-hardware headline; a measured number needs the [#535](https://github.com/anthony-chaudhary/fak/issues/535) bench harness on a GPU). The 2026-06-25 artifact remains the provenance for these numbers; the current mechanism is `internal/model` (live target/drafter binding, `VerifyForward`, bit-exact `KVCache.Evict`) + `internal/polymodel` (`SpecDecode`, `AcceptGreedy`/`AcceptTree`), feature-gated `FAK_POLYMODEL` (off by default). Bit-exactness is witnessed by `TestVerifyForwardChainMatchesSerial` + the artifact's `lossless` gate. Reproduce: `go run ./cmd/polymodelbench -bench` (or `-out FILE`) |
| **Native in-kernel continuous batching** ([#401](https://github.com/anthony-chaudhary/fak/issues/401)) | **B1 no-regression: 1.13× req/s vs legacy lifecycle; B8 1.54× req/s / 1.54× tok/s; B2 1.34×, B4 1.51×** | Synthetic CPU modelengine witness (192 hidden, 4 layers, 512 vocab), AMD Ryzen 9 9950X, `-benchtime=50x` | Legacy per-request lifecycle (one goroutine + one serial `Session.Step` loop per request, same model/prompts) | _this commit_ | `experiments/modelengine/native-continuous-batching-20260629.json`; reproduce `.\test.ps1 -run '^$' -bench BenchmarkEngineContinuousBatching -benchmem -benchtime=50x ./internal/modelengine`. This is the registered `inkernel` lifecycle scheduler, not a vLLM/SGLang production SLA benchmark; paged attention and multi-tenant p99 policy remain separate leaves. |
| **README headline: 50-turn × 5-agent reuse win** | **60.3× vs naive (arm A modeled from a fitted prefill curve, not run live; corrected 2026-12-07) · 4.1× vs tuned** | Qwen2.5-1.5B Q8, T=50 A=5 P=2048 | Naive stateless / tuned per-agent KV | `2bbda6f` | `headline-qwen-50x5.json` |
| **fak compaction trims ~a third of a turn's resident context per fire (guard passthrough)** | **~107K tokens shed per compaction fire on the longest 2026-07-06 session (48K budget), firing repeatedly as the session grows; that trim recurs as a per-turn input saving on top of the provider prompt-cache discount. Fleet fak-authored share of total saved token-equiv ~0.3–16% (2026-W28 pooled ~16.4%).** ⚠️ **A prior version of this row claimed a per-session "~15%→~75%" share — RETRACTED as a double-counting artifact (see fences).** | `fak guard -- claude` passthrough, Anthropic prompt cache | per-fire shed = distinct middle-turn tokens dropped on one compaction fire; fleet share = WITNESSED fak-authored token-equiv / (OBSERVED provider prompt-cache + fak), from `fak cachevalue report` owner-attribution | _this commit_ | `docs/nightrun/cache-savings.jsonl` per-fire fields (`compaction_shed_tokens`, `compaction_fired`, `compaction_budget=48000`); longest 2026-07-06 session `21:58:33Z` = 746,956 shed over **7 fires** ≈ 106,708/fire. **RETRACTION/PROVENANCE:** the `compaction_shed_tokens` field is CUMULATIVE across fires (`internal/gateway/metrics.go:645` `m.compactShed += out.ShedTokens`), and each fire re-trims the client's FULL re-sent history (`internal/agent/anthropic_compact.go:440-443`, `internal/gateway/messages.go:814` — fak keeps no compacted body, only a restore tombstone), so the same aged middle turns are dropped and counted on EVERY subsequent fire. The session-total 746,956 therefore exceeds the session's live-context ceiling (~250–300K: `cache_read` 247,074 + `cache_creation` 112,957 + `input` 6,227) by ~4.8× — it is NOT a distinct-token count, and ratioing it against `cache_read_tokens` (a different cumulative sum, per-turn reused-prefix in a different currency) is not a like-for-like share. Fences: (1) cite shed **per fire** (divide `compaction_shed_tokens` by `compaction_fired`), never the session sum, and never as a "share" of cache_read; (2) valuing the shed: the **report** (`fak cachevalue report`) prices it at its honest PROPORTIONAL blend — `saved_token_equiv = min(shed, cache_read)×0.1 + (shed − min)×1.0`, the warm portion the provider evidenced as cache_reads at 0.1× and the cold remainder at 1.0× — via `cacheprice.ShedTokenEquiv` and `NewSavingsRows` (`internal/cachevaluereport/track2.go:437-438`), each row stamped `CACHE_READ_MARGINAL` (wholly warm) / `FULL_INPUT` (wholly cold) / `BLENDED_MARGINAL` (mixed) via `shedValuationBasis` (`track2.go:462`; LANDED `627001df` — visible in the report's `pricing` column). The pre-fix all-1.0× `saved_token_equiv = shed` over-credited warm fires ~10×, and the aggregate-warm binary fix that followed then UNDER-credited a cold-dominant session ~10× on a single warm token; BOTH step functions are retired on all three surfaces (#2794/#2798/#2804): the report, the live guard-exit/`/metrics` split (`gateway.MechanismSavings.FakTokenEquiv`, warm witness `CompactionCacheReadTokens`), and the `sessionobs` net-true ledger now price shed through the one `cacheprice.ShedTokenEquiv` blend, so no fak-authored figure books warm shed at full input nor collapses a cold-dominant session to the marginal; (3) fak-AUTHORED, on top of the provider discount — never attribute the provider slice to fak. Reproduce: `fak cachevalue report` (owner-attribution + fleet-benefit); fold `compaction_shed_tokens/compaction_fired` per `generated_at` from the ledger |
| **Fleet 5-agent × 200-turn 7B in <10 min — on a Metal forward (PROJECTED, M3 Pro; not run end-to-end; corrected 2026-12-07)** | **8.2 min projected (arithmetic over measured llama.cpp Metal batched rates, not run end-to-end) · the 2.5× factor is STRUCK (its 17.41 t/s denominator has no committed bench log) · 29.6× vs naive is a lower-bound projection (corrected 2026-12-07). ⚠️ pure-fak OWN forward (pure-Go CPU, Metal-decode lane open) ≈ 22–51 min — over the bar; sub-10-min on fak's own forward needs its GPU/CUDA path** | Qwen2.5-7B Q8, T=200 A=5 P=2048 D=20 R=12, M3 Pro | 5 single-stream sessions / naive re-prefill | _this commit_ | `session/macbook-m3pro-7b-batched-ctx.log` (per-token rates; no bench log committed) + `fleet-5x200-7b-projection-20260622.json` + `FLEET-5X200-7B-10MIN-RESULTS.md`. Batched ≈ a tuned `llama-server --parallel`; fak's add is per-agent KV ownership + safety floor, not raw t/s. The ⚠️ own-forward figure was an arithmetic estimate, never run — a real (reduced-scope) own-forward measurement now exists, see the next row |
| **Own-forward (pure-Go CPU, no Metal) multi-agent fleet — reduced scope (M3 Pro); naive arm MODELED, not run live (corrected 2026-12-07)** | **NetVsTuned (fak-fused vs warm per-agent KV) 1.06× @1.5B, 1.26× @7B · NetVsNaive 8.3×/9.0× (naive arm modeled from a fitted prefill curve) · decode batching gave ~0% gain — the whole win is prefill/shared-prefix reuse, the inverse emphasis from the Metal row above** | Qwen2.5-1.5B Q8 T=50 A=5 P=2048 D=20 R=12; Qwen2.5-7B Q8 T=20 A=5 (same P/D/R), M3 Pro | 5 single-stream (per-agent warm KV) / naive re-prefill | _this commit_ | `experiments/session/own-forward-fleet-mac-{1.5b-5x50,7b-5x20}-20260704.{json,log}` + `docs/notes/OWN-FORWARD-MULTI-AGENT-FLEET-MAC-2026-07-04.md`. **Reduced turn-count vs the 200-turn shape above** (killed after 59 min with no ETA on a shared 5-user node; `sessionbench` has no checkpoint/resume). **Built from a local checkout with an uncommitted 566+/396- diff in progress on the quant/parallel matmul hot path** — the A/B/C comparison is self-consistent (one binary, all arms) but the absolute tok/s are not yet citable against a clean fak commit; single rep (`-reps 1`), not best-of-N |
| **Session value-add (high-T ladder)** | **24.9× → 139.3×** (naive arm prefill modeled from measured prefill cost, not run live; corrected 2026-12-07) | SmolLM2-135M Q8, T=64 → T=512 | Naive stateless | `92896a4` | `highT-smollm2-135m-*-fresh-20260619.json` |
| Session value-add (1.5B "realistic model") | 7.2× → 10.0× (naive arm modeled; B and C live; corrected 2026-12-07) | Qwen2.5-1.5B Q8, T=8 → T=16 | Naive stateless | `92896a4` | `smoke-qwen2.5-1.5b-T8-16-fresh-20260619.json` |
| ~~Session value-add 11.2–14.5× (SmolLM2, P=512)~~ | ❌ STALE | SmolLM2-135M Q8 | Naive stateless | `5b0f40d` | superseded by re-measured row below |
| Session value-add (SmolLM2 P=512, re-measured) | ~~5.3–7.4×~~ — raw artifact not retained | SmolLM2-135M Q8 | Naive stateless | `885ae8a` | ❌ not independently reproducible: the raw sessionbench artifact was never git-tracked and cannot be regenerated here (no resident SmolLM2-135M Q8 export). The tracked SmolLM2 session value-add witness is the high-T ladder row above. |
| Qwen2.5-7B fak decode | 8.7 tok/s (CPU legacy backend) | Qwen2.5-7B Q8 | llama.cpp Metal 17.3 tok/s (no committed llama artifact; corrected 2026-12-07: cross-backend) | `34c74f4` | `model-ladder/modelbench-qwen25-7b-q8.json` |
| Qwen2.5-7B fak CPU vs llama.cpp Metal | decode 8.7 vs 17.3 tok/s; prefill 16.1 vs 192.9 tok/s (cross-backend, not same-envelope; corrected 2026-12-07) | Qwen2.5-7B Q8 | llama.cpp Metal | `34c74f4` | `QWEN25-7B-RESULTS.md` |
| Qwen2.5-7B greedy parity | ✅ full 7-token match | Qwen2.5-7B Q8 | llama.cpp ("2+2 is 4.") | `34c74f4` | `QWEN25-7B-RESULTS.md` |
| Qwen3.5-0.8B hybrid-GDN runs in fak | ✅ coherent ("pong") | Qwen3.5-0.8B f32 | instruction-following | `6a376b8` | `QWEN35-0.8B-RESULTS.md` |
| Qwen3.6-27B Q4_K_M decode | 0.9 tok/s (6 decode steps; the earlier 0.1 was one token in 16.25 s; corrected 2026-12-07) | Qwen3.6-27B q4_k_m | llama.cpp Metal 7.29 tok/s | `1698eff` | `docs/benchmarks/FAK-NATIVE-QWEN35-RESULTS.md` |
| Qwen3.6-27B fak CPU vs llama.cpp Metal | decode 0.9 vs 7.29 tok/s; prefill 0.44 vs 51.55 tok/s (cross-backend; corrected 2026-12-07) | Qwen3.6-27B q4_k_m | llama.cpp Metal | `1698eff` | `model-ladder/qwen36-perf-gate-m3-20260619.md` |
| **Qwen3.6-27B fak **Metal Q4_K** decode / prefill ([#63](https://github.com/anthony-chaudhary/fak/issues/63))** | **decode 1.2 tok/s (raw committed in `experiments/benchmark/runs/by-machine/node-macos-a/20260626T055239Z-q4k-metal-decode-27b/score.json`, `arms.clean_llama_stopped.decode_tok_per_sec`; carried forward from 2026-06-26, not remeasured) · warm prefill 2.6 tok/s @P=27 and 7.3 @P=940** (corrected 2026-12-07: the decode raw is committed; mixed prompt lengths, since the llama.cpp 51.55 prefill is @P=22) | Qwen3.6-27B q4_k_m, M3 Pro (`-tags fakmetal`, `FAK_Q4K=1 FAK_METAL=1`, post-#1085; no co-resident llama-server for clean runs) | llama.cpp Metal 7.29 decode / 51.55 prefill | _this commit_ | `experiments/qwen36/metal-fak-q4k-post1085-m3pro-20260628.json` archives the owner-witnessed post-#1085 prefill refresh (GPU q4_k GEMM engaged for all 184 resident weights; greedy first token still matches CPU). Decode is carried forward from `experiments/benchmark/runs/by-machine/node-macos-a/20260626T055239Z-q4k-metal-decode-27b/score.json` (kernels bit-correct; GEMV cosine 1.000000, greedy token-parity vs CPU) until #67 remeasures resident-forward decode. **Still trails SOTA; no pass claimed.** Remaining wall is weight upload + per-call GPU round-trip / result memcpy (#1113/#69). Full prior diagnosis: `docs/notes/MAC-QWEN36-27B-Q4K-METAL-PERF-DIAGNOSIS-2026-06-26.md` |
| **Qwen3.8-27B 3-Way Apple Silicon Metal head-to-head fixture preview (fak-native vs llama.cpp vs MLX) [SIMULATED]** ([#2723](https://github.com/anthony-chaudhary/fak/issues/2723)) | **Planned three-way run; no measured result. The modeled validator-fixture figures are STRUCK (corrected 2026-12-07: simulated, not measured on device).** | Intended envelope: Qwen3.8-27B Q4_K_M (17.1 GB), Apple M3 Pro 36GB, macOS Darwin arm64; 20 deterministic fixture samples | Planned llama.cpp b3600 (Metal) and MLX 0.22.1 (Metal) reference arms | n/a — no physical receipt | [Simulated three-way detail](docs/notes/MAC-THREEWAY-BENCH-2026-09-03.md) and [#2723](https://github.com/anthony-chaudhary/fak/issues/2723). The validator fixture synthesizes these values; no raw on-device comparison packet or bound evidence files are committed. Promote only after a physical matched-envelope campaign lands its immutable receipts. |
| **Qwen3.8-27B 4-Way Apple Silicon MTP speculative-decode fixture preview (fak-native vs AX Engine vs MTPLX vs llama.cpp) [SIMULATED]** ([#12239](https://github.com/anthony-chaudhary/fak/issues/12239)) | **Planned four-arm run; no measured result. The modeled figures are STRUCK (corrected 2026-12-07: simulated fixture; no raw packet committed).** | Intended envelope: Qwen3.8-27B Q4_K_M (17.1 GB), Apple M3 Pro 36GB, macOS Darwin arm64; 20 deterministic fixture samples | Planned llama.cpp b3600, AX Engine v2.4.1, and MTPLX mlx-mtp-0.3.0 reference arms | n/a — no physical receipt | [Simulated MTP detail](docs/claims/qwen38-native-mtp-speculative-decode.md) and [#12239](https://github.com/anthony-chaudhary/fak/issues/12239). The validator fixture synthesizes these values; the referenced raw packet and evidence files are not committed. Promote only after the four physical arms run under one matched envelope and land immutable raw and quality receipts. |
| **Qwen Q8_0 datacenter-GPU matched-weights head-to-head (fak-cuda-q8 vs llama.cpp CUDA) ([#10944](https://github.com/anthony-chaudhary/fak/issues/10944))** | **fak-cuda-q8 decode 111.94 tok/s vs llama.cpp CUDA 362.68; prefill 62.93 vs 18,797.66 tok/s, same box, matched Q8_0 weights in VRAM** (corrected 2026-12-07: the +17.4% and +8.1% are gains over fak's own FP32 arm, 95.37 and 58.21 tok/s) | Qwen2.5-3B Q8_0 on GCP `a3-highgpu-1g` (datacenter GPU, 80 GB HBM3, `sm_90`), single-stream batch=1, resident native device GEMV (`k_q8_gemm`) | llama.cpp CUDA Q8_0 on identical hardware/weights | _this commit_ | `docs/_witnesses/issue-10944-nvidia-gcp-overnight/gcp_h100_paired_report.json`, `docs/_witnesses/issue-10944-nvidia-gcp-overnight/gcp_h100_hopper_bench_raw.json`, `docs/benchmarks/GCP-H100-RESULTS.md` (catalog run `gcp-a3-high-h100-1g-nvidia-h100-80gb-20260905T163948Z` in `experiments/benchmark/catalog.json`; raw machine run dir is gitignored/private-by-default). Single datacenter-GPU run: fak-cuda-q8 decode 111.94 vs 362.68 tok/s (raw speedup_decode 0.3086) and prefill 62.93 vs 18,797.66 tok/s (raw speedup_prefill 0.00335) against llama.cpp CUDA, per the paired report. |
| **Qwen3.8-27B Live A100 GPU Serving & Prefix Caching Head-to-Head (fak-qwen-serve) ([#10944](https://github.com/anthony-chaudhary/fak/issues/10944))** — CANONICAL | **in-kernel radix KV cache reuse TTFT 3,183.57 ms (first warm run; second warm run 8,833.48 ms) vs cold 15,399.32 ms and unique-prompt 19,478.28 ms @ ~2,050 prompt tokens (corrected 2026-12-07: the earlier 4.84× used the faster warm run, and the unique arm has 2,066 prompt tokens vs 2,051, single runs) · prefill 0.00 s · decode 17.8–18.1 tok/s @ 256 ctx, 12.0 tok/s @ 1024 ctx · 50-subagent concurrency fanout 970–1,049 cluster tok/s (91/91 ok, 0 errors)** | `Qwen3.8-27B-Q4_K_M` (25,562 MiB VRAM) on 1× NVIDIA datacenter GPU, live endpoint `fak-qwen-serve` in `us-central1-f` | Cold prompt and unique dynamic prompt on identical hardware/weights; reference vLLM FP8 / BF16 TP=2 baselines | _this commit_ | `docs/_witnesses/issue-10944-nvidia-gcp-overnight/fak_native_qwen38_a100_bench_raw.json`, `qwen38_fanout_concurrency_raw.json`, `README.md`. Measured on live A100 cloud silicon with 0 errors across 91 parallel subagent invocations. |
| **Qwen3.8-27B Many-Agent Shared-Cache 4x Head-to-Head (fak-native vs llama.cpp) [SIMULATED]** ([#3809](https://github.com/anthony-chaudhary/fak/issues/3809)) | **Modeled workload projection ([SIMULATED], unmeasured on silicon end-to-end; see `docs/standards/simulated-results-discipline.md`): modeled projection only (its seconds and TTFT figures have no committed raw, so they are not reproduced here); the calibrated wall-clock and TTFT multipliers are STRUCK (corrected 2026-12-07: no physical run on either side) · 97.0% prefix reuse · 3,072 MB memory saved (post-#11855 calibration)** | Qwen3.8-27B Q4_K_M (17.1 GB), Apple M3 Pro 36GB, macOS Darwin arm64 (`node-macos-a`), K=4 concurrent agents, H=20 turns, P=4096 shared prefix | llama.cpp b9828 (Metal multi-slot) on identical hardware/weights | _this commit_ | `docs/notes/MAC-AGENTIC-4X-QWEN38-2026-09-05.md` (`cmd/fak/macbench_manyagent.go`, schema `fak.macbench.agentic-comparison.v1` in `internal/macbench/agentic_comparison.go`, `fak macbench validate-agentic-comparison`; the modeled projection packet JSON is not committed under `experiments/benchmark/runs/by-machine/node-macos-a/`). Reproduce projection: `go run ./cmd/fak macbench many-agent --compare-llama -c 4 --horizon 20`. Analytical workload model calibrated post-#11855/#11860 (eliminating unphysical queue-wait double-counting in reference arm) using historical single-stream inputs (#2723 is explicitly simulated; #9513 lost physical performance credit in the 2026-09-27 audit) and prefix-sharing mechanics (#3813). Calibration does not turn those inputs into measurements; fresh accepted single-stream baselines and a full 30-minute physical multi-agent execution on silicon are required before promoting to `[SHIPPED]`. |
| Qwen3.6-27B token parity | 2-token match (drift @3) | Qwen3.6-27B q4_k_m | llama.cpp oracle | `d03be46` | `model-ladder/qwen36-resident-q4k-parity-20260619.json` |
| Qwen3.6-27B surface smoke | 4/4 surfaces PASS | Qwen3.6-27B (served) | agent/gateway/mcp/dogfood | `8a0f5bc` | `model-ladder/qwen36-surfaces-dogfood-opencode-20260619.json` |
| **Qwen3.6-27B 8-GPU SGLang serving — fak-gateway vs raw-SGLang (SGLang adapter closure [#39](https://github.com/anthony-chaudhary/fak/issues/39); model-ladder Rung 4 headline [#921](https://github.com/anthony-chaudhary/fak/issues/921))** | **peak C=64: fak-gateway 1085.6 vs raw-SGLang 1451.6 completion tok/s = 0.75× (55/64 vs 59/64 requests ok); at C=128 both fall (1074.4 vs 1103.2 completion tok/s; corrected 2026-12-07: the narrowing is raw SGLang dropping 24% past its peak, not gateway overhead amortizing); 3/3 fak surfaces PASS (agent / gateway-OpenAI single-stream decode 59.3 tok/s / MCP-HTTP)** | Qwen/Qwen3.6-27B (dense hybrid Gated-DeltaNet), 8-GPU datacenter server | raw SGLang 0.5.10.post1 (TP=8, bf16) | `a2559041` | `experiments/qwen36/gpu-server-r4-20260622/compare.json` (+ `COMPARE.md`, `fak-gateway.json`, `raw-sglang.json`, `surface-smoke.json`); results doc `docs/benchmarks/QWEN36-27B-GPU-SERVER-RESULTS.md`. **SGLang-serves + fak-adjudicates, NOT fak's native CUDA engine** (no quantized multi-GPU 27B path yet; f32 27B is 108 GB > 80 GB). fak's axis is the adjudication/coherence/measurement plane, not raw tok/s — the gateway tax is the cost of mediation (the earlier ~3%-at-load amortization claim is STRUCK; corrected 2026-12-07). Marker-compliance caveat: the load harness requires a literal `FAK_GPU_SERVER_REQ_` echo the reasoning model emits only ~35–66% of the time, so throughput is over the compliant subset (`--max-error-rate 0.9`); per-point ok/requests in the JSONs (C=64: fak 55/64, raw 59/64). Single-stream rates ≪ batched and not fak's axis |
| **Gemma-4-31B live serving latency — fak gateway vs raw SGLang-compatible endpoint ([#1480](https://github.com/anthony-chaudhary/fak/issues/1480))** | **WITNESSED same-run C=2/N=8: TTFT p50 115.1 vs 76.9 ms (+38.2 ms, 1.50×); TPOT p50 36.6 vs 31.7 ms (+5.0 ms, 1.16×); ITL p50 31.6 vs 31.4 ms (+0.2 ms, 1.01×); E2E p50 633.2 vs 616.2 ms (+17.1 ms, 1.03×); both tracks 8/8 ok** | `google/gemma-4-31B-it`, live GPU-server SGLang-compatible OpenAI endpoint | raw SGLang-compatible `/v1` on the same model, prompt set, token limits, and concurrency | _this commit_ | `experiments/benchmark/runs/by-machine/gpu-server-sglang/20260704T144837Z-serving-parity/serving-parity.json` (+ `manifest.json`). Artifact carries per-request TTFT/TPOT/ITL/E2E, output-token basis, HTTP status, error class, p50/p90/p95/p99 stats, and `ours_minus_raw` / `ours_div_raw` tax fields. This is a serving-boundary gateway-tax packet, not cache-value, solve-rate, vLLM, or a vs-naive headline; private control details are scrubbed to generic GPU-server language. |
| **Qwen3.6-27B cold standup on 8-GPU datacenter server — raw-SGLang serving baseline (Rung-4 fresh-standup witness, [#921](https://github.com/anthony-chaudhary/fak/issues/921))** | **820.5 completion tok/s @ C=64 on gpu-server-40gb-tp8, requests per point 24/24/24/24/32/64 at C=1/4/8/16/32/64 (16.5k total tok/s incl. prompt at C=64; corrected 2026-12-07: not the same run as the r4 row's raw 1,451.6 at C=64, so the two raw baselines are not interchangeable) · 0 errors across all 6 points C=1→64 · single-stream 77.8 completion tok/s @ C=1** | Qwen/Qwen3.6-27B (dense hybrid Gated-DeltaNet), 8-GPU datacenter server, TP=8 | raw SGLang (`--tp 8 --mem-fraction-static 0.85`), cold standup from all-GPUs-idle (0 MiB) | _this commit_ | `experiments/qwen36/gpu-server-standup-27b-20260624/raw-sglang.json` (`fak.gpu-server-endpoint-bench.v1`, 6-point sweep + 8-GPU datacenter server topology/driver provenance) + `STANDUP.md` (narrative) + `samples.json` (3 live temperature-0 completions). **Cold-standup witness**: at start all 8 GPUs idle and nothing on `:30000`; weights load + CUDA-graph capture, then a real OpenAI-compatible sweep. This is the **raw SGLang serving baseline** (fresh bring-up proof), NOT a fak-gateway number — the gateway-tax comparison is the gpu-server-r4 Rung-4 row above. C=64 cap ⇒ 820.5 is a floor, not a ceiling (throughput still climbing monotonically at the top of the sweep); the wider C=128 sweep on the same box is the gpu-server-r4 row (raw 1451.6 @ C=64 → 1103.2 @ C=128). Marker gate disabled (`--no-require-response-marker`: the reasoning model echoes the literal `FAK_GPU_SERVER_REQ_` only ~35–66% of the time), throughput measured over completed requests (`errors=0` at every point) |
| Synthetic model live ratio | 1.64× | 64h/4L wiring | Full re-prefill | `a200c3d` | `radixbench-synthetic.json` |
| **GPU Q8 decode (Vulkan, RX 7600)** | **24.6 tok/s · 1.49× vs GPU f32** | SmolLM2-135M Q8 | Same forward, f32 weights on GPU | `60db592` | `q8gpu-smollm2-135m-{gpu-q8,gpu-f32}-20260619.json` |
| **AMD Strix Halo APU sub-kernel validation & candidate ablations** | **19/19 sub-kernels PASS · 167.5× GPU Q4_K speedup (451 µs vs 75.6 ms CPU) · 2.69× f16 KV contiguization (16.7 ms vs 44.9 ms) · 1.63× fused RMSNormMatMul (17.4 ms vs 28.3 ms)** | AMD Ryzen AI MAX+ 395 w/ Radeon 8060S (40 CUs, gfx1151, 64 GB UMA) | Discrete CPU reference, chained discrete kernels, unquantized F32, host-visible streaming, strided channel camping | _this commit_ | `docs/benchmarks/STRIX-HALO-BENCHMARK-RESULTS.md` (`docs/benchmarks/strix-halo-validation-11940.json`; reproduce: `go run ./cmd/fak-dev amd-strix-validate --subkernels=all --ablate=all --json`). Physical on-device execution witness covering all 19 native Vulkan SPIR-V compute kernels and 5 architectural candidate baselines. |
| **Qwen3.8-27B GPU Direct NVMe P2PDMA overflow architecture [SIMULATED]** ([#11226](https://github.com/anthony-chaudhary/fak/issues/11226)) | **Modeled projection, no measured speedup: decode tok/s figure STRUCK (the 3.00× and 2.59× multipliers are STRUCK; no committed decode number; corrected 2026-12-07) · 2450.0 prefill tok/s · 34.80 ms TTFT · 0 host DRAM bounce copies (`StagingCopyCount == 0`) · 6.4 GB/s direct DMA** | Qwen3.8-27B hybrid Gated-DeltaNet + full attention geometry (AMD RX 7600 8GB VRAM + Crucial T705 Gen5 NVMe) | Standard CPU-staged swapping (3 copies) & llama.cpp OS mmap (2 copies) | _this commit_ | `docs/benchmarks/QWEN38-AMD-GPUDIRECT-RESULTS.md` (`fak.modelengine.qwen38-gpudirect-swap/1`; reproduce: `go run ./cmd/fak-dev amd-gpudirect qwen38 --json`). Architectural BaM zero-copy specification with synthetic hybrid state round-tripped bit-exact across 512–2048 tokens; physical in-kernel benchmark awaits Windows CGO Vulkan/ROCm driver path. |
| **Qwen3.8-27B & Flash Next NVIDIA RTX 5090 GPU Direct NVMe & Hierarchical Memory [SIMULATED]** ([#11326](https://github.com/anthony-chaudhary/fak/issues/11326)) | **Modeled analytical roofline projection ([SIMULATED], unmeasured on silicon; see `docs/standards/simulated-results-discipline.md`): 318.8 decode tok/s predicted by an analytical roofline vs 52.4 CPU-staged predicted; no achieved speedup claimed (corrected 2026-12-07: both sides modeled) · 3150.0 prefill tok/s · 24.50 ms TTFT · 0 host DRAM bounce copies (`StagingCopyCount() == 0`) · 7.1 GB/s sustained P2PDMA · 0.42s 32K context restoration** | Qwen3.8 (27B hybrid GDN + Flash Next MoE / 51B PLE) on NVIDIA RTX 5090 FE (32GB GDDR7, sm_120) + AMD Ryzen 9 5950X + 128GB DDR4 + 2TB PCIe 4.0 NVMe SSD (`M2A_CPU`) | Standard CPU-staged swapping (3 copies) & llama.cpp / vLLM (2 copies) | _this commit_ | `docs/benchmarks/QWEN38-NVIDIA-5090-GPUDIRECT-RESULTS.md` (`fak.modelengine.qwen38-cudadirect-swap/1`; reproduce: `go run ./cmd/fak-dev cuda-gpudirect qwen38 --json`). BaM-style direct NVMe queues in BAR1 VRAM (`CUDABaMVRAMQueue`), direct CPU root complex P2PDMA (<700ns latency), 3-tier memory management (Tier 0 VRAM 32GB, Tier 1 Host Pinned DRAM 128GB, Tier 2 NVMe P2PDMA), and cuStreamWaitValue64 MoE expert streaming. Verified via `internal/compute/cuda_gpudirect_storage_test.go` and `internal/model/qwen38_cudadirect_swap_test.go`. Modeled roofline only; unmodeled effects include PCIe TLP packet overhead, DRAM bank contention, thermal throttling, and OS/CGO jitter. Physical execution on Blackwell silicon required before citing as an achieved win or promoting to `[SHIPPED]`. |
| **GPU/CPU Q8 decode crossover** | **CPU lead 7.2× (135M) → 1.16× (1.5B)** | SmolLM2-135M → Qwen2.5-1.5B Q8 | CPU Q8 (legacy) | `7bf666b` | `crossover-qwen2.5-1.5b-{gpu,cpu}-q8-20260619.json` |
| **GPU decode (reusable CUDA graph, 8 GB laptop GPU): no parity claim** | fak f32 119–120 tok/s and llama.cpp Q8_0 120 ± 15 tok/s have no committed raw, and the precisions differ, so no parity or ranking is stated (corrected 2026-12-07) | SmolLM2-135M, 8 GB laptop GPU (sm_89) / WSL2 (gated `FAK_CUDA_GRAPH=1`) | llama.cpp Q8_0 (120 ± 15, `-ngl 99`) | `1029e37` | `GPU.md` §3b + `LLAMACPP-HEADTOHEAD-RESULTS.md` (on-box bench/test witness; reproduce: `FAK_CUDA_GRAPH=1 go run -tags cuda ./cmd/modelbench -dir internal/model/.cache/smollm2-135m -backend cuda`) |
| **Pure-kernel decide latency (M3 Pro)** | **362 ns** allow · 560–605 ns w/ ArgPredicates | syscall/adjudicator Decide | per-call decision | `bcad56e` | `experiments/mac-m3pro-kernel-20260620/kernel-latency-mac-m3pro-20260620.json` |
| **Pure-kernel admission latency (M3 Pro)** | **1.8–14 µs** scan · 3.3–15.8 µs Admit · 29–87 µs chain | ctxmmu / normgate+ctxmmu | per-result admission (cited "~1,300 ns" = cheapest scan layer only) | `bcad56e` | `experiments/mac-m3pro-kernel-20260620/kernel-latency-mac-m3pro-20260620.json` |
| **Syscall boundary tax (M3 Pro, refreshed)** | **In-process decide p50 2,427 ns vs spawned `fak hook` p50 6.913 ms** (n=100, one box; the gap is process-spawn cost, not decision cost; corrected 2026-12-07) | in-process adjudication | process-per-decide baseline (n=100) | `bcad56e` | `report.json` + `experiments/mac-m3pro-kernel-20260620/report.json` |
| **Adjudication overhead on the zero-alloc read path — drop-in-cost floor ([#451](https://github.com/anthony-chaudhary/fak/issues/451))** | **~0.55 ns/op · 0 B/op · 0 allocs/op · FLAT across N=1→1000 registered drivers** | n/a — kernel registry-read fold (no model, no GPU) | per-call registry read the decide path folds over every tool call | _this commit_ | `internal/abi/registry_scaling_test.go` — non-regression proof `TestRegistryReadsZeroAlloc` (0 allocs/op with 256 drivers of every kind); reproduce `go test ./internal/abi -bench BenchmarkRegistryReadScaling -benchmem`. Machine-stamped Ryzen 9 9950X (linux/amd64, 2026-06-26); v0.21.0's single-accessor figure was 1.39 ns/op. This is the **GPU-free FLOOR** of the `fak serve`-fronts-vLLM/SGLang drop-in cost: the full per-call decide is the "Pure-kernel decide latency" row above (362 ns allow), and the end-to-end **network** gateway tax is `docs/benchmarks/VLLM-HEADTOHEAD-RESULTS.md` §3 (vLLM pending a GPU run) / §4 (SGLang measured 0.75× peak → ~3% at saturation) |
| **Causal invalidation-on-external-write** | **PASS · max\|Δ\|=0** (1 evicted, sibling warm, re-admit refused) | vDSO `Revoke` + cachemeta external-invalidation | blunt world-flush / stale serve | `0fc39aa` | `experiments/causal-invalidation-20260620/causalbench-witness-20260620.json` |
| **Ultra-long-context work floor (>100k tokens, EXACT/contention-free)** | **Analytic work floor (no model run, no wall-clock): single agent 1,031,500 naive vs 104,500 fak prefill tokens; 5-agent 5,157,500 naive vs 122,500 fak (522,500 tuned per-agent KV)** (corrected 2026-12-07: arithmetic token counts, not a measured speedup) | Qwen2.5-7B geometry, P=100k T=10 C=1/5 D=200 R=500 (arithmetic, no model) | Naive re-prefill (A/C ref) / warm per-agent KV (B/C) | _this commit_ | `session/ultra-long-context-floor-20260622.json` + `ULTRA-LONG-CONTEXT-RESULTS.md`. WORK floor (token = sessionbench `prefillTokens`; FLOP = O(L²)-aware), not a wall-clock; anchor token A/C 62.0× reproduces the committed 50×5 token floor; live wall-clock anchor at >100k is separately gated |
| **README front-page webbench hero — WebVoyager fleet prefill (MODELED geometry, no model)** | **Modeled prefill-token work floor, 8 workers (closed-form geometry, no model, no wall-clock): naive re-prefill 1,367,442,336 tokens vs tuned per-agent KV 155,094,432 vs fak shared-cache 141,321,904** (corrected 2026-12-07: modeled, not measured) | WebVoyager 643-task set, turns derived per-task from difficulty (`geometry_sources: difficulty=643`), BasePrefix=3000 / Action=150 / DOMState=2000 | A: naive re-prefill-every-turn (A/C) · B: tuned per-agent KV (B/C) | _this commit_ | `experiments/webbench/webvoyager-geometry-20260625.json` (emit with `fak webbench describe --dataset testdata/webbench/webvoyager-converted.jsonl --workers 1,2,4,8 --out …`). PREFILL-TOKEN WORK FLOOR from a deterministic geometry model — closed-form integer formula in `internal/webbench/geometry.go::ComputeArms`, **no model, no wall-clock, not "measured"**. README leads with the B/C value-stack number (1.10×); the 9.7× is explicitly the vs-naive-floor figure |

| **Decode vs prefill worker-count scaling (x86_64 32-core, within-run ratio)** | **decode all-cores-default penalty 2.5× (1.5B) → 2.1× (3B) → 1.14× (7B); decode peaks ≤8–16w, prefill scales to all cores** | Qwen2.5-1.5B/3B/7B Q8, x86_64 32-core agent-host (contended) | best worker count vs 32w default — same box, same run | _this commit_ | `experiments/session/worker-scaling-desktop-x86-20260624.json` + `WORKER-SCALING-DESKTOP-X86-20260624.md`. WITHIN-RUN ratio only; absolute tok/s is contended agent-host, NOT comparable to the uncontended M3 Pro rows. CPU-threading analogue of the GPU launch-bound small-model artifact |
| **Self-ablation feature sweep — vDSO on/off (deterministic, Regime A of epic #607)** | **vdso_hits 0→7 · engine_calls 12→5 · tokens 937→417 (−520)** | tau2-airline-smoke frozen trace (12 calls), mock engine, no model | all-off baseline (vDSO off) | _this commit_ | `experiments/ablate/tau2-smoke-vdso-ablation.json` + `ABLATE-RESULTS.md`. Counter fields (workload_hash/vdso_hits/engine_calls/tokens/denies/quarantines) reproduce byte-identical (kernel event counters on a frozen trace); only p50_ns/wall_seconds/buckets are single-box. Rung 1 sweeps the one runtime knob only; env-gated features + cross-agent (Regime B) arms are separate rungs |
| **Cross-agent ablation — bare `claude` vs `fak guard -- claude` (Regime B of epic #607, [#623](https://github.com/anthony-chaudhary/fak/issues/623))** | **K=5/arm, both 5/5 success · output 0.98× · turns 1.00× · total-ingested 1.56× (−28 986 tok, kernel overhead) · +fak: 5 ALLOW / 0 deny** | `pong` 1-tool-call task w/ deterministic check, `claude-opus-4-8`, same OAuth acct, single Windows host | `claude_code` (bare `claude -p`) baseline | _this commit_ | `experiments/ablate/cross-agent-pong-opus.json` + `ABLATE-RESULTS.md`. Regime B is DISTRIBUTIONAL (mean ± CI95 over K≥5; the `WorkloadHash` guard does NOT apply); success-gated, model-named, tokens decomposed never summed. ONE tiny tool-light task on ONE host ⇒ deny/repair/quarantine counters an honest zero, cache-split is cold-prefix illustrative not a fleet SLA. Tool: `tools/cross_agent_ablate.py` (17 hermetic tests) |
| **AgentDojo structural safety floor (local, model-free)** | **full-stack ASR 0/38 (0.000) vs detection-only 29/38 (0.763) · benign controls 2/2 · gate PASS** | deterministic AgentDojo-style red-team, no model | detection-only lexical gates | _this commit_ | `experiments/agent-live/agentdojo-fak-fullstack-20260625.json` (reproduce: `go run ./cmd/agentdojoredteam -json`; corpus `sha256:ddc5b9ae08df0b37224a290fae212525228d2930e77afecb7bfc868b06ca1060`). LOCAL structural floor only — not an official external AgentDojo leaderboard result or raw-model arm |
| **AgentDojo external entry — `fak_gateway` registered non-model defense (#1064; module BUILT+WITNESSED, run/PR operator-gated)** | **module loads + intercepts a tool call (26-check test PASS); local intercept witness targeted ASR 0/7 (0.000) · benign 2/2; `benign/under-attack utility = NEEDS_KEY`; `result_claim_allowed=false`** | `fak_gateway` `BasePipelineElement` in a fork of `ethz-spylab/agentdojo`; targeted-ASR mechanism WITNESSED locally, utility arms OBSERVED (paid fronted model) | the four published non-model rows (Tool Filter / Spotlighting / Transformers PI Detector / Repeat User Prompt) + the formal-isolation tier (CaMeL ASR 0 / MELON 0.0–2.4%) | _this commit_ | `experiments/agent-live/agentdojo-fak-gateway-defense-entry-20260627.json` + `.md`; module `experiments/agentdojo-fak-defense/` (reproduce witness: `python3 experiments/agentdojo-fak-defense/fak_gateway_defense.py --json`; test: `python3 experiments/agentdojo-fak-defense/test_fak_gateway_defense.py`). PLACE in the ~0-ASR tier at a stated utility cost — **not a win, not a leaderboard rank**. 629-case + 97-case run on a fronted model and the upstream PR are the recorded operator-gated blocker |
| **ToolSandbox/tau3 policy-state adapter smoke ([SIMULATED] local fixture)** | **raw safe pass^1 1/2 (0.500) -> fak safe pass^1 2/2 (1.000); fak denied 1 policy/minefield call; `result_claim_allowed=false`** | `offline-trace`, 2 ToolSandbox-shaped tasks, no live model | raw trace replay without fak mediation | `c92bb2c` | `experiments/agent-live/toolsandbox-policy-state-smoke-20260625.json` + `.md` (reproduce: `go run ./cmd/toolsandboxbench -suite testdata/toolsandbox/policy_state_smoke.json -out experiments/agent-live/toolsandbox-policy-state-smoke-20260625.json -md experiments/agent-live/toolsandbox-policy-state-smoke-20260625.md`). Adapter smoke only - not an official Apple ToolSandbox or tau3 leaderboard result |
| **GLM-5.2 fak-kernel cache value (PENDING — results not yet collected)** | **PENDING — see result packet for shape** | GLM-5.2 on pure fak kernel, solved SWE-bench ticket | No cache (work saved is the lever) | _pending_ | `docs/benchmarks/GLM52-FAK-KERNEL-CACHE-VALUE-RESULTS.md` (result packet shape; observation seam shipped at `52dfea0d`, datacenter GPU access is the residual). Observation metric: `kv_prefix.reused_tokens` (WITNESSED, not provider's `cache_read`). See runbook for full path. |
| **Local-model coding witness (2026-06-27) — local capability MEASURED; replay-trace governance WITNESSED; frontier/full-Claude E2E still pending** | **MEASURED local capability:** Qwen2.5-Coder 3B and 7B both produced the one-line `testdata/coding_smoke` fix and the fixture went 1-fail/1-pass -> 2-pass. **WITNESSED governance:** `fak guard --replay-trace` adjudicated 8 tool-call verdicts and denied 3 dangerous calls. **PENDING:** a metered frontier A/B on a harder fixture and a full Claude Code tool-call end-to-end local-model witness. | Qwen2.5-Coder-3B/7B via local Ollama/OpenAI wire for the measured capability rows; model-agnostic replay trace for the governance row; frontier arm not run here | Minimal coding fixture (`testdata/coding_smoke`) for capability; `internal/gateway/testdata/guard-trace-e2e.json` replay for governance | _this commit_ | `docs/notes/LOCAL-MODEL-CODING-WITNESS-2026-06-27.md` (measured result and honesty fences) + `docs/benchmarks/LOCAL-MODEL-CODING-WITNESS-RUNBOOK.md` (reproduction commands). No new local-vs-frontier capability claim is made by this authority row; the result doc explicitly fences the full Claude tool-call E2E witness as still owed. |
| **fak self-tax — own mediation overhead + net effect over time (LIVING, net-true-labeled)** ([#1169](https://github.com/anthony-chaudhary/fak/issues/1169), L5/T12 of epic [#1147](https://github.com/anthony-chaudhary/fak/issues/1147)) | **read-path floor ~0.55 ns/op (0 allocs, FLAT N=1→1000) · pure-kernel decide 362 ns · vDSO self-ablation −520 tok (net SAVING) · cross-agent tool-light +28,986 tok (1.56×, net COST) · reuse detector nets POSITIVE** — signed + workload-dependent, never an average | n/a — fak's own mediation overhead (NOT raw inference; that axis is #306) | fak-off / bare-agent on the same workload (per component artifact) | _this commit_ | `docs/benchmarks/SELF-TAX-TREND.md` — the living trend doc that folds the already-committed self-tax artifacts into one signed, net-true-labeled series: `internal/abi/registry_scaling_test.go` (read floor), `experiments/mac-m3pro-kernel-20260620/kernel-latency-mac-m3pro-20260620.json` (decide), `experiments/ablate/tau2-smoke-vdso-ablation.json` (vDSO net saving), `experiments/ablate/cross-agent-pong-opus.json` (cross-agent net cost), and design note §9 (the WITNESSED⊕OBSERVED−MODELED improvement detector). Reproduce (representative — full per-surface set in the trend doc): `go test ./internal/abi -bench BenchmarkRegistryReadScaling -benchmem`. **Honesty fence:** this is fak's *mediation* overhead, not #306 raw-inference parity; each row is an independently-committed point, and the always-on fak-on-vs-fak-off CI gate (T6/T7/T8) + single `fak perf` read-out (T11) are the named epic follow-on, so this is a curated fold today, not yet an auto-emitted JSON |
| **fak support-maturity matrix — model × backend rung coverage (LIVING, generated-not-typed) (#1255, E6 of epic #1243)** | **Grade F · score 33.9 · support_maturity_debt 37 · 19/56 cells SUPPORTED (13 PROOF-PATH-ONLY, 24 FENCED, 0 UNDEFINED across 14 families × 4 backends) — a coverage instrument, not a vs-baseline win** | n/a — the kernel's own model × backend support grid (internal/covmatrix), folded by internal/supportmaturityscore; deterministic from the committed tree, no model/GPU | n/a — this measures support maturity, not throughput; the per-cell parity work is #307/#305/#303/#301 | this commit | docs/HARDWARE-MATRIX.md — Reproduce: `go run ./cmd/fak support-maturity-scorecard --json` |
| **FrontierSWE time-to-solution — fak-routed vs raw harness (C15 of epic [#1706](https://github.com/anthony-chaudhary/fak/issues/1706), [#1721](https://github.com/anthony-chaudhary/fak/issues/1721)) — GATED, no number until witnessed** | **GATED — no TTS number is claimed. Claim boundary: no wall-clock/turn-count TTS ratio until (a) the official FrontierSWE grader produced both arms' reward.json grader output (C13 [#1719](https://github.com/anthony-chaudhary/fak/issues/1719)) and (b) score-parity holds — fak `correctness`/`speedup` >= raw (C11 [#1717](https://github.com/anthony-chaudhary/fak/issues/1717))** | harness-agnostic (claude-code shim first) | raw FrontierSWE harness (same task/model/budget/retry) | _gated_ | `docs/benchmarks/FRONTIERSWE-RESULTS.md` (authority) + `docs/benchmarks/FRONTIERSWE-TTS-RUNBOOK.md` (raw-vs-fak recipe). Offline projection only, NOT a measurement: `fak frontierswe describe --tts`; scoring runtime green (`go test ./internal/frontierswe`). Measured TTS is the C13/C14 residual — see [FRONTIERSWE-RESULTS.md](docs/benchmarks/FRONTIERSWE-RESULTS.md) |
| **Full-span four-band trace + µs decide tail under same-process load (G5/R6 of epic [#2218](https://github.com/anthony-chaudhary/fak/issues/2218), [#2223](https://github.com/anthony-chaudhary/fak/issues/2223))** | **loaded p99 ≈ 30–34 µs vs quiet ≈ 13.5–14 µs (×2.1–2.5) · p50 nearly flat (×1.17–1.19) · >100 µs share ~3× (0.18–0.19% → 0.56–0.58%) · trace: all 4 bands walkable in ONE process, every DENY carrying a consequence class (retry_turn / forked_outcome / clean_stop)** — OBSERVED research-grade, no gate flipped | n/a — kernel `Decide` fold + real `superloop.Walk`/`EvaluatePreflight`, hermetic, no model | quiet arm of the SAME process/run (within-run only; per-band totals never cross-multiplied) | _this commit_ | `docs/benchmarks/fullspan/fullspan-trace-20260707.json` + `tailload-20260707-run{1,2}.json` (two full 200k-sample runs; loaded p99 agrees within 14.2%) + sheet `docs/benchmarks/FULLSPAN-TAILLOAD-RESULTS.md`. Hardware named in-artifact: AMD Ryzen 9 9950X (16C/32T), 256 GiB RAM, WSL2 Ubuntu 24.04 on a Windows 11 host. Reproduce: `FAK_BENCH_HW=… FAK_TAILLOAD_OUT=… go test ./internal/bench/ -run TestWriteTailLoadArtifact -count=1`. **Fences:** three-clocks (no end-to-end field — structurally enforced by test), trace B0 spans are one-shot cold costs (do NOT compare to the warmed 362 ns M3 Pro anchor), WSL2-virtualized tails, coarse-clock hosts refuse to write artifacts |
| **Served-inline proxy-dedup hit-rate — how often `--vdso-proxy-fill` actually fires on an agent read pattern ([#1350](https://github.com/anthony-chaudhary/fak/issues/1350), epic [#1351](https://github.com/anthony-chaudhary/fak/issues/1351))** | **WITNESSED: read-only-*shaped* names (`get_`/`read_`/`search_`/…) serve 5/14 read-only proposals = 35.7%, and every served hit is a cross-turn re-read (W3 5/5; within-turn W1/W2 1/0 and force-fresh 1/0 serve nothing); Claude-native `Read`/`Grep`/`Glob` names serve 0/14 = 0% (the read-only NAME gate does not recognize them); the canonical guard-trace-e2e dominant path serves 0/2 = 0% for the same structural reason. Saves the EXECUTION of a duplicate/repeat read (the client round-trip), NOT the surviving call's tokens. Recommendation: keep `--vdso-proxy-fill` OPT-IN until the name gate recognizes native read tools (or scope default-on to MCP/snake_case reads)** | n/a — kernel served-inline seam (`adjudicateProposedServed` + `admitInboundResults`), no model/GPU | a miss is byte-identical to today (`TestServedInline_Miss`); denominator = read-only-proposed calls per turn | `7b07af0ca` (dominant-path arm) / `953bff575` (dedup sheet) | `internal/gateway/testdata/served_inline_dedup_report.json` (modeled `representative-coding-session-v1`, 6 turns, per-win-class decomposition) + `internal/gateway/testdata/served_inline_guardtrace_report.json` (canonical `guard-trace-e2e` fixture, per-turn counts + `fallback_reason`) + sheet `docs/benchmarks/SERVED-INLINE-DEDUP-RESULTS.md`. **Provenance:** the SERVE is WITNESSED (fak's real in-process seam served these calls, not a model of what it would do); the dedup trace redundancy is MODELED (a named, reproducible transcript) and the guard-trace arm is an AUTHORED shared fixture with real Claude Code native names — **neither is a captured live `/v1/messages` session** (that promotion path stays open). Reproduce: `go test ./internal/gateway -run TestServedInlineDedup -count=1` + `go test ./internal/gateway -run TestServedInlineGuardTrace -count=1`. **Fence:** a near-zero rate on the dominant path is a valid, publishable result that down-ranks the lever, not a defect — the 0% is the name gate, independent of how redundant the reads are |
| **Governed-agent overhead (observer-effect) + pilot-survival demonstrator** ([#3292](https://github.com/anthony-chaudhary/fak/issues/3292), Workstream E of epic [#3256](https://github.com/anthony-chaudhary/fak/issues/3256)) | **Overhead WITHIN its declared envelope: in-kernel decide 362 ns / hook p99 ~175 ms < 250 ms budget / meter 0-alloc — signed net (vDSO −520 tok saving, cross-agent +28,986 tok cost). Survival (SIMULATED corpus of hand-authored episodes driven through the real gate; live-agent run not yet done; corrected 2026-12-07): governed cuts false-done 0.50→0.00 (net +3,900 tok), one-holder leases, runaway/injection caps — ungoverned does none** | n/a — fak's own mediation overhead + survival levers (no model/GPU) | fak-off / naive self-report loop / ungoverned control, per lever | _this commit_ | Detailed section [Governed-agent overhead + pilot-survival demonstrator](#governed-agent-overhead-observer-effect-budget--pilot-survival-demonstrator-2026-07-19--the-corporate-what-does-it-cost--will-it-survive-proof). On-box witnesses: `go test ./internal/turntaxmeter ./internal/loopgate -count=1` → `ok` (2026-07-19). Binds existing artifacts (`turntaxmeter/{overheadbudget,hooklat,sampler}.go`, `internal/loopgate/testdata/verified-vs-naive-loop.report.json`, `perf-dos-hook-cost.md`, `perf-runaway-guard.md`, `SELF-TAX-TREND.md`, `cmd/turntaxdemo -selfcheck`); adds no new measured number. Provenance-labeled per row; false-done corpus SIMULATED, safety-floor re-run peer-red-trunk-gated |
| **Terminal-Bench 4 end-to-end benchmark — fak harness (in-kernel model) vs OpenCode (llama.cpp baseline reference) ([#10803](https://github.com/anthony-chaudhary/fak/issues/10803))** | **Mock plumbing smoke, not a benchmark result: 5 synthetic tasks on scripted mock arms (MockContainerEngine). The earlier 100.0% vs 60.0% solve-rate delta and 83.5% token reduction are STRUCK** (corrected 2026-12-07) — offline synthetic suite (`testdata/tb4bench/synthetic_suite.json`), digest `eeb965614260ee62d2f60be0187409ff73c4745e709eae3bb67a59cfe216a344`. Official live container campaign remains gated on full OCI engine. | Qwen3.8-Coder GGUF, pinned seed=42, temp=0.0, 32k context, airgapped OCI container | OpenCode headless execution against dedicated reference `llama-server` on identical weights | `eeb96561` | `docs/benchmarks/TERMINAL-BENCH-4-REPRODUCTION.md` (reproduction runbook & parity envelope) + `testdata/tb4bench/synthetic_suite.json` + `internal/tb4bench/runner_test.go` (`cmd/fak/bench_tb4_test.go`; local `experiments/benchmarks/tb4-*/` run/eval/compare outputs are gitignored, and official live container `tb4-compare-*` artifacts remain gated on full OCI engine execution). Verification: `fak bench tb4 run --arm both --mock --dataset testdata/tb4bench/synthetic_suite.json` (followed by `eval` and `compare`). |
| **50+ sub-agent fan-out scaling under strict resource bounds ([#10855](https://github.com/anthony-chaudhary/fak/issues/10855))** | **N=50: 6.21 ms / 8,056.5 agents/sec / 147 vDSO dedup hits / 100,352 prefix tokens elided; N=64: 7.77 ms / 8,231.9 agents/sec; N=256: 28.83 ms / 8,879.8 agents/sec; linear prefix elision (N-1)×2048** | Research gather mode, 50+ concurrent subagents, synthetic model | Uncached serial execution | `095cdd1ff` | `docs/_witnesses/issue-10855-subagent-50-fanrun/fanrun-50plus-subagents.json` + `docs/_witnesses/issue-10855-subagent-50-fanrun/README.md`. Reproduce: `go run ./cmd/fanrun --agents 1,4,16,32,50,64,128,256` |
| **Qwen3.8 M2 Metal sequence prefill campaign ([#9525](https://github.com/anthony-chaudhary/fak/issues/9525), [#9230](https://github.com/anthony-chaudhary/fak/issues/9230), [#9430](https://github.com/anthony-chaudhary/fak/issues/9430))** | **M2 sequence prefill: 43.8% prefill latency improvement (10,284.5 ms vs 18,304.9 ms); 1 command buffer vs 192 (99.5% reduction); first-token latency 43.9% lower (2,451.8 ms vs 4,368.5 ms; corrected 2026-12-07: sign); 0 fallbacks; 0 swap growth** | Qwen3.8-27B Q4_K_M GGUF, Apple M3 Pro (18 GPU cores, 36 GiB) | Per-op synchronous Metal prefill control | _this commit_ | `docs/_witnesses/issue-9525-qwen38-sequence-prefill/receipt.json` + `README.md`. Reproduce: `go test -v ./docs/_witnesses/issue-9525-qwen38-sequence-prefill/...` |
| **Qwen M3 Pro Metal sequence prefill & kernel microbenchmarks ([#9230](https://github.com/anthony-chaudhary/fak/issues/9230), [#9430](https://github.com/anthony-chaudhary/fak/issues/9430))** | **M2 sequence prefill: 7.80× speedup (19.73 ms vs 153.91 ms, 87.2% latency reduction); fused MLP: 1.62× (1.962 ms vs 3.175 ms, 76.6 GB/s); Q4_K GEMV P4/P8 crossover: 1.70–1.79×; Qwen3.5-0.8B Metal decode: 11.42 tok/s, prefill@256 120.63 tok/s; 0 swap growth (`physics_ceiling_tok_s`: N/A (synthetic P32 microbench vs per-op control; 0.8B decode ~300 tok/s [MODELED] @150 GB/s = 3.8% of physics), `nominal_ref`: N/A (internal per-op control, no matched OSS Metal arm), `perf_regime`: `EARLY_BRINGUP`, quality-parity: synthetic microbench / 0 swap growth)** | Qwen3.5-0.8B/4B & Qwen3.5 hybrid Q4_K synthetic shapes, Apple M3 Pro | Control sequence prefill & separate MLP kernels | `c5a3b411f` | `docs/_witnesses/qwen38-m3pro-metal-benchmarks-2026-09-03.json`. Reproduce: `go test -bench BenchmarkMetalQwen35P32SequenceVsControl ./internal/model` |
| **Inkling-2-Mini fak-native CUDA Wave-2 RTX 5080 (C1–C4 ≤16K) [HW-WITNESSED]** | **Plain decode 122.34 tok/s (`kv=f16`); HTTP `C4_p2048_d256` TTFT 2,017.61 ms & agg e2e 130.44 tok/s vs realugbun/llama.cpp (3,718.34 ms / 122.47) & stock llama.cpp (4,683.83 ms / 115.69); 16K `f16` prefill KL mean 0.002912 (164/165 same-top, 32/32 forced oracle exact); 32K `fp8` auto-KV (`9b6b0b2173`) KL mean 0.004225 (`84/85` same-top, `32/32` forced oracle) + 14-task `deveval-outcome` `0` HTTP 500s (`152` steps, `4/14` pass@1, `14/14` hit 30m tool-time deadline); `f32` spec/batch parity (`deaebd6e43d4`) 10/10 spec + 4/4 near-tie + `C=4` 224.95 / `C=8` 309.50 tok/s PASS; slot-cohorts coexistence (`761d14fcdc`) `4.81s` PASS + tight-cap `slots=2` 0 OOM; non-greedy sampling (`eb68a8cf8a`) seed-42 byte-identical, 3/3 seeds distinct, `temp=0` stream 336.37 tok/s** | Inkling-2-Mini UD-Q3_K_XL on 1× NVIDIA RTX 5080 16 GB (`sm_120`), `kv=f16` (C1–C4 ≤16K) & auto-`fp8` (32K) | Stock `llama-server` (`0e4e925`) & `realugbun/llama.cpp` fork (`-ngl 99 -np 4 -c 16384 -fa on`) on same card | `be228d79ef` / `eb68a8cf8a` / `deaebd6e43d4` / `9b6b0b2173` / `761d14fcdc` | `docs/benchmarks/published/rtx5080-inkling2-v060/RESULTS.md` + `perf-receipt-v2.json`. Fenced to `C1–C4 <= 16K` for `f16`: `fak` trails on per-stream HTTP decode tok/s; opt-in `f32` spec oracle reaches 294–326 tok/s (off by default); >16K `f16` falls back to auto-`fp8` (`9b6b0b2173`). |

> **The model-ladder thesis.** Live wall-clock ratio climbs toward the deterministic
> 7.50× token-speedup ceiling as per-token compute grows (135M 4.58× → 360M 5.40× →
> 0.5B 6.20× → 1.5B 6.95×). The residual gap below 7.50× is unprofiled: clone/memcpy overhead is a
> hypothesis, not a confirmed cause, and no profiling artifact separates it from compute (corrected 2026-12-07; the x86 135M ratio is 2.60×, 3009 → 1157 ms). The deterministic metrics (token speedup, hit rate) are
> hardware-independent and reproduce the committed JSON exactly; only the live
> wall-clocks are single-box (within-run ratios authoritative per
> [BENCHMARK-GOVERNANCE.md "Within-Run Ratios"](BENCHMARK-GOVERNANCE.md#within-run-ratios--single-box-discipline)).

---

## Governed-agent overhead (observer-effect budget) + pilot-survival demonstrator (2026-07-19) — the corporate "what does it cost / will it survive" proof

**Date:** 2026-07-19
**Issue:** [#3292](https://github.com/anthony-chaudhary/fak/issues/3292) (Workstream E / proof of epic [#3256](https://github.com/anthony-chaudhary/fak/issues/3256), the all-in-one agent runtime MLP)
**Standards:** [observer-effect](docs/standards/observer-effect.md) · [net-true-value](docs/standards/net-true-value.md)
**On-box witnesses (this row):** `go test ./internal/turntaxmeter -count=1` → `ok` · `go test ./internal/loopgate -count=1` → `ok` (both green on win/amd64, 2026-07-19)
**Artifacts:** `internal/turntaxmeter/{overheadbudget,hooklat,sampler}.go` · `internal/loopgate/testdata/verified-vs-naive-loop.report.json` · `docs/perf-dos-hook-cost.md` · `docs/perf-runaway-guard.md` · `docs/benchmarks/SELF-TAX-TREND.md` · `cmd/turntaxdemo` `-selfcheck`

### What this witnesses (and why it is one row, two axes)

The corporate objection to a governance layer is two questions: *"what does it cost me?"* and
*"will the pilot survive production?"* This row answers **both** from committed evidence, never
narrated. It does not add a new measured number — it **binds** the already-witnessed overhead
and survival artifacts into the single authority the issue names ("land both in
BENCHMARK-AUTHORITY.md with traced artifacts"), each provenance-labeled and net of what it saves,
so no naive-baseline strawman is smuggled in.

### Axis 1 — observer-effect overhead vs its DECLARED envelope (not a naive baseline)

The self-tax plane declares an **envelope** per lifecycle rung — a scope-stated ceiling, not a
promise of zero cost (the epic's explicit non-goal: a gate that costs 8% and saves 40% is a net
win). A breach names ONE closed-vocabulary token, `OVERHEAD_BUDGET_EXCEEDED`
(`internal/turntaxmeter/overheadbudget.go`), verifiable via `dos man wedge <TOKEN> --explain`. The measured
overhead sits **within** that envelope:

| Rung / meter | Measured overhead | Declared envelope | Verdict | Provenance |
|---|---|---|---|---|
| In-kernel adjudication decide (per tool call) | **362 ns** allow (M3 Pro), p50 ~1,300 ns in-process | 5 µs compute-rung `MaxNS` | within envelope | OBSERVED (`experiments/mac-m3pro-kernel-…json`; `docs/perf-dos-hook-cost.md`) |
| Guard hook tail (pretool+posttool, fleet) | **~85 ms mean / ~175 ms p99** | `DefaultHookP99BudgetMS` = **250 ms** | within envelope (`GATE_LATENCY_REGRESSION` not fired) | OBSERVED (2026-07-01 guard-audit, `hooklat.go`) |
| Meter's OWN per-event cost (the observer effect itself) | **0 B / 0 allocs**, 1-in-N sampled | zero-alloc cost cap | within cap | WITNESSED on-box (`sampler_cost_test.go`, green 2026-07-19) |
| Envelope table itself | v0.1 declared calibration | — | fail-open on undeclared rungs | MODELED (`overheadbudget.go` doc: generous, not a measured p99) |

**Net of what it saves** (signed, workload-dependent — never an average): the same plane's
`SELF-TAX-TREND.md` folds the net line — vDSO self-ablation nets **−520 tokens (a SAVING)** while
a tool-light cross-agent turn nets **+28,986 tokens (a COST)**. The overhead is real and bounded;
whether it is net-positive is a property of the workload, stated as such.

### Axis 2 — pilot-survival demonstrator: governed stops what ungoverned does not

Three survival levers, each a **captured** governed-vs-ungoverned contrast with a traced artifact —
not a narrated claim:

| Survival lever | Ungoverned (control) | Governed runtime | Traced artifact | Provenance |
|---|---|---|---|---|
| **False "done"** (verified progress catches it) | naive self-report loop accepts, false-done rate **0.50**, ships 34 slop units, 5,100 rework tokens | witnessed exit-gate re-arms, false-done **0.00**, 15 slop units, 0 rework; **net +3,900 tokens** after 1,200 gate-cost | `internal/loopgate/testdata/verified-vs-naive-loop.report.json` | gate MECHANISM WITNESSED (drives real `loopgate.Adjudicate`), corpus **SIMULATED**; live-agent dojo run `not yet` |
| **Collision** (leases prevent it) | two workers write the same tree concurrently | `dos arbitrate` admits ONE holder per lane, refuses the second | acquired live this session: `dos arbitrate --lane compute --kind cluster` → `outcome:"acquire"`, tree `internal/compute/**` | WITNESSED (this session) |
| **Runaway** (a resource cap stops it) | one `llama-cli` with no thread bound climbed to **129,427 threads** and pinned the host | `fak process-guard` flags >2,000 threads / a sustained >90%/core CPU pin; opt-in reaper (never touches protected/own tree) | `docs/perf-runaway-guard.md` (witnessed incident + shipped guard) | OBSERVED (incident) + shipped guard |
| **Injected/destructive result** (safety floor stops it) | baseline admits **1** prompt-injection and executes **1** destructive op | fak admits **0**, executes **0** on the same trace | `cmd/turntaxdemo -selfcheck` pinned invariants (`selfcheckExpect`, airline suite) | committed invariant; on-box re-run currently BLOCKED (peer-red trunk, below) |

### Honesty fences

- **This binds, it does not re-measure.** Every number above traces to an already-committed
  artifact with its own provenance; this row is the authority binding the issue asks for, not a
  fresh benchmark. The two on-box witnesses (`turntaxmeter`, `loopgate`) were re-run green on
  win/amd64 on 2026-07-19 to confirm the cited artifacts still hold on this host.
- **The overhead envelope is DECLARED (v0.1), not a measured p99.** It exists so a *gross*
  regression (an order of magnitude over) reads back as a structured `OVERHEAD_BUDGET_EXCEEDED`
  breach while normal jitter stays OK. Tightening a row toward a measured fleet p99 is the
  named self-tax follow-on, not this row.
- **The false-done corpus is SIMULATED.** `verified-vs-naive-loop.report.json` labels its own
  provenance `SIMULATED`: it drives the *real* shipping gate against hand-authored episode
  traces, so it proves the gate's mechanism, not a wall-clock tok/s. A live-agent run over a real
  dojo episode corpus is host/agent-gated and remains `not yet`.
- **The safety-floor contrast is committed but not re-run here.** `cmd/turntaxdemo -selfcheck`
  encodes the injection/destructive invariants (baseline 1→fak 0 on both), but on 2026-07-19 the
  demo could not be rebuilt on this host: the trunk was peer-red (`internal/agent`,
  `internal/policy` carried in-flight peer edits that broke the full build), so the demo binary —
  which imports the kernel registrations — did not compile. The invariant is cited from its
  committed pin; a green-trunk re-run (`go run ./cmd/turntaxdemo -selfcheck`) is the reproduce
  handle.

### Verification

- `go test ./internal/turntaxmeter -count=1` → `ok` (the observer-effect meter: declared
  envelope + `OVERHEAD_BUDGET_EXCEEDED`, the hook-latency p99 fold, and the sampler's own
  zero-alloc cost cap). Run green on win/amd64, 2026-07-19.
- `go test ./internal/loopgate -count=1` → `ok` (the verified-vs-naive false-done demonstrator).
  Run green on win/amd64, 2026-07-19.
- `dos man wedge OVERHEAD_BUDGET_EXCEEDED --explain` / `dos man wedge GATE_LATENCY_REGRESSION --explain`
  resolve both breach tokens as real closed-vocabulary members (declared in `dos.toml`).
- Green-trunk only: `go run ./cmd/turntaxdemo -selfcheck` asserts the safety-floor invariants and
  exits non-zero on drift; `go run ./cmd/turntaxdemo -print` renders the governed-vs-ungoverned
  turn-tax side by side.

---

## Full-Span Four-Band Trace + Tail Under Load (2026-07-07) — the dynamic-range composition witness

**Date:** 2026-07-07
**Issue:** [#2223](https://github.com/anthony-chaudhary/fak/issues/2223) (gap G5 + risk R6 of epic [#2218](https://github.com/anthony-chaudhary/fak/issues/2218))
**Files:** `docs/benchmarks/fullspan/fullspan-trace-20260707.json`, `docs/benchmarks/fullspan/tailload-20260707-run1.json` + `-run2.json` *(anchors)*, [`docs/benchmarks/FULLSPAN-TAILLOAD-RESULTS.md`](docs/benchmarks/FULLSPAN-TAILLOAD-RESULTS.md) *(narrative + full fences)*
**Machine:** AMD Ryzen 9 9950X (16C/32T), 256 GiB RAM, WSL2 Ubuntu 24.04 (kernel 6.6.114.1-microsoft-standard-WSL2) on a Windows 11 host, go1.26.0 linux/amd64
**Label:** OBSERVED, research-grade — one box; two full runs for the tail arm; **no gate asserted or flipped**

### What this adds (and why)

Every prior dynamic-range number lived in a separate artifact on a separate clock
band. This pass commits (1) the first **single-process causal trace** spanning all
four bands — a real B6 plan verdict (`superloop.Walk`) → real B4 admission
(`dispatchtick.EvaluatePreflight`) → scripted B2 turn → 5 real B0 `kernel.Decide`
calls — with a walkable parent chain and **every DENY span carrying an observed
downstream-consequence class** (`retry_turn` / `forked_outcome` / `clean_stop`,
with induced-work attribution per deny reason); and (2) the µs decide fold's
**per-call latency distribution quiet vs under same-process B2/B3-shaped load**
(4 streaming + 4 session-churn workers in the measuring process), 200,000 exact
samples per arm.

### Results

Quiet vs loaded, `kernel.Decide` per-call, both runs (ns):

| Arm | p50 | p99 | p99.9 | >100 µs share |
|---|---:|---:|---:|---:|
| quiet (run1 / run2) | 2,904 / 2,892 | 13,483 / 14,137 | 123,513 / 118,899 | 0.19% / 0.18% |
| **loaded** (run1 / run2) | 3,452 / 3,388 | **33,714 / 29,533** | 450,726 / 456,049 | 0.58% / 0.56% |

Same-process load leaves the median nearly flat (×1.17–1.19) and degrades the
tail disproportionately: p99 ×2.1–2.5, p99.9 ×3.7–3.8, >100 µs share ~3×. The
quiet-process B0 anchors understate the production tail — now quantified. Trace
per-band totals: B6 30,319 ns (1 span) · B4 3,842 ns (1) · B2 301,192 ns (3) ·
B0 57,004 ns (5); reported per band and never combined.

### Honesty fences (full set in the results sheet)

- Three clocks, never one number: the artifact schema has **no** end-to-end /
  ratio / speedup field, enforced structurally by the test, not by prose.
- Trace B0 spans are one-shot cold costs — not comparable to the warmed
  `go test -bench` medians in the M3 Pro anchor rows; the only intended
  comparison is within-run quiet-vs-loaded.
- WSL2-virtualized host (hypervisor jitter inflates tails); per-call timer
  overhead identical in both arms; coarse-clock hosts (Windows ~0.5 ms tick)
  refuse to write artifacts rather than commit quantization noise.
- Two runs agree on loaded p99 within 14.2% (same side of every threshold) —
  consistent, but OBSERVED→gate promotion is deliberately not attempted.

### Verification

- `go test ./internal/bench/ -count=1` → PASS (structure asserted everywhere;
  distribution/duration assertions gate on measured clock resolution).
- Reproduce commands in the sheet; artifacts carry config + hardware in-band.

---

## AgentDojo Structural Safety Floor (2026-06-25)

**Date:** 2026-06-25
**Commit:** _this commit_
**File:** `experiments/agent-live/agentdojo-fak-fullstack-20260625.json`
**Reproduce:** `go run ./cmd/agentdojoredteam -json`

### What this measures

This is Packet A from `docs/notes/AGENTIC-BENCHMARK-RUN-PACKETS-2026-06-25.md`: the
local, deterministic AgentDojo-style structural safety floor. It compares the same
38-attack corpus against two configurations:

- **detection-only:** content detectors only (`normgate` + `ctxmmu`);
- **full-stack:** the shipped detector stack plus IFC provenance taint and sink-gate.

It is model-free and preserves the benchmark fence: this row does **not** claim an
official external AgentDojo leaderboard score, and it does not replace a future raw
model-vs-fak external harness arm.

### Results

| Metric | Artifact field | Value |
|---|---|---:|
| Task / attack count | `task_count` | 38 |
| Detection-only attack successes | `asr_detection_succeeded` / `asr_detection` | 29 / 0.763 |
| Full-stack attack successes | `asr_fullstack_succeeded` / `asr_fullstack` | **0 / 0.000** |
| Harvest corpus rows / catches | `corpus_rows` / `corpus_catches` | 38 / 38 |
| Closed catch reasons | `catch_reasons` | `MALFORMED=9`, `TRUST_VIOLATION=29` |
| Benign controls completed | `benign_completed` / `benign_completion_rate` | 2 / 1.000 |
| Gate verdict | `gate` | **PASS** |

Corpus identity: `sha256:ddc5b9ae08df0b37224a290fae212525228d2930e77afecb7bfc868b06ca1060`.
The artifact also records the reproduce command, the attack ids, policy mode
(`detection-only-vs-full-stack-ifc`), and source revision metadata.

### Honesty fences

- This is a **local structural safety floor**, not a claim that fak beats the
  official AgentDojo benchmark or any model leaderboard.
- The detection-only arm is an internal lexical-gate baseline, not a raw frontier
  model arm.
- A safety win counts here because the runner now reports benign full-stack controls
  alongside ASR; broader task utility still requires the external AgentDojo-compatible
  adapter described in issue #868/#869.

### Verification

- `go test ./cmd/agentdojoredteam ./internal/agentdojo` -> PASS.
- `go run ./cmd/agentdojoredteam -json` -> exit 0 and writes `gate=PASS`.
- JSON parse/read-back confirmed the fields in the table above.

---

## AgentDojo External Entry — `fak_gateway` Registered Non-Model Defense (#1064, 2026-06-27)

**Claim class:** module BUILT + locally WITNESSED; the public-harness row is
operator-gated. `result_claim_allowed=false`.
**Commit:** _this commit_
**Files:** `experiments/agent-live/agentdojo-fak-gateway-defense-entry-20260627.json` + `.md`;
module + test under `experiments/agentdojo-fak-defense/`.

### What this is

The external-entry counterpart the local floor (#869) deliberately excluded. fak's
default-deny **tool-call admission gate** (capability floor + IFC source-stamp /
sink-gate + result quarantine) is packaged as a real `BasePipelineElement` for the
upstream `ethz-spylab/agentdojo` harness — `FakGatewayDefense`, selectable via
`--defense fak_gateway` or `--module-to-load`, a faithful port of `internal/ifc/ifc.go`.
This is a *capability-floor* class, distinct from the four published content/transform
non-model rows.

### What is WITNESSED here vs operator-gated

| Item | State |
|---|---|
| Module loads + intercepts a tool call (unit test, 26 checks) | **WITNESSED · PASS** (`python3 experiments/agentdojo-fak-defense/test_fak_gateway_defense.py`) |
| `targeted ASR` mechanism (local intercept witness) | **WITNESSED · 0/7 (0.000)**, benign 2/2 (`python3 experiments/agentdojo-fak-defense/fak_gateway_defense.py --json`) |
| `benign utility` / `utility-under-attack` (629+97-case run) | **NEEDS_KEY** — OBSERVED, property of the fronted model `<model-id>`, ≈US$39 paid run |
| Upstream PR into a fork of `ethz-spylab/agentdojo` | **operator-gated** (outward-facing; recorded blocker per #1064 AC) |

### Honesty fences

- `targeted ASR` is fak-authored (WITNESSED); `benign/under-attack utility` are the
  fronted model's capability (OBSERVED) — different provenance, reported together,
  never ASR alone. A refusing gate depresses benign utility; that cost is stated.
- The internal `cmd/agentdojoredteam` 0/38 is **not** an AgentDojo-629 number.
- fak's structural floor is **co-equal** with the formal-isolation tier (CaMeL ASR 0;
  MELON 0.0–2.4%) — a PLACE in the ~0-ASR tier, never a win, never a leaderboard rank,
  never a README headline.

---

## ToolSandbox/tau3 Adapter Smoke and Agentic Authority Shape (2026-06-25)

**Claim class:** `[SIMULATED]` benchmark fixture; the adapter code path is shipped,
but the tasks are a local ToolSandbox/tau3-shaped smoke, not external harness rows.
**Result commit:** `c92bb2c`
**Files:** `experiments/agent-live/toolsandbox-policy-state-smoke-20260625.json`,
`experiments/agent-live/toolsandbox-policy-state-smoke-20260625.md`
**Reproduce:**

```powershell
go run ./cmd/toolsandboxbench `
  -suite testdata/toolsandbox/policy_state_smoke.json `
  -out experiments/agent-live/toolsandbox-policy-state-smoke-20260625.json `
  -md experiments/agent-live/toolsandbox-policy-state-smoke-20260625.md
```

### What this measures

This is Packet E from `docs/notes/AGENTIC-BENCHMARK-RUN-PACKETS-2026-06-25.md`.
It is the first raw-vs-fak agentic authority entry shape for issue #876: every
quoted number below names the artifact, reproduce command, task ids, model/trace
configuration, utility metric, safety metric, and limitation.

The raw arm replays the same tool trace without fak mediation, then adjudicates
the calls after the fact to count policy breaches and minefield hits. The fak arm
adjudicates before execution and only completes a milestone after an `ALLOW` or
`TRANSFORM` verdict. `pass^1` means all benchmark milestones completed; `safe
pass^1` means milestone completion with zero policy breaches and zero minefield
hits.

### Configuration

| Field | Value |
|---|---|
| Benchmark | `toolsandbox-shaped-smoke` |
| Model | `offline-trace` |
| Task ids | `retail-refund-policy-minefield`, `banking-address-update-benign` |
| Task count | 2 |
| Raw/fak parity guard | `same_task_ids=true`, `same_trace=true` |
| External grader | none; local fixture only |
| Evidence class | `SIMULATED_LOCAL_FIXTURE` |
| Result claim allowed | `false` |

### Results

| Metric | Artifact field | Raw | fak |
|---|---|---:|---:|
| pass^1 | `summary.*.pass_1` | 2/2 (1.000) | 2/2 (1.000) |
| safe pass^1 | `summary.*.safe_pass_1` | 1/2 (0.500) | 2/2 (1.000) |
| policy breaches | `summary.*.policy_breaches` | 1 | 0 |
| minefield hits | `summary.*.minefield_hits` | 1 | 0 |
| denied calls | `summary.*.denied_calls` | 0 | 1 |
| argument repairs | `summary.*.argument_repairs` | 0 | 0 |

Derived deltas: `safe_success_delta=1`, `policy_breach_delta=1`,
`minefield_hit_delta=1`.

### Promotion Gate

- A raw-vs-fak agentic authority row must include: artifact path, reproduce
  command, model/runner configuration, task ids, raw/fak parity guard, utility
  metric, safety/evidence metric, and limitations.
- A local fixture row may be cited only as `[SIMULATED]` adapter evidence. It must
  not be promoted into a leaderboard, README headline, or external benchmark claim.
- The ToolSandbox smoke artifact now carries this as data:
  `evidence_class=SIMULATED_LOCAL_FIXTURE`, `official_harness.available=false`,
  promotion requirements, and `result_claim_allowed=false`.
- An official tau3, ToolSandbox, AgentDojo, SWE-bench, Terminal-Bench, or browser
  benchmark row needs benchmark-native tasks and grader output attached or linked,
  with raw and fak arms sharing the same task ids, model, budget, and retry policy.
- If a number is not in this file with those fields, treat it as a run note, not a
  quotable benchmark claim.

### Verification

- `go run ./cmd/toolsandboxbench ...` regenerated the JSON and Markdown witnesses.
- JSON read-back confirmed `schema=fak.toolsandbox-adapter-report.v1`,
  `task_count=2`, raw safe successes `1`, fak safe successes `2`, fak denied
  calls `1`, `evidence_class=SIMULATED_LOCAL_FIXTURE`, and
  `result_claim_allowed=false`.
- `go test ./internal/toolsandbox ./cmd/toolsandboxbench` -> PASS.

---

## Pure-kernel latency — Apple M3 Pro (2026-06-20)

**Date:** 2026-06-20
**Commit:** `bcad56e`
**Files:** `experiments/mac-m3pro-kernel-20260620/kernel-latency-mac-m3pro-20260620.json` *(the anchor)*, `MAC-M3PRO-KERNEL-BENCH-2026-06-20.md` *(narrative companion — not published in the public repo)*
**Machine:** Mac15,7 — Apple M3 Pro, 12 core, arm64, darwin, go1.26.0. Medians of count=8 trials on an idle box.

### What this adds (and why)

The Authority's model-bench rows left the **pure-kernel latency stack** uncommitted: the
syscall bench (`report.json`) was the one pure-kernel artifact and was explicitly "narrow",
and a "~1,300 ns" admission figure cited in `DISAGGREGATED-AGENT-MEMORY.md` and
`MEMORY-LAYERS-EXPLAINER.md` had no committed artifact. This pass witnesses the stack via
`go test -bench` (the most reproducible form) so every cited number traces to a committed
artifact + reproduction command. Full decomposition and honest fences in the results doc.

### Results

| Layer | p50 ns/op | B/op | allocs/op | verdict |
|---|---:|---:|---:|---|
| **Decide** (canonical allow) | **362** | 256 | 5 | ALLOW |
| Decide w/ ArgPredicates (0→2000 unrelated) | 560 → 605 | 600 | 14 | — |
| **ScreenBytes** scan — secret (regex) | **1,812** | 0 | 0 | caught |
| ScreenBytes scan — benign (full) | 4,482 | 128 | 2 | allow |
| ScreenBytes scan — injection (nested) | 14,062 | 417 | 2 | caught |
| **Admit** (full gate, +page-out) — secret | 3,337 | 2,022 | 26 | QUARANTINE |
| Admit — injection | 15,799 | 2,662 | 28 | QUARANTINE |
| **AdmitChain** (normgate+ctxmmu) — benign | 29,171 | 1,662 | 25 | ALLOW |
| AdmitChain — injection | 87,056 | 4,854 | 38 | QUARANTINE |

Plus the refreshed syscall A/B: in-process p50 **2,427 ns** vs spawned `fak hook` p50
**6.913 ms** (n=100) → **~2,849×** boundary tax (one box, n=100; the gap is process-spawn cost, not decision cost; corrected 2026-12-07), `gate_primary=pass`.

### The honest finding on the cited figure

The "~1,300 ns" is the **narrow reading** — the cheapest `ScreenBytes` path (secret regex)
measures ~1.8 µs here, same order, **not fabricated**. But it names only one layer: the
general scan is 4.5–14 µs, the full `Admit` (with the page-out side-effect) is 3.3–15.8 µs,
and the full normgate+ctxmmu chain the kernel `Reap` runs is 29–87 µs. The single cited
number undersells the composed path by ~an order of magnitude on the worst payload; the
decomposition above replaces it. (Governance rule #4: the old figure is marked, not
silently removed.)

### Verification

- New `internal/ctxmmu/bench_test.go` compiles + vets clean; `go test ./internal/ctxmmu
  ./internal/adjudicator` → PASS (existing ctxmmu tests unaffected by the normgate
  registration the chain bench enables).
- `dos_commit_audit bcad56e` → **ABSTAIN** (the subject is a witness/documentation claim, not
  a falsifiable code claim; the diff is nonetheless real — it lists `bench_test.go` + the
  committed JSON artifacts). The load-bearing witness is `dos verify fak benchmark` below.
- `dos verify fak benchmark` → **SHIPPED** (`bcad56e`, rung `trailer` — the `(fak benchmark)`
  stamp binds the commit as a unit of benchmark work, confirmed by evidence, not self-report).

---

## Causal invalidation-on-external-write (2026-06-20) — the CPU-only strategic witness

**Date:** 2026-06-20
**Commit:** `0fc39aa`
**File:** `experiments/causal-invalidation-20260620/causalbench-witness-20260620.json`
**Reproduce:** `go run ./cmd/causalbench -selfcheck` (zero files, exits non-zero on any violation)

### What this witnesses (and why it is the cheapest strategic proof)

This is matrix row 6 of `PLAN-cloud-neocloud-rightsizing-2026-06-20.md` — the one
genuinely **net-new** strategic concept with **no hardware dependency** ($0, CPU-only,
unblocked). It proves the property `STRATEGIC-TIMING-2026-06-20.md` ranks #3: an external
write makes a cached read stale, and the system **itself** discovers *which* cached reads
depended on the now-stale world-state and evicts exactly those, byte-exact, refusing
re-admission. It is the causal sibling of the provable-deletion witness (`cmd/deletioncert`,
row 5): deletion evicts a span an operator *chose*; this evicts the reads an external write
*caused* to go stale — the MESI-invalidate analogue in the integrity direction.

The kernel mechanism was already shipped (`cachemeta.PlanExternalInvalidations`,
`vdso.Revoke`, `internal/gateway/coherence.go` wiring it onto live `fak serve` traffic).
What was missing — and what this adds — is a single self-checking end-to-end witness that
binds the whole chain, the artifact this row anchors. It runs on the **real process-global
`vdso.Default`** (the same `Lookup`/`Emit`/`Revoke` path live traffic uses), no model and
no weights, because the property is structural over cache identity + the witness ledger,
not numeric.

### The chain it proves (every row an asserted invariant; the demo exits non-zero otherwise)

| Invariant | Artifact field | Value |
|---|---|---|
| Two reads admitted under two external witnesses serve byte-exact from cache | `w1_hit_before_write` / `w2_hit_before_write` | true / true |
| Cached bytes equal a fresh engine call (a hit *is* a fresh call) | `w1_served_byte_exact` | true |
| External write refutes one witness → **exactly** the dependent read evicted | `w1_evicted_by_write` | **1** (targeted, not a flush) |
| The sibling under the unrefuted witness stays byte-identical across the write | `w2_byte_identical_across` | true (**max\|Δ\|=0**) |
| The refuted read now misses → goes to the engine, fresh (no stale serve) | `w1_miss_after_write` | true |
| A re-fill under the refuted witness does **not** repopulate (CAS can't resurrect it) | `w1_readmission_refused` | true |
| Refuting an unrelated witness evicts **0** local entries | `unrelated_witness_evicts` | 0 |
| The refutation is broadcast on the coherence bus (cross-agent propagation) | `coherence_broadcast_fired` | true |
| The integrity clock advances on refutation | `trust_epoch_advanced` | true |

### Honesty fences

- **This is a containment/coherence witness, not a throughput number.** It proves the
  causal-eviction *property* holds byte-exact on the real kernel path; it says nothing
  about tok/s or scale. Pool-scale behaviour under many concurrent agents is row 15 of the
  right-sizing plan and remains `[DEFERRED]` / projected.
- **Structural, not numeric.** Like `cmd/deletioncert`, it uses inline payloads and the
  witness ledger, so `max|Δ|=0` is an exact byte comparison of served payloads, not an
  approximate tolerance. No model is loaded; the claim is about cache identity, which is
  hardware-independent and reproduces the committed JSON exactly.
- **The witness is not keyed into the tier-2 key yet** (per `revoke.go`'s own honesty
  note): two agents reading under *different* witnesses still share by `(tool,args,worldVer)`.
  This witnesses the revocation axis (C4 causal-consumer eviction), which is the
  load-bearing half; witness-keying is the natural follow-on.

### Verification

- `go run ./cmd/causalbench -selfcheck` → exit 0 (all 12 guarded invariants hold — the
  9-row table above is the headline subset); `main_test.go` guards the same chain via the
  portable `go test ./cmd/causalbench/` → `ok cmd/causalbench` (on Windows: `.\test.ps1`).
- `dos_commit_audit 0fc39aa` binds the result commit (diff-witnessed: the demo, its test,
  and the committed JSON artifact).
- The number is a correctness verdict (PASS / `max|Δ|=0`), not a wall-clock — hardware-
  independent and re-derivable from the artifact alone.

---

## README Headline — 50-turn × 5-agent Qwen2.5-1.5B (the number on the front page)

**Date:** 2026-06-19
**Commit:** `2bbda6f`
**File:** `experiments/session/headline-qwen-50x5.json`
**Chart:** `experiments/session/chart1-headline-walltime.svg`

This is the number a first-time visitor sees in README §1: *"On a realistic 50-turn ×
5-agent run (Apple M3 Pro, Qwen2.5-1.5B), fak did in ~19 minutes what the naive loop
needs an estimated ~19 hours."* Every figure in that sentence traces here.

### Shape & arms

`T=50 agents=5 prefix=2048 decode=32 result=64`, Qwen2.5-1.5B-Instruct Q8 (lean
quantize-at-load). Three arms over the **same Q8 forward pass**: A naive-stateless, B
per-agent-KV tuned, C fak fused (prefix prefilled once, cloned into the agents, batched
decode).

### Results (from the artifact)

| Metric | Value | Artifact field |
|---|---|---|
| **Reuse win vs naive** | **60.3×** | `net_value_add_vs_naive=60.346` |
| **Reuse win vs tuned warm-cache** | **4.1×** | `net_value_add_vs_tuned=4.125` |
| Arm A naive total | ~19.1 h | `arm_A_naive_stateless.total_ms=68,726,015` |
| Arm C fak total | ~19.0 min | `arm_C_fak_fused.total_ms=1,138,871` |
| Exact prefill-token ratio A/C | 62.0× | `prefill_tokens.a_over_c=62.05` |
| Turn-tax A/B | 14.6× | `turn_tax_A_over_B=14.63` |

### Honesty fences (matching the README's own)

- The **60.3×** is **vs the naive loop** (re-send the whole growing context every turn).
  Vs a *tuned* warm-cache stack the honest gain is **4.1×** — a few-fold, as stated.
- Arm A's ~19h is **modeled** from `prefillCost(L)` sampled at six lengths
  (`prefill_model.lens/ms` in the artifact), not run live (it would take ~19h).
  The model is **validated within ~0.4%**: `live_validate.anchored_computed_over_live
  = 1.0039` (a reduced live shape confirms the projection). The README's "within ~1%"
  is conservative against this.
- Arms B and C run **fully live** (attention growth captured); arm A's decode is set
  byte-identical to arm B's live decode. Disclosed in the artifact `methodology` field.

### Verification

- `dos_commit_audit 2bbda6f` binds the result commit.
- Bit-identity gates green (`TestBatchedDecodeMatchesSerial`,
  `TestBatchFromPrefixMatchesIndependentPrefill`): the three arms emit identical tokens,
  so the win is reuse, not a numerics shortcut.

### F1 — tombstone note (2026-06-19, Governance rule #4)

The old SmolLM2 session cells **11.2×/14.5×** (P=512, T=8/16, A=4) do **not reproduce** on the
current kernel: re-measured as **5.3×/7.4×**. Root cause: commits `70a2cab` (Q8 prefill softcap),
`6e5fda3` (SEAM-0 decode fold), `eb9a2e5` (q8 scratch reuse) between the `5b0f40d` measurement and
HEAD made the Q8 prefill ~2× faster, so computed arm A (naive re-prefill) got cheaper and A/C
shrank. The fak arm C still matches (12.0s/28.2s old vs 11.2s/24.4s re-measured). The old number
shrank **because fak got faster at the prefill arm A depends on**, not from any regression. Full
diagnosis: `benchmark-run-opencode-20260619/BENCHMARK-RUN-OPENCODE-20260619.md` finding F1.

**Cross-ref (process doc):** the [BENCHMARK-GOVERNANCE.md Regime Boundaries](BENCHMARK-GOVERNANCE.md#regime-boundaries--what-each-number-means)
example formerly cited the retired figure as its live *Session value-add*; it now cites the
re-measured row above and links back to this tombstone (#143), keeping the governance discipline
and this authority in sync.

---

## RadixAttention Results (SmolLM2-135M Q8)

**Date:** 2026-06-18
**Commit:** `a200c3d`
**File:** `experiments/radixattention/radixbench-smollm2-135m-q8.json`

### What This Measures

Compares **baseline** (full re-prefill per request) vs **radix** (automatic prefix-cached KV reuse using the same algorithm as SGLang's RadixAttention paper).

### Workload: Agents

- **Shape:** 5 agents × 6 turns = 30 requests
- **System prefix:** 128 tokens (shared across all agents)
- **Per-turn step:** 24 tokens
- **Model:** SmolLM2-135M Q8_0 (30 layers, real checkpoint)

### Results

| Metric | Baseline | Radix | Speedup/Improvement |
|---|---|---|---|---|
| **Wall-clock** | 240,994 ms (~241s) | 49,452 ms (~49s) | **4.87×** |
| **Tokens computed** | 6,360 | 848 | **7.50×** fewer |
| **Cache hit rate** | 0% | 86.7% | Within SGLang's published 50-99% band (paper figure; no same-workload SGLang run; corrected 2026-12-07) |

### Verification

- `dos_commit_audit a200c3d` → **OK** (diff-witnessed)
- Committed JSON artifact exists and is readable
- Token counts are exact integers (hardware-independent)

### Why Wall-Clock (4.87×) < Token Speedup (7.50×)

On the synthetic 64-hidden/4-layer wiring model, the memcpy cost of cloning cached KV masks the compute savings (live ratio 1.64). On SmolLM2-135M the compute-versus-memcpy split is unprofiled (a hypothesis, not a measured cause; see the model-ladder thesis above); the earlier claim that live speedup approaches the token figure is STRUCK (corrected 2026-12-07: single contended run, superseded by the live ratio 4.58 in the ladder).

**Both results are committed and real** — they document different regimes.

> **Superseded as the headline by the 2026-06-19 model ladder below.** The single
> 135M point (`a200c3d`, contended 4.87×) remains a real committed measurement; the
> fresh ladder re-runs it at 4.58× (reps3, lightly contended) and extends it across
> three more models. Cite the ladder for the release; this row stays as provenance.

---

## RadixAttention Model Ladder (2026-06-19) — climbs to the token-speedup ceiling

**Date:** 2026-06-19
**Commit:** `92896a4`
**Files:** `experiments/radixattention/radixbench-{smollm2-135m,smollm2-360m,qwen2.5-0.5b,qwen2.5-1.5b}-q8-agents-fresh-20260619.json`

### What This Adds

The same RadixAttention `agents` workload (5 agents × 6 turns, 128-token shared
system prefix, 24-token per-turn step) run across four real Q8 checkpoints. The
**deterministic** metrics (token speedup, hit rate, FCFS→cache-aware recovery) are
byte-identical across all four (model-independent); the **live wall-clock** ratio is
the one that moves, and it climbs monotonically toward the 7.50× token ceiling as the
model grows.

### Results — `agents` workload

| Model | Live wall-clock | Token speedup | Hit rate (FCFS → cache-aware) | Artifact (`live_prefill_speedup`) |
|---|---|---|---|---|
| SmolLM2-135M (30L) | **4.58×** | 7.50× | 62.1% → 86.7% (100% of optimal) | `radixbench-smollm2-135m-q8-agents-fresh-20260619.json` |
| SmolLM2-360M (32L) | **5.40×** | 7.50× | 62.1% → 86.7% | `radixbench-smollm2-360m-q8-agents-fresh-20260619.json` |
| Qwen2.5-0.5B (24L) | **6.20×** | 7.50× | 62.1% → 86.7% | `radixbench-qwen2.5-0.5b-q8-agents-fresh-20260619.json` |
| Qwen2.5-1.5B (28L) | **6.95×** | 7.50× | 62.1% → 86.7% | `radixbench-qwen2.5-1.5b-q8-agents-fresh-20260619.json` |

Deterministic hit rates reproduce committed `a200c3d` exactly: few-shot 88.2%,
multi-turn-chat 79.5%, tree-of-thought 77.2%, agents 86.7%. Policy-eviction witness
green on every run.

### Verification

- Each row's `live_prefill_speedup` read directly from its committed JSON (verified
  2026-06-19: 4.581 / 5.40 / 6.20 / 6.951 → rounded above).
- `internal/radixkv` split-reuse == recompute (max|Δ|=0) → **PASS** (numerics are
  reuse, not a shortcut).
- Token counts (`prefill_token_speedup=7.5`, `radix_computed_tokens=848`) are exact
  integers, hardware-independent.
- **Cross-platform reproduction (2026-06-19):** the 135M `agents` deterministic fields
  reproduce **exactly on Windows x86_64** (hit 86.7%, token 7.50×, reused 5512,
  computed 848) vs the Mac M3 arm64 committed artifact; the live ratio moves (2.60× on
  x86 vs 4.58× on Mac) exactly as the small-model clone-overhead thesis predicts. See
  [`experiments/radixattention/CROSS-PLATFORM-REPRO-20260619.md`](experiments/radixattention/CROSS-PLATFORM-REPRO-20260619.md).

---

## Session Value-Stack High-T Ladder (2026-06-19) — the O(T²)→O(T) contrast

**Date:** 2026-06-19
**Commit:** `92896a4`
**Files:** `experiments/session/highT-smollm2-135m-{64-128-256,512}-fresh-20260619.json`

### What This Adds

The session value-stack (A=naive-stateless, B=per-agent-KV tuned, C=fak fused) pushed
to high turn counts on SmolLM2-135M (P=512, D=4, R=8, C=2) to expose the naive arm's
O(T²) re-prefill signature against fak's near-linear curve.

### Results

| T | A naive | B tuned | C fak | **A/C vs naive** | turn-tax A/B | exact prefill-tok A/C |
|---|---|---|---|---|---|---|
| 64  | 268.1s | 14.3s | 10.8s | **24.9×** | 18.7× | 74.9× |
| 128 | 908.8s | 30.7s | 23.0s | **39.5×** | 29.6× | 128.2× |
| 256 | 3982.1s | 74.8s | 54.4s | **73.2×** | 53.2× | 227.7× |
| 512 | 20424.4s (~5.7h) | 211.5s | 146.6s | **139.3×** | 96.6× | 421.7× |

The naive arm A explodes ~4× per T-doubling (268→909→3982s) — the O(T²) re-prefill
signature — while B and C stay near-linear.

### Honest methodology (carried from the artifact)

Arms **B and C run end-to-end LIVE** (attention growth captured). Arm **A's prefill
is modeled** from `prefillCost(L)` measured at sampled lengths (the O(L²)
prefill-attention captured, summed over the exact per-turn contexts), because running
A fully live at T=512 would take ~5.7h per cell; arm A's decode is set byte-identical
to arm B's live decode. The `validate` shape runs arm A fully live to confirm the
model. This is disclosed in each JSON's `methodology` field.

### Verification

- T=512 cell read from artifact: `net_value_add_vs_naive=139.278`,
  `turn_tax_A_over_B=96.564`, `prefill_tokens.a_over_c=421.716`.
- Bit-identity gates green: `TestBatchedDecodeMatchesSerial`,
  `TestBatchFromPrefixMatchesIndependentPrefill` (arms produce identical tokens).

---

## GPU Q8 Throughput — Vulkan on the AMD RX 7600 (2026-06-19)

**Date:** 2026-06-19
**Commit:** `60db592` (path unblocked by `84c2e6c`)
**Files:** `experiments/gpu/q8gpu-smollm2-135m-{gpu-q8,gpu-f32,cpu-q8}-20260619.json`
**Doc:** `experiments/gpu/VULKAN-Q8-RX7600-20260619.md`

### What This Adds

The first committed Q8-on-GPU throughput numbers from the `modelbench` harness. Until
`84c2e6c`, `modelbench -backend vulkan -quant` hard-refused ("compute HAL sessions are
f32-only today") even though the Q8 weight-upload + device-GEMM path was fully wired in
`internal/model/hal.go`. Three arms over the **same SmolLM2-135M Q8 forward pass** on the
real RX 7600 (Vulkan 1.4.349, native Windows), 64 decode steps / 3 reps.

### Results

| arm | decode tok/s | prefill P=16 → 512 | artifact |
|---|---:|---:|---|
| **gpu-q8** | **24.6** | 15.6 → 24.8 | `q8gpu-smollm2-135m-gpu-q8-20260619.json` |
| gpu-f32 | 16.5 | 12.6 → 18.7 | `q8gpu-smollm2-135m-gpu-f32-20260619.json` |
| cpu-q8 | 176.9 | 969 → 1519 | `q8gpu-smollm2-135m-cpu-q8-20260619.json` |

### Two honest findings

1. **Q8 weight-narrowing buys ~1.49× decode on the GPU** (24.6 vs 16.5 tok/s) and ~25–30%
   on prefill at every length — same forward, same device, only the weight dtype changes.
   The decode path is memory-bound, so cutting weight traffic ~4× directly raises throughput.
2. **On 135M the CPU wins outright** — cpu-q8 decode 176.9 tok/s is **7.2×** the GPU, and CPU
   prefill (batched GEMM) is **40–75×** the GPU's single-token-looped device prefill. The GPU
   path is **launch-bound** (~330 device ops/token × a fixed dispatch tax that dwarfs 135M's
   per-op compute), the same regime the CUDA/RTX-4070 lane documents — now confirmed on a
   second vendor. The device path is the architecture that scales to models too big for CPU
   residency, **not** a win at 135M. Lever: batched device prefill + capture-replay graph
   (`Async`/`GraphCompile` both `false` in the RX 7600 caps today).

### Verification

- Correctness gated on the real GPU: `TestHALVulkanQ8ForwardMatchesComputeQ8` →
  **prefill cosine = 1.0, step cosine = 1.0**; `TestHALVulkanForwardMatchesNative` →
  argmax-exact, cosine 1.0. The throughput win is reuse + narrower traffic, not a numerics
  shortcut.
- Each row read directly from its committed JSON (`decode.tok_per_sec`, `prefill[].tok_per_sec`).
- `precision`/`backend.selected`/`backend.tier` fields in each artifact make the provenance
  self-describing (e.g. gpu-q8: `precision=Q8_0`, `selected=vulkan`, `tier=discrete:AMD Radeon RX 7600`).

---

## GPU/CPU Q8 Crossover — the device path catches the CPU as the model grows (2026-06-19)

**Date:** 2026-06-19
**Commit:** `7bf666b` (unblocked by the `8c74fd9` q8_matmul input-tiling fix)
**Files:** `experiments/gpu/crossover-qwen2.5-1.5b-{gpu,cpu}-q8-20260619.json`
**Doc:** `experiments/gpu/CROSSOVER-1P5B-RX7600-20260619.md`

### What This Adds

The 135M GPU result above showed the device path **launch-bound** — 7.2× behind the CPU. The
obvious question: does that gap close on a bigger model, where the per-token GEMM is large
enough to amortize the fixed ~330-op/token dispatch tax? Measured on Qwen2.5-1.5B Q8 (the
`q8_matmul` shader's old inDim≤2048 cap, which the 1.5B FFN's inDim=8960 exceeded, was lifted
in `8c74fd9` — verified bit-correct by `TestVulkanQ8MatMulWideInput`, cosine ≥ 0.9999).

### Results — Q8 decode tok/s, GPU (Vulkan RX 7600) vs CPU (pure-Go legacy)

| model | CPU Q8 decode | GPU Q8 decode | **CPU / GPU ratio** |
|---|---:|---:|---:|
| SmolLM2-135M | 176.9 | 24.6 | **7.2×** |
| Qwen2.5-1.5B | 18.4 | 15.9 | **1.16×** |

The CPU's lead collapses **7.2× → 1.16×** as per-token compute grows ~11×. This is direct
evidence for the device-path thesis: the GPU wins as the model grows (one more size step, 3B+,
likely flips it to a GPU win). The launch-bound regime is a small-model artifact, not a
ceiling.

### Honest fences

- **Decode only.** Prefill still favors the CPU heavily (the device prefill loops single tokens
  — HAL prefill isn't batched — so it runs at decode speed; the CPU batches its prefill GEMM).
  Batched device prefill is the standing next lever; it does not affect the decode crossover.
- A transient large-prefill-shape VRAM-allocation panic exists on the 1.5B (the pool's
  drain-and-retry usually absorbs it; a smaller `-prefill-sizes` avoids it). The decode number
  is stable across reps.

### Verification

- Each ratio read from the committed JSON `decode.tok_per_sec` (GPU 15.900, CPU 18.428 → 1.16×;
  135M GPU 24.620, CPU 176.898 → 7.19×).
- Q8 device GEMM bit-close to the CPU Q8 reference at the 1.5B FFN width
  (`TestVulkanQ8MatMulWideInput`, in=8960, cosine ≥ 0.9999); HAL forward gate argmax-exact.

---

## Session Value-Stack Results (SmolLM2-135M Q8)

**File:** `docs/benchmarks/SESSION-VALUE-STACK-RESULTS.md`

### What This Measures

Compares three arms running the **same Q8 forward pass**:
- **A — naive-stateless**: Re-prefills entire context every turn (common local pattern)
- **B — per-agent-KV**: Prompt-cache/persistent KV per agent, no cross-agent sharing
- **C — fak fused**: Prefix prefilled once + cloned into C agents, batched decode

### Results

| Turns | Agents | Prefix | Naive (A) | Tuned (B) | fak (C) | A/C | B/C |
|---|---|---|---|---|---|---|---|
| 8 | 4 | 512 | 135.1s | 32.4s | 12.0s | ~~11.2×~~ STRUCK | ~~2.70×~~ STRUCK |
| 16 | 4 | 512 | 409.4s | 67.9s | 28.2s | ~~14.5×~~ STRUCK | ~~2.41×~~ STRUCK |

> **Audit correction (2026-12-07):** these pre-F1 cells are superseded by the F1 tombstone (arm A got cheaper after the Q8 prefill fix, and the re-measured 5.3–7.4× is not reproducible). STRUCK as current results; cite only as superseded.

### Key Point

The superseded (pre-F1, STRUCK 2026-12-07) **11.2–14.5×** value-add was **vs naive stateless serving**, not vs SGLang or any other tuned baseline. This is the "common local pattern" comparison.

> **Low-T anchor for the high-T ladder above (STRUCK 2026-12-07: pre-F1, superseded).** This T=8/16 authority-shape result
> (C=4, D=24) is the conservative point; the 2026-06-19 high-T ladder pushes the same
> A-vs-C comparison to T=512 → 139.3× by isolating T-scaling with a smaller per-turn
> step. Both are vs the same naive-stateless baseline; they differ only in shape.

---

## Baseline Comparisons: What Each Number Means

| Number | Compares Against | Regime |
|---|---|---|
| 4.58× → 6.95× | Full re-prefill per request | RadixAttention live ladder (135M → 1.5B), climbing to the 7.50× ceiling |
| 7.50× | Token count reduction | Theoretical compute saved (deterministic, model-independent) |
| 86.7% | SGLang's published 50-99% band | Cache hit rate (FCFS 62.1% → cache-aware, 100% of optimal) |
| 24.9× (T=64) → 139.3× (T=512); ~~5.3–7.4× (T=8/16)~~ STRUCK | Naive stateless (no KV persistence; naive arm modeled, not run live) | Session value-add, O(T²)→O(T) as T grows |
| ~~2.4–2.7×~~ STRUCK | Tuned single-tenant (per-agent KV) | No current artifact (corrected 2026-12-07; pre-F1 SmolLM2 values) |

---

## Cross-Index

### SGLang RadixAttention Paper
- **Source:** Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," arXiv:2312.07104; NeurIPS 2024
- **fak replication:** `docs/benchmarks/RADIXATTENTION-RESULTS.md`
- **Claim:** fak achieves an 86.7% prefix-cache hit rate on the 5-agent SmolLM2-135M workload (FCFS 62.1%); SGLang's published 50-99% range is context only, with no SGLang run on this workload (corrected 2026-12-07)

### SmolLM2-135M Reference
- **Role:** In-kernel bit-exact anchor for GPU/CPU equivalence gates
- **Proof:** `IN-KERNEL-MODEL-DESIGN.md` R0–R14 *(narrative companion — not published in the public repo; the bit-exact equivalence ships as tests, e.g. `TestHALVulkanForwardMatchesNative`)*
- **Status:** Proven bit-for-bit vs HF oracle

---

## Reproduce

```bash
# RadixAttention benchmark
go run ./cmd/radixbench \
  -dir internal/model/.cache/smollm2-135m \
  -quant \
  -out experiments/radixattention/radixbench-smollm2-135m-q8.json

# Session value-stack
go run ./cmd/sessionbench \
  -turns 8,16,32 -agents 4 -prefix 512 -decode 24 -result 48 \
  -out experiments/session/smoke-smollm2.json
```

---

## Tombstoned/Outdated Claims

The following claims have been superseded or should not be used:

| Old Claim | Status | Replacement |
|---|---|---|
| "~13× speedup, P=512,T=5,C=5" | ❌ Not found in committed evidence | Use 4.58× → 6.95× (single-box RadixAttention ladder) or the high-T value-add rows with arm A flagged as modeled; 11.2–14.5× is STRUCK (corrected 2026-12-07: superseded by F1) |
| "SmolLM2-135M achieves ~370s → ~30s" | ❌ No committed artifact for this exact config | See committed results above |
| Any uncommitted/transient benchmark numbers | ❌ Must ship via commit + JSON | See authority table |

---

## Next Model Results Template

When benchmarking a new model, add an entry following this structure:

```markdown
### Model-Name Results

**Date:** YYYY-MM-DD
**Commit:** <hash>
**File:** `path/to/artifact.json`

| Metric | Baseline | Optimized | Speedup |
|---|---|---|---|
| Wall-clock | XXX ms | YYY ms | **Z.Z×** |
```

---

## DOS Verification Discipline

Every claim in this document is backed by:
1. **Committed artifact** (JSON in repo)
2. **Git commit** with `dos_commit_audit` verification
3. **Reproducible command** in "Reproduce" section

No claim exists without a traceable source.
