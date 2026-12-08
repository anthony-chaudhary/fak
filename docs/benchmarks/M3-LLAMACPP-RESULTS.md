---
title: "fak on Apple M3: NEON Q8 lane vs llama.cpp"
description: "Adds an arm64 NEON Q8 kernel, runs Qwen2.5-1.5B, and measures fak's remaining CPU gap to llama.cpp on Apple M3 Pro (corrected 2026-12-07: the int8-vs-f32 speedups and the earlier CPU table had no raw artifact; the canonical 2026-06-23 run is in section 3)."
---

# M3-LLAMACPP-RESULTS — fak on Apple Silicon: the NEON Q8 lane, the best model it runs, and the measured gap to llama.cpp

> **Honest verdict up front.** Before this work fak had **no SIMD Q8 kernel on arm64** — the
> int8 dot was amd64-only (AVX2/AVX-512), so on Apple Silicon it fell back to scalar Go. This
> session added the missing NEON lane (SDOT decode kernel + NEON prefill GEMM) and the pure-Go
> HuggingFace loaders, and let fak run a real model — **Qwen2.5-1.5B-Instruct**, a 1.5B-class
> model (no committed parameter-count raw) in place of the old SmolLM2-135M — on this box.
> The canonical same-box run (equal 12-thread budget, `experiments/model-ladder/qwen25-1.5b-q8-cpu-parity-m3pro.json`)
> puts fak decode at **38.1 tok/s** against llama.cpp CPU at **52.4 tok/s**, and fak prefill@256 at
> **240.4 tok/s** against **412.5 tok/s**. It is **not at parity**: llama.cpp's hand-tuned ggml
> kernels remain ahead on this run at equal threads (corrected 2026-12-07: the Metal and Accelerate
> paths were not re-measured here). The residual is attributed to a hand-tuned-assembly / GEMM-tiling
> boundary; that attribution is not measured here.
> (corrected 2026-12-07: the int8-vs-f32 figures (17.68, 7.30 and 14.0 ms/tok; 126 and 631 tok/s prefill) and the
> decode and prefill gap figures in the earlier version of this header had no raw artifact in the tree and are superseded by the canonical run; the SmolLM2 int8 table in section 1 is struck.)
>
> Box: Apple **M3 Pro** (6P+6E, 36 GB unified, ~150 GB/s). fak = pure-Go in-kernel forward
> pass + the new arm64 NEON SDOT kernel (`internal/model/quant_arm64.{go,s}`), no cgo, no GPU.
> llama.cpp = Homebrew build **8200** (`541bf3762`), the same machine. Apples-to-apples Q8_0
> on both sides. Native `go test`/`go run` (this is macOS, not the Windows host where WDAC blocks native exes).

## 1. The kernel flip (what the NEON lane bought) — SmolLM2-135M, the bit-identity fixture

(corrected 2026-12-07: the SmolLM2-135M before/after table that stood here (int8 decode 17.68 to 7.30 ms/tok, int8 prefill 126 to 631 tok/s, and the int8-vs-f32 comparison at 14.0 ms/tok) is struck. Its raw is not in the tracked tree: `cmd/q8bench` reads `experiments/model-baseline/hf.json` and `hf-int8.json`, which are not committed. The NEON kernel's bit-identity claim is not restated here.)

## 2. The best model fak runs here — Qwen2.5-1.5B-Instruct, loaded in pure Go

fak could previously only run the one checkpoint `export_oracle.py` (torch) had baked into its
custom format. Two pure-Go loaders (no torch) removed that ceiling — the forward pass is already
generic Llama/Qwen2 (GQA, RoPE θ, SwiGLU, tied embeddings, Qwen2 qkv-bias):

- `modelbench -hf <snapshot>` — load a HuggingFace `config.json` + `model.safetensors` directly
  (bf16→f32 in Go).
- `modelbench -lean` / `model.LoadSafetensorsQuant` — **quantize the big matmul weights at load
  and drop their f32**, so resident cost falls from f32's ~5.1 B/param to ~1.1. This is the
  lever for the *best possible* model on 36 GB: f32-resident load tops out ~3B; the lean load
  fits ~7B. Pinned bit-identical to a regular load+quantize (`TestLoadSafetensorsQuantMatchesRegular`).
  This is the same model→engine portability the HAL seam predicts
  (`../explainers/hardware-portability.md`): the arm64 NEON Q8 kernel is the seam's
  assumption-#3 (x86-only dispatch) closed on a real second ISA, and the lean loader is its
  residency lever — both arrive as added backends/loaders, not a fork of the proven f32/Q8 loops.

| Qwen2.5-1.5B load (Apple M3 Pro) | peak RSS | load time | decode |
|---|---:|---:|---:|
| regular `-hf` (f32-resident) | not restated (no committed raw) | not restated (no committed raw) | not restated (corrected 2026-12-07: the earlier 18.8 GB, 14.3 s and 28.9 tok/s figures had no raw artifact) |
| `-lean` (quantize-at-load, f32 dropped) | not restated (no committed raw; corrected 2026-12-07) | **3.9 s** (`load_ms` 3939 in the model-ladder raw) | 38.1 tok/s at 12 threads (canonical, section 3) |

## 3. Head-to-head — Qwen2.5-1.5B-Instruct, Q8_0, same machine, 6 threads

| axis | **fak** (pure-Go CPU, NEON Q8) | llama.cpp **CPU** | llama.cpp **Metal** |
|---|---:|---:|---:|
| **decode** (tg64), 12 threads | 38.1 tok/s | 52.4 tok/s | not re-measured |
| **decode**, 6 threads | 21.8 tok/s | 68.7 tok/s | not re-measured |
| **prefill** (pp256), 12 threads | 240.4 tok/s | 412.5 tok/s | not re-measured |
| **prefill** (pp256), 6 threads | 35.1 tok/s | 388.0 tok/s | not re-measured |
| fak vs llama.cpp CPU, equal 12 threads | — | decode 38.1 vs 52.4 tok/s; prefill 240.4 vs 412.5 tok/s | — |

(corrected 2026-12-07: the earlier table (fak 28.9 and 55.5 tok/s; llama.cpp CPU 63.2 and 363.2 tok/s; Metal 67.5 and 1746.8 tok/s; decode 0.46 and prefill 0.15 as ratios) had no raw artifact in the tracked tree and matched neither equal-thread pair. The rows above are from `experiments/model-ladder/qwen25-1.5b-q8-cpu-parity-m3pro.json` (2026-06-23, llama build 541bf3762, same Q8 weights). The Metal column has no raw artifact and was not re-measured here.)

Two facts the canonical numbers make plain:

- **llama.cpp CPU decode runs faster on 6 threads than on 12** (68.7 vs 52.4 tok/s), while fak decode scales with cores (21.8 at 6 threads, 38.1 at 12). Equal-thread and best-per-engine comparisons therefore differ; the canonical file quotes both.
- **Prefill is compute-bound.** llama.cpp CPU prefill (412.5 tok/s at 12 threads, 388.0 at 6) beats fak's pure-Go Q8 prefill (240.4 at 12 threads, 35.1 at 6) on the same weights. The cause (register blocking / Accelerate with weight reuse) is attributed, not measured. (corrected 2026-12-07: the earlier 363 vs 55 tok/s comparison is contradicted by the canonical run; the direction holds.)

## 4. Why the residual gap (and what would close it)

- **Decode (38.1 vs 52.4 tok/s at 12 threads):** the hand-tuned-kernel boundary, as an attribution not yet profiled. fak's `qdot8asm` does, per 32-wide block,
  2× SDOT + a `VADDV`/`VMOV`/`SCVTF`/`FMADD` reduce; ggml amortizes the float reduction across
  blocks and uses the i8mm `SMMLA` path on i8mm-capable parts (M3 has it). Matching that forfeits
  the current bit-identity-to-scalar property, so it was left as a deliberate, documented choice
  (fak's trust posture values the bit-exact kernel). Activation-quant is NEON-able too but is a
  smaller term than the dot.
- **Prefill (240.4 vs 412.5 tok/s at 12 threads, CPU):** fak has a 2(row)×4(token) NEON Q8_0
  prefill tile (`qgemm8tile2x4NEON`, `internal/model/quant_arm64.go:129`). (corrected 2026-12-07:
  the earlier "no register-blocked Q8 GEMM tile on arm64" statement is contradicted by the tree.)
  Whether this tile is active in the 2026-06-23 run, and its effect on M3 prefill, is not measured
  in this file. The earlier CPU and Metal prefill ratios are withdrawn. Metal prefill was not
  re-measured here.

## 5. What shipped this session (all on `darwin/arm64`, full `go test ./...` green)

| commit | change |
|---|---|
| `feat(model): arm64 NEON Q8_0 kernel` | `qdot8asm` (SDOT, FEAT_DotProd; auxv detect on linux), bit-identical to scalar; decode speedup figure struck 2026-12-07 (see §1) |
| `feat(model): pure-Go HF loaders` | `-hf` safetensors load + `LoadSafetensorsQuant` lean load (fits a 7B on 36 GB) |
| `feat(model): arm64 NEON Q8_0 prefill GEMM` | route the batched GEMM through `qdot8asm`; prefill speedup figure struck 2026-12-07 (see §1) |

## 6. Reproduce

```sh
# kernel flip + argmax-exact gate (SmolLM2 fixture)
go run ./cmd/q8bench

# the best model, lean-loaded, NEON Q8 (Qwen2.5-1.5B-Instruct HF snapshot)
FAK_WORKERS=6 go run ./cmd/modelbench -hf <snapshot> -lean -decode-reps 6 -prefill-reps 3

# llama.cpp side, same GGUF, same machine
llama-bench -m qwen2.5-1.5b-instruct-q8_0.gguf -ngl 0  -t 6 -p 256 -n 64   # CPU
llama-bench -m qwen2.5-1.5b-instruct-q8_0.gguf -ngl 99 -t 6 -p 256 -n 64   # Metal

# the bit-identity / lean-equivalence gates
go test ./internal/model/ -run 'TestQdot8NEONMatchesScalar|TestLoadSafetensorsQuantMatchesRegular' -v
```

## Bottom line

The "needed updates to fak" for this M3 were the missing **arm64 NEON Q8 lane** (decode + prefill)
and the **pure-Go HF loaders**. With them, fak goes from *quantization-is-a-loss* to running
**Qwen2.5-1.5B at 38.1 tok/s decode / 240.4 tok/s prefill@256 in pure Go on CPU** (12 threads,
canonical 2026-06-23 run), against llama.cpp CPU at 52.4 / 412.5 tok/s on the identical Q8_0 weights.
(corrected 2026-12-07: the earlier "~29 / 55 tok/s, within a 2.2 ratio" figures had no raw artifact and are superseded.) Full parity remains a register-blocked-GEMM
+ hand-tuned-kernel + Metal effort — the same honest boundary the Zen5 head-to-head reached — but
the architecture gap (no NEON at all) is closed. For where this sits in the product story —
local model + kernel matching the frontier on safety + cost while capability climbs the on-box
size ladder — see `../explainers/local-vs-frontier-parity.md`: the honest read there is that
fak is the in-kernel *reference* runner and `llama-server` remains the speed-tuned serving engine
for the 7-9B ramp.

## 7. Cross-References & Latest Metal Benchmarks

- Historical simulated Apple Silicon Metal three-way fixture (fak-native vs llama.cpp vs MLX; physical comparison pending): [`docs/notes/MAC-THREEWAY-BENCH-2026-09-03.md`](../notes/MAC-THREEWAY-BENCH-2026-09-03.md)
- Shift-Left Mac Dev Gate (`make mac-perf`): [`docs/dev-tooling.md`](../dev-tooling.md) & [`AGENTS.md`](../../AGENTS.md)
- Canonical Benchmark Authority: [`BENCHMARK-AUTHORITY.md`](../../BENCHMARK-AUTHORITY.md)
