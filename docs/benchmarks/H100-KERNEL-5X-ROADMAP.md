---
title: "fak Hopper kernel: the next steps and their unmeasured projections, decomposed"
description: "An evidence-backed decomposition of the measured fak-on-datacenter-GPU gap (2026-09-05 run: fak-cuda f32 decode 95.4 tok/s vs llama.cpp Q8_0 362.7 tok/s; prefill 58.2 vs 18,797.7 tok/s; corrected 2026-12-07 from the superseded 96.3 and 361.6 pair) into ranked, code-anchored levers — Q8 device decode, a reusable replay-many CUDA graph, the prefill-amortization gap, and tensor-core prefill — with expected multipliers, confidence, and the next checkable step for each."
---

# Hopper kernel roadmap — how fak's own CUDA kernel could get faster (projected, not measured)

> **The honest frame up front.** Every speedup number below is a *projection* gated
> on a measured Hopper run — this host has no NVIDIA GPU / CUDA toolkit, so the
> figures here are derived from the measured H100 baseline + the code that is already
> in tree, not from a new run. The baseline itself is real and measured
> ([GCP-H100-RESULTS.md](GCP-H100-RESULTS.md)). This document PLANS the next steps and
> ships the first executable one (the apples-to-apples Q8 device-decode bench row); the
> kernel changes it scopes are tracked, GPU-gated follow-ons.

## The measured baseline (Qwen2.5-3B-Instruct Q8_0, single-stream, 1× H100 80GB, sm_90)

| Engine | Precision | Prefill tok/s | Decode tok/s |
|---|---|--:|--:|
| llama.cpp CUDA | Q8_0 | 18,797.7 | 362.7 |
| **fak-cuda** | **f32** | **58.2** | **95.4** |
| fak-cpu (pure-Go) | Q8_0 | — | — |

(2026-09-05 H100 run, pp512 / tg128. Corrected 2026-12-07: the earlier 19,310.5 / 361.6 / 51.0 / 96.3 values had no raw artifact, and the fak-cpu row (109.7 / 15.7, 2026-06-28 run) has no raw in the tracked tree.)

Two gaps, with very different shapes:

- **Decode: 95.4 vs 362.7 tok/s** (fak-cuda f32 vs llama.cpp Q8_0, 2026-09-05). Matching
  precision (fak-cuda-q8 at 111.9 tok/s) closes only part of that gap, so precision is not
  the whole story; see Lever 1. (Corrected 2026-12-07: the "almost entirely precision /
  memory-bandwidth" attribution is contradicted by the Q8 run.)
- **Prefill: 58.2 vs 18,797.7 tok/s** (fak-cuda f32 vs llama.cpp Q8_0, pp512, 2026-09-05;
  matched-precision fak-cuda-q8 is 62.9 tok/s). Corrected 2026-12-07: the earlier 380 pair
  came from the unarchived 2026-06-28 run. And note the tell: **fak-cuda's prefill
  per-token (58 tok/s) is *slower* than its own decode (95 tok/s)**, which is
  unexpected, since prefill amortizes one weight stream across P tokens and
  should be *much* faster per token than decode. That inversion is unprofiled; the candidate causes are **batching /
  per-op-overhead**; GEMM quality is less likely to be the cause because the GEMMs already call cuBLAS.
  See Lever 3.

## Decode-gap hypotheses: weight bandwidth is not the measured cause

Single-stream decode is a stack of **GEMV**s (one activation row × each weight matrix).
GEMV is **memory-bandwidth-bound**: the cost is dominated by streaming the weight bytes,
not the multiply-adds. fak-cuda decode runs **f32 weights** (4 bytes/weight); llama.cpp
runs **Q8_0** (34-byte block per 32 weights, about **1.06 bytes/weight**). So fak's f32
weight stream is larger by layout. No bytes-per-token measurement exists, and the
2026-09-05 Q8 run recovered only +17.4% decode, so byte traffic is not the dominant decode
gap (corrected 2026-12-07: the earlier "byte-ratio match to the gap"
fit is contradicted, and its 1.03 bytes/weight input was unsourced). The CPU head-to-head
([LLAMACPP-HEADTOHEAD-RESULTS.md](LLAMACPP-HEADTOHEAD-RESULTS.md)) compares Q8_0 with Q8_0
on SmolLM2-135M (fak 7.75 vs llama.cpp 6.91 ms/tok, 1 thread), so it does not test the
f32-vs-Q8 precision explanation.

**The correction this roadmap makes to the record:** the H100 results note and the bench
harness both said fak-cuda runs f32 because "the cuda backend does not advertise
`UploadDtype`." **That is stale.** The CUDA backend advertises `UploadDtype: true`
(`internal/compute/cuda_backend_state.go:343`) and already implements native Q8_0, Q4_K, F16, and AWQ
device GEMMs (`uploadQ8`/`uploadQ8Resident`/`uploadQ4K`/`uploadF16` in `cuda_upload.go`;
`k_q8_gemm`/`k_q4k_gemm` in `internal/compute/cuda/quant_matmul.cuh`). The f32 Hopper number was
not a missing capability — **the bench simply never *requested* Q8.** modelbench routes
the HAL through the Q8 device path whenever `-quant`/`-lean` is set against a backend that
advertises `UploadDtype` (`cmd/modelbench/main.go:442` and `:478`, where `s.Quant` is set).

## The levers, ranked

Ranked by (expected multiplier × confidence ÷ cost). File anchors are exact.

### Lever 1 — Q8 device weights for decode  ·  projected layout gain (not reproduced)  ·  HIGH confidence  ·  MEASURED: +17.4% decode on one H100, 2026-09-05 (corrected 2026-12-07: the measured step, not the projected gain)

**What.** Run fak-cuda decode on resident Q8_0 weights (int8 codes + per-block f32 scales,
native `k_q8_gemm` GEMV) instead of f32. Streams ~1 byte/weight instead of 4.

**Where.** Already implemented end-to-end: `cuda_upload.go` `uploadQ8Resident` → `k_q8_gemm`
(`internal/compute/cuda/quant_matmul.cuh:208`), HAL Q8 routing at `cmd/modelbench/main.go:442` and `:478`. Off-GPU cosine
witnesses exist (#485, `cuda_quant_test.go`, `tools/run_485_acceptance_on_gpu.sh`,
floor `cudaQ8CosineMin = 0.999`).

**Shipped & Measured.** `tools/gcp_bench.py` carries the **`fak-cuda-q8`** engine (`-lean -backend
cuda`). Executed on a live GCP A3 spot VM (`a3-highgpu-1g`, NVIDIA H100 80GB HBM3, `sm_90`),
measuring **111.94 tok/s** decode (vs 95.37 tok/s on f32, a **+17.4% speedup** on decode and
+8.1% on prefill, 62.93 vs 58.21 tok/s) with a witness that checks decode ordering and ratio only (no numerical correctness check of the Q8 GEMV is recorded). The raw run dir `experiments/benchmark/runs/by-machine/gcp-a3-high-h100-1g/20260905T163948Z-gcp/` is gitignored and not in the tree; the committed raw is `docs/_witnesses/issue-10944-nvidia-gcp-overnight/gcp_h100_hopper_bench_raw.json` (corrected 2026-12-07).
The remaining decode gap to llama.cpp Q8_0 (111.9 vs 362.7 tok/s, 2026-09-05) is hypothesised
to be launch overhead (~600 launches per token, count unmeasured), motivating Lever 2. No
per-kernel profile backs that attribution (corrected 2026-12-07).

**Next checkable step.** Proceed to Lever 2: implement length-agnostic reusable CUDA graph capture
for decode.

### Lever 2 — Reusable "replay-many" CUDA graph for decode  ·  projected +50–100% on top of Q8 (not measured)  ·  MED-HIGH  ·  tracked (#35/#3), GPU-gated

**What.** A decode step issues **~500–700 kernel launches (an estimate; no committed launch count)** (≈30 layers × {3–5 GEMVs,
2 RMSNorm, RoPE, flash-attn, SwiGLU, 3–4 adds, 2 KV writes} + argmax). Capturing that op
stream into a CUDA graph and **launching it once per token** collapses ~600 launches into
1. The catch already learned in-tree: **per-token re-capture is a no-win** — re-recording
a ~600-node graph every token costs about what the 600 launches cost. The real win is **capture once, replay many**.

**What already exists.** The instantiate-once machinery is built: `fcuda_graph_end_launch`
keeps `g_exec` and uses `cudaGraphExecUpdate` rather than re-instantiating
(`internal/compute/cuda/spec_graph.cuh:807`, called from `internal/compute/cuda.go:380`); the KV write is a scalar-offset kernel (`k_copyrow`) so the
exec is patchable as the cache grows (`internal/compute/cuda/transformer_ops.cuh:352`); `#969` pool pre-warm makes
capture allocation-free; `FAK_CUDA_GRAPH=1` gates it; `cudaKVMaxPos` fixes KV capacity so
no realloc happens during capture.

**The missing piece.** Make the decode graph **length-agnostic** so it is captured ONCE per
session and `cudaGraphLaunch`-ed every subsequent token with **zero per-token CPU/capture
work**. That needs `pos`/`nPos` to be **device-resident scalars** the kernels read, instead
of host launch-params that change every token (which is what forces re-capture today). The
kernels to convert: `k_rope` (reads `pos`), `k_flash_attention` (reads `nPos`), the KV-write
offset, `k_argmax`. Anchor for the position counter: `internal/compute/cuda/graph_capture_once.cuh:121` (`k_rope` already receives `s->position`; the
scalar-offset write is already the template).

**Why it compounds with Lever 1.** Once Q8 cuts weight traffic, the per-launch overhead
becomes the *dominant* residual: ~600 launches × ~3–5 µs ≈ **1.8–3.0 ms/token of pure launch
latency**, i.e. an estimated 333–555 tok/s ceiling (arithmetic estimate, not measured). That covers at
most about half of the 6.2 ms/token gap to llama.cpp, so removing it would not by itself reach
llama.cpp's 362.7 tok/s. The repo's GPU note reports a decode figure with a reusable
graph at f32 precision (SmolLM2-135M, no committed raw; a different model and box, so not H100 evidence)
([LLAMACPP-HEADTOHEAD-RESULTS.md](LLAMACPP-HEADTOHEAD-RESULTS.md) intro; `GPU.md` §3b) — so
"graph + Q8" is the combination that should clear it on Hopper.

**Next checkable step.** First, Lever 1's run with `FAK_CUDA_GRAPH=1` to re-confirm the
per-token-capture no-win on H100 (cheap, no code). Then implement device-resident `pos`/`nPos`
and re-measure; success = decode tok/s rising materially above the Q8-only number with the
forward still bit-faithful to cpuref.

### Lever 3 — Close the prefill amortization gap  ·  projected, not measured (prefill)  ·  MED  ·  needs a phase profile first

**What.** fak-cuda prefill (58.2 tok/s, 2026-09-05 run) being *slower per token than decode* (95.4) is an
unprofiled inversion; prefill should stream each weight once for all P=512 tokens. The GEMMs
already use `cublasSgemm`/`cublasGemmEx` (`internal/compute/cuda/quant_matmul.cuh:12` and `:111`), so GEMM quality is less likely to be the cause. Candidate culprits, in order: per-op overhead with **no prefill
graph** (every op a separate launch + a `devTr` `cudaMalloc`), per-op stream serialization,
or a prefill attention path whose cost is not being amortized across the batch.

**Next checkable step (diagnose before fixing).** The flag already exists:
`modelbench-cuda -gguf <q8> -lean -backend cuda -phase-profile` emits per-phase ms
(`cmd/modelbench/main.go` `runPrefill` → `phaseTable`). Run it on H100, read which phase
dominates a 512-token prefill, and fix that phase specifically. This is the single largest
raw-number headroom and matters most for long-prompt agentic workloads (big system prompts,
tool outputs).

### Lever 4 — Tensor-core / TF32 prefill  ·  no measured prefill gain on one H100  ·  shipped wiring, default-off; H100 run executed: 58.4 vs 58.2 tok/s (corrected 2026-12-07: "large on prefill" and "GPU-run pending" are superseded by the raw)

**What.** The f32 SGEMM runs on Hopper's **FP32 CUDA cores**, leaving the tensor cores idle.
The compute-bound prefill phase is where routing those GEMMs onto the tensor cores was expected to pay; the measured TF32 run was flat (see below).

**Shipped here (TF32).** A **`FAK_CUDA_TF32=1`** toggle now routes the existing f32 SGEMM
(`fcuda_matmul_f32` / `cublasSgemm`, `internal/compute/cuda/quant_matmul.cuh`) through the tensor cores at **TF32**
input precision with F32 accumulation — `cublasSetMathMode(g_blas, CUBLAS_TF32_TENSOR_OP_MATH)`
via the new `fcuda_set_tf32` ABI (`cuda_backend.h`), read once at init in `cuda.go`
(`tf32Enabled`) and exposed for a host to flip post-init through the cross-build
`EnableCUDATF32()` seam (`tf32_cuda.go`/`tf32_nocuda.go`, the twin pattern of
`EnableCUDAGraph`). It is **default-off**, so the witnessed device-vs-cpuref cosine floors hold
unchanged on the pedantic FP32-core path; TF32 keeps the f32 exponent, so only the mantissa
narrows (a small, disclosed precision cost). The **`fak-cuda-tf32`** bench engine
(`tools/gcp_bench.py`) is the apples-to-apples **prefill** row: fak's f32 device path with
`FAK_CUDA_TF32=1` vs the pedantic-FP32 `fak-cuda` row and llama.cpp. It REUSES the
`modelbench-cuda` binary `fak-cuda` builds (guarded) and keeps the `-require-non-reference`
honesty gate. Opt-in until a green Hopper run witnesses the prefill gain. Host-free coverage:
`tf32_enable_test.go` (the seam stays callable in the default non-cuda build) + the
`gcp_bench_test.py` engine/render tests.

**The F16 row is NOT yet bench-wiring-sized (correction to the record).** The F16 device GEMM
(`uploadF16`/`fcuda_matmul_f16`, floor `cudaFP16CosineMin = 0.997`) exists at the *compute*
layer (#484), but the modelbench **Session** forward only routes uploads as **Q8** (`s.Quant`) or
**Q4_K** (`s.Q4K`) — there is no F16 upload-dtype path threaded through `matWeightHAL`. So an
`fak-cuda-f16` engine needs a Session-level F16 routing change first (a new device-dtype select),
not just a bench fragment — tracked as a separate `not yet`. **TF32 is the genuinely
zero-Session-change Lever-4 win**, which is why it shipped first: it retunes the *existing* f32
GEMM and needs no new forward path.

**Next checkable step.** On a 1× H100:
`python tools/gcp_bench.py --tier a3-high-h100-1g --spot --engine llama,fak-cuda,fak-cuda-tf32`.
**Expectation (not met; the 2026-09-05 run measured fak-cuda-tf32 prefill 58.4 vs fak-cuda f32 58.2 tok/s, +0.3%):** `fak-cuda-tf32` **prefill** tok/s rises materially over the pedantic-FP32
`fak-cuda` prefill row (tensor cores vs FP32 cores), with the forward still inside the Approx
cosine gate. Pair it with Lever 3's `-phase-profile` to confirm the prefill phase is the one that
moved.

## The projected math (not measured)

| Path | Levers | Compounded vs current f32 un-graphed fak-cuda |
|---|---|--:|
| **Decode** | Q8 (measured +17.4% decode) → reusable graph (projected, not measured) | not measured; the measured Q8 row is 111.9 tok/s vs llama.cpp Q8_0 362.7 tok/s (corrected 2026-12-07: the earlier compounded projection was unmeasured and is withdrawn) |
| **Prefill** | amortization fix + tensor-core/TF32 | **projected, not measured** (its own large, separate headroom) |

The overall speedup projection is not a measurement (corrected 2026-12-07: on one Hopper GPU on 2026-09-05, Q8 gave +17.4% decode and TF32 gave +0.3% prefill; the graph and amortization levers are unmeasured). The levers are: **decode** via Q8 + the replay-many graph;
**prefill** via the amortization fix + tensor cores. None of it requires new silicon — it is
the same "tuning, not architecture ceiling" boundary the CPU and 4070 notes hypothesise, now on Hopper (not measured here).

## What shipped in this increment

- **`tools/gcp_bench.py`**: a new opt-in **`fak-cuda-q8`** engine (`-lean -backend cuda`) that
  measures fak's Q8 device decode apples-to-apples with llama.cpp Q8_0; reuses the
  `modelbench-cuda` binary the `fak-cuda` engine builds; corrected the stale "does not
  advertise `UploadDtype`" comments. Test coverage in `tools/gcp_bench_test.py`.
- **Lever 4 (TF32), shipped wiring**: a `FAK_CUDA_TF32=1` toggle (`fcuda_set_tf32` ABI in
  `internal/compute/cuda/runtime_memory.cuh`/`cuda_backend.h`, applied in `cuda.go`, host seam `EnableCUDATF32()` in
  `tf32_cuda.go`/`tf32_nocuda.go`) that routes the f32 SGEMM through Hopper/Ampere tensor cores
  at TF32, default-off; plus the opt-in **`fak-cuda-tf32`** bench engine (the f32 prefill
  tensor-core row). Host-free coverage: `internal/compute/tf32_enable_test.go` + the
  `gcp_bench_test.py` engine/render tests.
- **This roadmap** — the ranked, code-anchored next steps, now with Lever 4's TF32 lever shipped
  and the F16-row "cheap" claim corrected (it needs a Session-level upload-dtype path first).

The remaining levers are a **GPU-gated `not yet`**: the code paths exist or are scoped, but the
measured Hopper number is the witness and this host has no NVIDIA GPU. The witnesses to collect,
in order: Lever 1's `--engine llama,fak-cuda,fak-cuda-q8` (Q8 decode parity; the 2026-09-05 run measured 111.94 vs 362.68 tok/s, no parity), Lever 4's
`--engine llama,fak-cuda,fak-cuda-tf32` (TF32 prefill gain; measured flat on 2026-09-05), Lever 3's `-phase-profile` (which
prefill phase dominates), then Lever 2 (device-resident `pos`/`nPos` for replay-many).

## Reproduce / drive the next run

```bash
# apples-to-apples Q8 decode head-to-head on a 1x H100 (spot), then teardown
python tools/gcp_bench.py --tier a3-high-h100-1g --spot \
    --engine llama,fak-cuda,fak-cuda-q8

# Lever 4: the TF32 tensor-core PREFILL head-to-head (f32 weights, TF32 SGEMM math)
python tools/gcp_bench.py --tier a3-high-h100-1g --spot \
    --engine llama,fak-cuda,fak-cuda-tf32

# diagnose the prefill amortization gap (Lever 3) on the same box, if --keep is used
modelbench-cuda -gguf <qwen2.5-3b-q8_0.gguf> -lean -backend cuda -phase-profile
# and confirm TF32 moved the prefill phase specifically:
FAK_CUDA_TF32=1 modelbench-cuda -gguf <qwen2.5-3b-q8_0.gguf> -backend cuda -phase-profile
```
