---
title: "fak model/compute engine env knobs (FAK_*) reference"
description: "Every FAK_* environment variable the in-kernel model and compute engine read: GPU residency budget, quant/load format, matmul parallelism, SIMD kernel tiers, and the GPU build vars — each with type, default, and when to reach for it."
---

# model-engine-env.md — `FAK_*` knobs for the model & compute engine

A single reference for the environment variables read by the **in-kernel model
engine** (`internal/model`), the in-kernel lifecycle engine (`internal/modelengine`),
and the **compute backends** (`internal/compute`), plus the handful the front-end
binaries (`cmd/fak`, `cmd/fakchat`, `cmd/gpucheck`)
read to pick a load/device path. This is the compute-engine companion to
[`serve-config.md`](serve-config.md), which covers the `fak serve` gateway and
does **not** cover these.

Every variable, type, and default below is read directly from the code — the
**Source** column points at the exact `file:line` so the table can't silently
drift from the engine. Regenerate the candidate list any time with:

```sh
grep -rhoE "FAK_[A-Z_0-9]+" internal/model internal/modelengine internal/compute cmd | sort -u
```

Conventions used in the tables:

- **flag (set/unset)** — any non-empty value turns it on; unset is off.
- **`1`-flag** — only the literal string `1` turns it on; everything else is off.
- **off-words** — a boolean that is **on by default** and turned off by one of
  `0`, `false`, `False`, `FALSE`, `off`, `OFF`; any other value (or unset) is on.
- A malformed numeric value falls back to the listed default (it is ignored, not
  an error) — except that `FAK_BUDGET` prints a one-line `[fak] …` notice to
  stderr and then runs at full width, and `FAK_NATIVE_KV_MAX_BLOCKS` /
  `FAK_NATIVE_KV_BLOCK_TOKENS` print a one-line `[fak] …` notice naming each
  ignored value and the fallback it took.

---

## 1. GPU / device residency & selection

The operator levers for *where weights live* and *which backend runs*. These are
the ones to reach for when a model is bigger than device VRAM, or when you are
choosing a GPU path.

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_GPU_BUDGET_MB` | int (MiB), or `auto` | unset / `0` / invalid = **unbounded** for budgeted weight-upload paths | The **Spills** lever. Cap device-local weight residency on a card whose VRAM is smaller than the weight set; weights past the cap spill *in upload order* (early/hot layers stay device-local, the cold tail spills by choice instead of losing the allocation race): Vulkan uses host-visible memory, CUDA uses managed memory. Set **`auto`** to derive the cap from the backend's own capacity query (≈90% of total device-local memory), so the same binary right-sizes itself on a smaller card without a hand-computed MiB number; if capacity is unknown it fails open to unbounded (byte-identical to today). | `internal/compute/vulkan.go:57`, `internal/compute/cuda.go:185` |
| `FAK_BACKEND` | `auto`, `cpu`, or a registered backend name | unset = platform automatic selection | Select the native compute backend used by `fak up`, in-kernel `fak serve`, `fak run`, and local-model `fak guard`. An explicit `--backend` wins, including `--backend auto`; otherwise this variable applies. Unset or `auto` selects registered, usable Vulkan on Linux/Windows, preserves automatic Metal on Darwin, and uses the CPU floor when that platform backend is unavailable. Set `cpu` to force the portable CPU floor. The native micro-scout remains explicitly CPU-only because its process-cached classifier has no residency close hook. A named unavailable backend fails loud. Vulkan becomes eligible only after a `-tags vulkan` build successfully registers it, which currently also requires `FAK_VULKAN_SPIRV` to name the compiled shader directory. | `cmd/fak/serve_model_load.go` (`resolveServeBackendSelection`) |
| `FAK_VULKAN_SPIRV` | filesystem path (compiled SPIR-V dir) | unset = **Vulkan backend not registered** | Point at the compiled shader dir to register and use the Linux/Windows Vulkan backend at runtime. `build_vulkan.ps1` sets it after a build. Without it, `init()` returns early and only the Reference floor is available. (Requires the `vulkan` build tag.) | `internal/compute/vulkan.go` (`init`) |
| `FAK_METAL` | flag (set/unset) | unset = automatic on darwin/arm64 when usable, otherwise off | Apple GPU. In `fak serve` it is the env-equivalent of `--metal`: with `--gguf` and no `--base-url` it runs the in-kernel chat through the metalgemm GPU — **prefill + GPU-resident Q8 decode** on a dense Qwen-class Q8 model (#67). In `cmd/fakchat` it routes the resident-Q4_K hybrid **prefill** q4_k GEMMs through the Metal dequant-GEMM (Qwen3.6-27B path; decode stays CPU there). The Metal backend is linked automatically on darwin/arm64 with cgo; it is a no-op on the pure-Go build (and `fak serve --metal` **fails loud** if requested without the build/device, rather than serving on CPU). | `cmd/fak/serve.go` (`--metal`/`resolveServeMetal`), `cmd/fakchat/main.go:205` |
| `FAK_CUDA_GRAPH` | `1`-flag | off | Enable the reusable-CUDA-graph decode path — the load-bearing GPU lever, not a marginal toggle. On a model that fits the GPU it captures the decode op stream once and replays it via `cudaGraphExecUpdate`, collapsing ~600 host launches/token into one: a **16× decode speedup (7.5 → ~120 tok/s), at parity with `llama.cpp` Q8_0** (`GPU.md` §3b). Only capture-eligible sessions (one predicate, `internal/model/cuda_graph_eligibility.go`) preallocate a **fixed-capacity device KV** so capture never hits a `cudaMalloc`; `fak serve` sizes it to the resolved context for both this variable and `--cuda-graph`, reports the bytes per session at startup, and runs a session uncaptured when the prealloc does not fit. Off by default until a CUDA 13.x parity and tok/s A/B witness (P-06, fak#13985). `FAK_CUDA_GRAPH=0` or unset keeps it off. | `internal/compute/cuda.go` (`graphEnabled`, `GraphBegin`), `internal/compute/graph_kv.go` |
| `FAK_CUDA_Q4K_PREFILL` | `compensated`, `mmq`, or `fp8lt` | `mmq` on sm_80+, else `compensated` | Select the CUDA Q4_K GEMM arm for prompt panels of 128 or more tokens (P-04, fak#13983). Unset resolves through `compute.DefaultCUDAQ4KPrefillArm`: `mmq` on sm_80 and newer since the same-card RTX 5090 Laptop (sm_120) ABBA receipt [`cuda-prefill-sm120-20261106`](benchmarks/receipts/cuda-prefill-sm120-20261106/RESULTS.md) measured 1.31-1.47x cold prefill with byte-identical greedy output; set `compensated` to restore the previous default. `compensated` dequantizes each weight to an f32 transient and runs three compensated FP16 cuBLAS GEMMs. `mmq` is the int8 tensor-core Q4_K MMQ adapted from llama.cpp (`internal/compute/cuda/q4k_mmq.cuh`, sm_80 or newer): it never expands the weight but quantizes the activation to int8 per 32 values. `fp8lt` is an experimental sm_89/sm_90-only arm (CUDA/cuBLAS 12.8+): it rounds both weight and activation to per-tensor E4M3 and runs one cuBLASLt GEMM with F32 output; it is not arithmetic-equivalent to `compensated`. It requires output width divisible by 16, input width divisible by 256, aligned device buffers, and no open CUDA graph capture. Prompt rows are padded to 16 and the output trimmed. Other GPUs, unsupported geometry, or no vendor heuristic fail closed; Blackwell block scaling is not included. Numerical/full-model acceptance and same-card speedup remain outstanding; selecting the arm does not qualify it. Read once at CUDA init, which logs `fak-cuda: q4k prefill arm=<arm>`; `compute.SetCUDAQ4KPrefillArm` switches it at runtime. An unknown value, an arm below its arch floor, or an arm this build does not implement yet is a typed refusal (`compute.CUDAQ4KPrefillArmError`): every Q4_K panel of 128+ tokens then fails with that error rather than falling back. Decode and smaller panels keep their kernels. | `internal/compute/cuda_q4k_prefill_arms.go`, `internal/compute/q4k_prefill_cuda.go` |
| `FAK_CUDA_Q4K_DECODE` | `f32` or `mmvq` | `mmvq` | Select the CUDA Q4_K GEMV arm for decode and panels of fewer than four tokens (fak#8635). `f32` (k_q4k_gemm) dequantizes each weight in the tile and dots it with the f32 activation. `mmvq` is the Q4_K q8_1 DP4A matrix-vector product adapted from llama.cpp (`internal/compute/cuda/q4k_mmvq.cuh`): it quantizes the activation to int8 per 32 values. Read once at CUDA init (an arm other than `f32` logs `fak-cuda: q4k decode arm=<arm>`); `compute.SetCUDAQ4KDecodeArm` switches it at runtime. An unknown value falls back to `f32` and is reported on stderr. `mmvq` became the default on a same-card ABBA decode receipt with greedy-token parity (raider RTX 5090 Laptop, Qwen3.8-27B Q4_K_M, 2026-10-29); `f32` is the escape hatch. | `internal/compute/cuda_q4k_decode_arms.go`, `internal/compute/q4k_prefill_cuda.go` |
| `FAK_CUDA_QWEN35_ATTN_POSTPROCESS` | `1`-flag | off | Experimental CUDA Qwen sequence-prefill Q/K RMSNorm → partial RoPE → owned KV-tail append. Only strict device-zero F32 panels with 24 query heads, 4 KV heads, head dimension 256 and present Q/K norm weights; actual 256-thread / 2 KiB shared / grid limits are checked. Capture or known unsupported capability keeps the retained composition; selected validation/runtime errors refuse rather than replaying over a partial KV write. Retains the 256-thread RMS reduction, normalized F32 boundary, and double-precision RoPE `pow/cos/sin` expressions. One enqueue replaces seven and one query transient replaces four postprocess transients; physical bit parity, model gate, allocation/launch witnesses and same-card uncached-prefill ABCCBA remain mandatory before promotion. No measured speedup is claimed. Read once; unset or any value other than `1` keeps the existing path. | `internal/compute/cuda_qwen35_attention_postprocess.go`, `internal/compute/cuda/qwen35_attention_postprocess.cuh`, `internal/compute/cuda_qwen35_sequence.go` |
| `FAK_CUDA_QWEN35_VLLM_QK` | `1`-flag | off | Optional ordinary single-token Qwen CUDA Q/K RMSNorm + NeoX RoPE + owned KV append, adapted from vLLM `fa3b9d1377219247060d3c8b49eae199c9e7e154`. Strict device-zero F32 projections/effective norm gains and contiguous F32 cache with existing capacity; head dimensions 64/128/192/256, unscaled rotary dimension divisible by eight. Preserves normalized Kraw for eviction and keeps absolute RoPE position separate from cache row. Capture, paging, narrowed KV, scaled RoPE and growth boundaries retain the existing path; selected errors are terminal. One candidate enqueue, with actual device/extent checks and final ordinary completion fence included in any future timing. F32 subwarp reduction differs from the old 256-thread tree: component tolerance is 2e-6 absolute plus 2e-6 relative, with exact V/sentinels/frontier and unchanged whole-model greedy/logit gates. CUDA compilation, physical parity and throughput remain unqualified; no default promotion or measured speedup. Read once; only `1` enables. | `internal/compute/cuda_qwen35_qknorm_rope_cache_vllm.go`, `internal/compute/cuda/qwen35_qknorm_rope_cache_vllm.cuh`, `internal/model/qwen35_fused_qk.go` |
| `FAK_CUDA_QWEN35_RESIDUAL_NORM` | `1`-flag | off | Experimental ordinary CUDA Qwen sequence residual Add → PostNorm reuse of the existing fused residual/RMS kernel. Strict device-zero F32 rows>1, signed-index and actual 256-thread/1 KiB shared/grid limits; capture/off/known unsupported capability keeps the exact original composition and release/allocation order. Selected errors abort, never replay an add after possible mutation. Uses the stored F32 residual and original 256-thread RMS tree; compiler/physical bit parity and ordinary-model gates remain unqualified. One launch replaces two, with no allocation-count or payload saving claimed; fresh norm output must coexist with the still-live branch, so pool/peak costs enter same-card uncached-prefill ABCCBA. Read once; no public setter or decode/default promotion. | `internal/compute/cuda_qwen35_residual_norm.go`, `internal/compute/cuda/qwen35_residual_norm.cuh`, `internal/compute/cuda_qwen35_sequence.go` |
| `FAK_CUDA_Q8` | `1`-flag | off | `gpucheck`: exercise the CUDA Q8 device path in the Approx-gate witness. | `cmd/gpucheck/main.go:101` |
| `FAK_CUDA_F16` | `1`-flag | off | `gpucheck`: exercise the CUDA f16 device path in the Approx-gate witness. | `cmd/gpucheck/main.go:101` |

Vulkan also has a hardware **single storage-buffer** ceiling, independent of the
aggregate residency budget. At backend init fak records the effective cap
(`min(maxStorageBufferRange, maxMemoryAllocationSize)` when both are known) and
refuses any one tensor/KV buffer that exceeds it with the offending buffer name.
`FAK_GPU_BUDGET_MB` can spill cold weights, but it cannot make one over-cap
resource legal; those tensors still need split/chunked upload.

## 2. Model load & quantization format

What format the weights are loaded/quantized into at process start.

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_Q4K` | flag (set/unset) | unset (lean-Q8 path) | Load the resident-Q4_K decode path (raw q4_k blocks stay resident; decode streams ~1.8× fewer bytes). The Qwen3.6-27B route. | `cmd/fak/main.go:1316`, `cmd/fakchat/main.go:119` |
| `FAK_Q4_FORCE` | `1`-flag | unset | Acknowledge and run the int4 path whose q8-intermediate build peaks ~28 GB; gated so it can't silently pressure a shared fleet box. Without it the run refuses with an explanatory message. | `cmd/fakchat/main.go:189` |

## 3. Native lifecycle scheduler

The registered `inkernel` engine uses these knobs when it builds its process-local
continuous-batching scheduler.

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_NATIVE_MAX_RUNNING` | int >= 1 (requests) | unset / invalid / <=0 = unbounded | Cap how many admitted in-kernel lifecycle requests run concurrently in `modelengine.NativeScheduler`; excess requests wait FIFO and are promoted as lanes finish. Use to bound the native batch width for local experiments or memory pressure. | `internal/modelengine/modelengine.go:482` |
| `FAK_NATIVE_KV_MAX_BLOCKS` | int >= 1 (paged-KV blocks) | unset / `0` = preemption disabled; invalid (non-integer, negative, padded, or unit-suffixed) = preemption disabled plus a `[fak]` stderr notice and, under `fak serve`, a `native-kv-env` warning startup message | Enable the native scheduler's KV pressure path and set the live block budget. When the running set exceeds the budget, the scheduler preempts a victim at a decode-step boundary and readmits it later. | `internal/modelengine/modelengine.go:572` |
| `FAK_NATIVE_KV_BLOCK_TOKENS` | int >= 1 (tokens per block) | unset / `0` = `16`; invalid (non-integer, negative, padded, or unit-suffixed) = `16` plus a `[fak]` stderr notice and, under `fak serve`, a `native-kv-env` warning startup message | Override the block size used by the scheduler's paged-KV budget estimator and swap pool. | `internal/modelengine/modelengine.go:571` |
| `FAK_NATIVE_KV_PREEMPT_MODE` | `swap`, `swap-to-host`, `recompute`, or `recompute-or-swap:<bytes-per-token>` | unset = `swap` | Force host retention, force replay, or let the native scheduler compare the serialized cache size with a measured break-even size. | `internal/modelengine/modelengine.go` |
| `FAK_NATIVE_KV_VICTIM_RULE` | enum: `most-recent`, `newest`, `cost-aware`, `cost`, `kvbm` | unset = `most-recent` | Select the live KV-pressure victim rule. In the native scheduler, `cost-aware`/`kvbm` uses the shared KVBM picker over scheduler-local reuse and TTL-bounded pin hints. In the in-kernel planner's radix cache, it selects the cost-aware radix victim rule under `FAK_INKERNEL_RADIX_BUDGET` pressure. | `internal/modelengine/modelengine.go:591`, `internal/agent/inkernel_planner.go:175` |

For `recompute-or-swap`, divide the time to replay one token by the time to save
and restore one byte, measured on the same model and host. Use the same time unit
for both measurements. Supply the resulting positive, finite number as
`<bytes-per-token>`. The scheduler saves a lane in host RAM when its serialized
bytes per replay token fall below that value and its snapshot fits the configured
host swap budget. At equality, above the threshold, or when the codec cannot size
the snapshot, it replays the lane. Block padding and recurrent state count toward
the serialized size. This setting takes effect when KV block pressure preempts a lane.

When `fak serve` attaches the native scheduler as the KV-preemption metrics writer,
the live `/metrics` surface emits the `fak_sched_preempt_*` family from
`internal/modelengine/nativesched_preempt.go:153`: active rule, used/max blocks,
candidate, active-pinned, and expired-pin counts from the last victim pass,
cost-aware victim count, cumulative pin-expiry count, swap/recompute/readmit
totals, swap bytes, restored bytes, and the last victim's cost score. The cost-aware validation witness is
`TestNativeSchedulerCostAwarePreemptionPreservesOutputAndPins`.

For native scheduler cost-aware KVBM hints, callers can set `ToolCall.Meta`
`kv_reuse_hits` / `kv.reuse_hits`, `kv_pin` / `kv.pin` / `kv_preempt_pin` /
`kv.preempt_pin`, and `kv_pin_ttl_ms` / `kv.pin_ttl_ms` /
`kv_preempt_pin_ttl_ms` / `kv.preempt_pin_ttl_ms`. A pin with no explicit TTL
defaults to a one-minute lease; expired pins are counted and become evictable
again rather than becoming permanent residency.

The committed replay witness for the cost-aware KVBM policy is
`internal/compute/testdata/kvbm_agent_replay_issue2666.json`, loaded by
`TestKVReplayArtifactWitnessesCostAwarePinAndRestore`. It proves the validation
shape #2666 names without a GPU or model run: cost-aware hit tokens are at least
LRU at a fixed budget and bounded by an exact offline oracle, active pins are
skipped without violation, and an evicted/restored hot prefix returns with
identical payload bytes.

The #2675 trace corpus is
`internal/compute/testdata/kvbm_trace_issue2675_synthetic.json`, loaded by
`TestKVReplayTraceGoldenCorpusScoresCostAwareAgainstOracle` and surfaced through
`fak kvbm trace --check`. It scores LRU and cost-aware against the same finite
trace, reports the Belady-oracle bound and good-decision ratio, and gates
evictions-per-hit so the policy cannot buy hit-rate by thrashing.

The in-kernel chat planner also owns a process-local `radixkv` prefix cache when it
runs on the CPU-session path (`backend == nil`). Its cache-specific knobs are:

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_INKERNEL_RADIX` | enum-ish: `off` disables, anything else/unset enables | enabled | Turn off planner-owned RadixAttention prefix reuse for A/B or diagnosis. Device-backend planner requests still bypass radix reuse today because the reusable prefix clone is a CPU-session cache. | `internal/agent/inkernel_planner.go:162` |

The tree's edge-token budget is no longer an ambient variable: it is the
planner's explicit `InKernelPlannerConfig.RadixBudgetTokens` — negative =
unbounded, positive = explicit bound, zero = one context window of cached
prefix derived from the resolved context ceiling. The former
`FAK_INKERNEL_RADIX_BUDGET` spelling is retired (#13605); its `0` value meant
unbounded, which the negative field value carries. When over budget, the tree
uses `FAK_NATIVE_KV_VICTIM_RULE`; `cost-aware` keeps reused prefixes ahead of
one-shot cold prompts.

## 4. Matmul parallelism (worker budget)

How many cores the matmuls spread across. Full precedence (first match wins):
`FAK_WORKERS` → `FAK_BUDGET` → `GOMAXPROCS` (all cores). Resolved once at package
init and recorded in the bench JSON so a run states the parallelism it was taken
at.

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_WORKERS` | int ≥ 1 (absolute core count) | `GOMAXPROCS` | Pin an exact worker count — set `1` to reproduce the serial reference, or a fixed N to A/B serial-vs-parallel in one environment. | `internal/model/parallel.go:32`, `internal/model/budget.go:109` |
| `FAK_BUDGET` | fraction `(0,1]`, or percent (`75`, `75%`) | all cores | Machine-**portable** share — `0.75` = 75% of whatever box this is (24/32, 6/8…). Use to "leave headroom" across a fleet of differently-sized machines without per-box arithmetic. Resolved against `GOMAXPROCS`. | `internal/model/parallel.go:32`, `internal/model/budget.go:116` |
| `FAK_PAR_SPIN` | int64 ≥ 0 (idle spins) | `1048576` (`1<<20`, ~1 ms) | Tune the spin-before-park budget of the matmul worker pool for A/B. Must exceed the serial gap between decode matmuls or workers park mid-token; `1<<22` over-spins and regresses (M3 Pro sweep). | `internal/model/parallel.go:73` |

## 5. Quant kernel tiers & SIMD (A/B and benchmarking)

Developer/benchmark levers for *which kernel* runs. The defaults auto-detect the
best tier the hardware supports — you only set these to pin a tier for an A/B
measurement or to work around a misdetection. Pinning a tier above what the CPU
has is capped down to what's available.

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_QKERNEL` | enum — amd64: `scalar`\|`avx2`\|`avx512`; arm64: `scalar`\|`neon`/`sdot`/`asimddp`\|`amort`/`i8mm`/`smmla` | hardware-detected | Pin the qdot8 / quant-GEMM SIMD tier for A/B. (`internal/compute` reads it as the ISA-neutral tier analogue too.) | `internal/model/quant_amd64.go:52`, `internal/model/quant_arm64.go:50` |
| `FAK_QGEMM` | string — `legacy` else tile | tile | Force the old per-element qdot8 prefill sweep (`legacy`) to A/B against the register-blocked tile kernel. | `internal/model/quant_gemm.go:22` |
| `FAK_QGEMM_GROUP` | off-words | on | Group the q/k/v and gate/up GEMM launches (avoids repeated launch barriers). Turn off to A/B. | `internal/model/quant_gemm.go:29` |
| `FAK_QGEMM_GROUP_MAXP` | int ≥ 1 (prompt panel) | `1024` | Max prompt-panel batch width that still groups. | `internal/model/quant_gemm.go:40` |
| `FAK_AWQ_KERNEL` | enum `scalar`\|`avx2`\|`avx512` | hardware-detected | Pin the AWQ matmul SIMD tier for A/B. | `internal/model/awq_amd64.go:19` |
| `FAK_ARM_TILE` | `1`-flag | off | Enable the arm64 register-blocked tile GEMM (opt-in for non-Apple arm64 parts / A/B). | `internal/model/quant_arm64_gemm.go:17` |
| `FAK_QATTN_GQA` | off-words | on | Fused GQA attention path. Turn off to A/B. | `internal/model/batch.go:52` |
| `FAK_FDOT3_SIMD` | off-words | on | SIMD `fdot3` (3-row dot) in attention. Turn off to fall back to scalar. | `internal/model/batch.go:88` |
| `FAK_FDOT3_SIMD_MINB` | int ≥ 1 (batch) | `64` | Minimum batch size at which SIMD `fdot3` kicks in. | `internal/model/batch.go:99` |
| `FAK_FDOT3_AVX512` | off-words | on | Use the AVX-512 `fdot3` asm (when the CPU has it). Turn off to use the AVX2 path. | `internal/model/fdot_amd64.go:16` |
| `FAK_SAXPY3_SIMD_MINPOS` | int ≥ 0 (positions) | `1` | Minimum positions at which SIMD `saxpy3` (V accumulate) kicks in. | `internal/model/batch.go:63` |
| `FAK_SAXPY3_SIMD_MINB` | int ≥ 1 (batch) | `1` | Minimum batch size for SIMD `saxpy3`. | `internal/model/batch.go:74` |
| `FAK_Q_FAST_SWIGLU` | off-words | on | Fast quantized SwiGLU. Turn off to A/B against the reference. | `internal/model/batch.go:110` |
| `FAK_HAL_Q8_BATCH_LAYERS` | int ≥ 0 (layers) | `2` | How many device-Q8 batched layers the HAL path uses. | `internal/model/hal.go:105` |
| `FAK_QPROFILE` | flag (set/unset) | off | Print coarse phase timing (quantize / GEMM / attention …) for batched-Q and Metal prefill. | `internal/model/quant_forward.go:21`, `internal/model/metal_prefill.go:30` |
| `FAK_GEMMA4_NO_ROPEFREQS` | `1`-flag | off | Gemma-4 numerics A/B: skip the RoPE inv-freq precompute. | `internal/model/gemma4.go:12` |
| `FAK_GEMMA4_SCALE_SQRT` | `1`-flag | off | Gemma-4 numerics A/B: apply the `sqrt(dim)` embedding scale. | `internal/model/gemma4.go:13` |

## 6. GPU build-time vars

Read by the offline shim build scripts, not the running engine.

| Variable | Type / units | Default | When to use | Source |
|---|---|---|---|---|
| `FAK_CUDA_ARCH` | `sm_XX` (e.g. `sm_80`, `sm_89`, `sm_90`; bare `89` also accepted) | `sm_89` (Ada / L4) | Target a different NVIDIA arch when building `libfakcuda` (e.g. `sm_80` for datacenter GPU). | `internal/devcmd/build_cuda_legacy.go` (`runCUDALegacy`, `checkCUDALegacyArch`) |
| `FAK_NVCC_CCBIN` | filesystem path | `/usr/bin/g++` | Point `nvcc` at a specific host compiler. | `internal/devcmd/build_cuda_legacy.go` (`runCUDALegacy`) |

> `FAK_VULKAN_SPIRV` is set by `internal/compute/build_vulkan.ps1` after compiling
> the shaders, but it is read by the engine **at runtime** to register the backend
> — see §1.

---

## Not listed here

Out of scope for the model/compute engine reference, and so deliberately omitted:

- **Test-only** vars (read only from `*_test.go`): `FAK_PERF*`, `FAK_BENCH_*`,
  `FAK_ORACLE_*`, `FAK_RESOLVER_CHECKPOINT_DIR`, `FAK_SINGLEFILE_CHECKPOINT`.
- **C header include guards** (`#ifndef FAK_*_BACKEND_H`) — not env vars:
  `FAK_CUDA_BACKEND_H`, `FAK_METAL_BACKEND_H`, `FAK_VULKAN_BACKEND_H`.
- **Gateway / serve** vars (`FAK_HTTP_*`, `FAK_PLANNER_*`, `FAK_RATELIMIT_*`,
  `FAK_MODEL_DIR`, …) — see [`serve-config.md`](serve-config.md).

See also: [`experiments/gpu/README.md`](https://github.com/anthony-chaudhary/fak/blob/main/experiments/gpu/README.md) and
[`docs/notes/gpu-parity-tracking-480.md`](notes/gpu-parity-tracking-480.md) for the GPU
residency / parity context behind `FAK_GPU_BUDGET_MB` and the device paths.
