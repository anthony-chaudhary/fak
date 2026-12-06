---
title: "PTX and SASS in fak: virtual GPU assembly vs. chip machine code"
description: "What PTX and SASS are, how fak packages both in one CUDA fat binary, when kernels use inline PTX, and how reading SASS drives real speedups."
slug: ptx-and-sass
keywords:
  - PTX vs SASS
  - what is PTX
  - what is SASS
  - fak CUDA arch matrix
  - inline PTX mma.sync
  - cuobjdump SASS
date: 2026-12-05
---

# PTX and SASS in fak

PTX is NVIDIA's portable virtual GPU assembly, and SASS is the real machine code one chip executes.

**PTX** stands for Parallel Thread Execution, while **SASS** stands for Streaming ASSembler.

> **TL;DR:** `fak` compiles one CUDA C++ source tree into a fat binary carrying native SASS for six GPU families plus one forward-compatible PTX floor. You write plain CUDA C++ by default, use inline PTX only for specialized hardware instructions, and read SASS to locate real kernel bottlenecks.

Run this command from the repository root to validate the active SASS and PTX build matrix:

```bash
go test ./internal/cudaarch/...
```

## PTX vs. SASS at a glance

| Property | PTX (Parallel Thread Execution) | SASS (Streaming ASSembler) |
|---|---|---|
| Abstraction level | Virtual GPU assembly | Native per-chip machine code |
| Portability | Forward-compatible across newer GPUs | Locked to one `sm_XX` chip family |
| Producer | `nvcc` frontend (`cicc`) | `ptxas` offline or GPU driver JIT |
| Startup cost | Driver Just-In-Time (JIT) compile delay | Zero compile delay at launch |
| Contributor role | Rarely written via inline `asm` | Read in profilers, never hand-written |

PTX acts as a stable contract across hardware generations. SASS is what the silicon actually decodes and runs.

## Where both sit in the fak stack

In `fak`, PTX and SASS belong exclusively to the native CUDA inference backend enabled with `-tags cuda`. The pure-Go agent kernel (`internal/adjudicator` and `internal/kernel`) runs on the host CPU and never touches GPU assembly.

| Layer | Role in `fak` | Location |
|---|---|---|
| Go model runtime | Orchestrates forward pass and memory | `internal/model` |
| cgo and flat C ABI | Crosses the Go-to-C boundary | `internal/compute/cuda_backend.h` |
| CUDA C++ kernels | Implements `__global__` device math | `internal/compute/cuda/` |
| PTX intermediate | Portable virtual assembly from `nvcc` | Embedded via `code=compute_XX` |
| SASS machine code | Native instructions from `ptxas` | Embedded via `code=sm_XX` |
| GPU silicon | Executes SASS on `sm_80` through `sm_120` | NVIDIA RTX and datacenter GPUs |

## How fak packages both in one binary

Because new NVIDIA architectures ship frequently, shipping only SASS breaks on newer GPUs. Shipping only PTX forces slow JIT compilation on every cold start.

### The declared architecture matrix

`fak` solves this with a fat binary declared in [cuda_arch.txt](../../internal/compute/cuda_arch.txt). That manifest lists six native SASS targets spanning Ampere through Blackwell:

| Target | GPU Architecture |
|---|---|
| `sm_80` | Ampere |
| `sm_89` | Ada Lovelace |
| `sm_90` | Hopper |
| `sm_100`, `sm_103`, `sm_120` | Blackwell |

Optional arch-specific and family-specific targets live separately in [cuda_arch_specific.txt](../../internal/compute/cuda_arch_specific.txt). Those include `sm_100a`, `sm_103a`, and `sm_100f`, where `a` targets one exact chip and `f` targets an instruction family.

### How ParseCUDAArchMatrix emits flags

The Go build helper `ParseCUDAArchMatrix` in [internal/computebuild/cuda.go](../../internal/computebuild/cuda.go) turns those files into `nvcc -gencode` flags:

```text
-gencode arch=compute_80,code=sm_80        # embeds native SASS for sm_80
...
-gencode arch=compute_120,code=sm_120      # embeds native SASS for sm_120
-gencode arch=compute_120,code=compute_120 # embeds one forward-compatible PTX floor
```

Each `code=sm_XX` entry embeds native SASS so known GPUs launch without JIT delay. The single `code=compute_120` entry embeds one PTX floor so future drivers can JIT-compile at runtime.

The validator in [cmd/fak/cudaarch.go](../../cmd/fak/cudaarch.go) and `internal/cudaarch` verifies that Linux, Windows, Docker, and docs agree on this exact set.

## When fak writes inline PTX

By default, `fak` writes standard CUDA C++ so `nvcc` and `ptxas` handle register allocation and instruction scheduling. Hand-writing PTX is avoided unless the compiler cannot emit a required hardware instruction from C++.

### Specialized tensor-core and copy primitives

In [internal/compute/cuda/fattn_mma_hd256.cuh](../../internal/compute/cuda/fattn_mma_hd256.cuh), the flash-attention kernel uses inline PTX `asm("mma.sync.aligned.m16n8k16...")` to drive tensor-core matrix multiply-accumulate units directly.

Similarly, modern kernels use inline PTX for asynchronous global-to-shared copies (`cp.async`) and matrix-layout loads (`ldmatrix`). Outside those primitives, plain CUDA C++ remains the standard path.

## How reading SASS drives real speedups

Contributors never write SASS by hand, because instruction encoding is undocumented and changes every chip generation. Instead, reading SASS reveals what the compiler actually emitted when profiling disagrees with expectations.

### Removing hidden 64-bit conversions

In the [expert GEMV climb](../benchmarks/published/aegis2-inkling2-expert-gemv-climb/RESULTS.md), General Matrix-Vector multiply (GEMV) latency tracked super-block count instead of memory bytes. Inspecting SASS for `k_ink2_expert_iq` revealed eight `I2F.U64` instructions per lane per super-block.

Casting an `unsigned long long` byte to `float` had forced expensive 64-bit integer-to-float conversions. Switching to an exact 32-bit conversion eliminated `I2F.U64` completely. That change cut microbench time from 621 µs to 177 µs (3.5×) and lifted decode by +9.5%.

### Verifying wide vectorized memory loads

In the [fused decode climb](../benchmarks/published/aegis2-inkling2-fused-climb/RESULTS.md), SASS inspection compared the baseline `k_q8_gemm` against a new `k_ink2_q8_gemv` kernel. The baseline emitted 94 scalar `LDG.E` loads per thread.

The vectorized kernel collapsed those into 12 wide 16-byte `LDG.*.128` loads plus 6 scalar scale loads. That change lifted end-to-end decode from 117.6 tok/s to 120.9 tok/s (+2.8%) with bit-identical outputs.

### Inspecting SASS locally

To inspect compiled SASS from a CUDA object or binary, run NVIDIA's disassembler:

```bash
cuobjdump --dump-sass path/to/binary_or_lib.a
```

Pair disassembly with cycle-level profiling in [GPU clock cycles](gpu-cycles.md) before changing kernel code.

## Related pages

- [What is a CUDA kernel?](what-is-a-cuda-kernel.md): separates `fak`'s Go agent kernel from HPC and CUDA `__global__` kernels.
- [Hardware ISA Level 3: PTX, SASS, and tensor cores](hardware-isa/level-3-the-gpu-isa-ptx-sass-and-tensor-cores.md): the deeper five-rung hardware instruction-set lesson.
- [GPU clock cycles](gpu-cycles.md): how `fak` converts kernel execution time into Streaming Multiprocessor (SM) clock cycles.
- [Hardware portability via the compute HAL](hardware-portability.md): how `internal/compute` swaps CPU, CUDA, and other backends behind one interface.

## Machine-Queryable SASS, Cubin ABI, and Cross-Vendor Datasets

Versioned structured datasets backing this explainer live in [docs/data/sass/README.md](../data/sass/README.md) (`internal/compute/sasscorpus` Go package; `fak-dev sass-corpus <summary|query|show|check>`):

- `fak_kernel_sass_corpus.jsonl` + `fak_climb_pairs.jsonl` — `fak` CUDA, Metal, AVX-512, NEON, and RDNA 3.5 kernel profiles alongside verified optimization climbs (`I2F.U64` fix, `k_ink2_expert_nvfp4` v1->v2, `LDG.*.128`, `OMMA.SF` on `sm_120f`).
- `ptx_cuda_to_sass_lowering.jsonl` — PTX/CUDA to SASS lowering pairs and anti-pattern remediation rules.
- `nvidia_microarch_and_cubin_abi.json` + `.jsonl` — `sm_80..sm_120f` SM tables, bits `105–127` scheduling control fields, 8-section ELF-64 cubin anatomy, `EIATTR_*` opcodes, and `c[0x0][0x380]+` ABI slots.
- `cross_vendor_baremetal_isa.jsonl` — Apple Silicon Metal, x86-64 AVX-512, ARM64 NEON, and AMDGPU `gfx1151` Rosetta equivalences and roofline envelopes.
