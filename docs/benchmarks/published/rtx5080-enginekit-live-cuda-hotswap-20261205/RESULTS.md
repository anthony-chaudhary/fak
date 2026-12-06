# RTX 5080 Live CUDA PTX Kernel Hot-Swap Receipt (`[HW-WITNESSED]`)

**Issue:** `anthony-chaudhary/fak#14656` · **Date:** `2026-12-06` · **Artifact:** [`receipt.json`](receipt.json)

## Environment

- **GPU:** NVIDIA GeForce RTX 5080 (`sm_120`, 16,303 MiB VRAM)
- **Driver / CUDA / Go:** `620.73.04` / CUDA `13.5` (`V13.5.37`) / `go1.27.4` (`linux/amd64`)
- **Model:** `SmolLM2-135M-Instruct-Q8_0.gguf` (in-process `pkg/enginekit/runtime` CUDA backend)
- **Hot-swappable slot:** `argmax_f32` (`cudaLibraryLoadData` / `cudaLibraryGetKernel` / `cudaLaunchKernel`, loaded in-process via `POST /v1/engine/mcp` `engine_reload` with `--toolchain nvcc-ptx`)

## Witnessed Results

| Metric | Measured Result | Notes |
|---|---|---|
| **Greedy token parity (before vs after swap)** | **64 / 64** matched | Warp-shuffle PTX argmax kernel vs built-in `k_argmax` |
| **Post-rollback parity (after rejected broken PTX)** | **64 / 64** matched | Broken PTX rejected; incumbent PTX kept serving |
| **Live PTX slot executions on GPU** | **63** launches | 1 prefill + 63 greedy decode steps on swapped PTX |
| **Decode rate (before -> after swap)** | **426.54 -> 429.41 tok/s** | Single-stream greedy `max_tokens=64` |
| **Device weight re-upload across swap** | **0 bytes** (`0 GiB`) | `272 -> 272` weight allocs; `538,060,032 -> 538,060,032` live bytes |
| **Device probe parity gate (good PTX)** | **14 / 14** probes | Bit-exact index match (`generation=1`) |
| **Broken PTX parity gate & rollback** | `rolled_back` (`auto_rolled_back=true`) | `reload.rolled_back` event emitted; `rejected=1`, `unload_errors=0` |

## Reproduce

```sh
go run ./cmd/fak-dev build-cuda build --arch=sm_120f
FAK_LIVE_CUDA_HOTSWAP_GGUF=<path/to/SmolLM2-135M-Instruct-Q8_0.gguf> \
  go test -tags cuda -v ./pkg/enginekit/runtime -run TestLiveCUDAKernelHotSwap -count=1
```

## Scope & Caveats

- Proves live `nvcc-ptx` in-process hot-swap, device-probe parity gating, zero weight re-upload, and automatic rollback on the `argmax_f32` slot during real CUDA token decoding on `SmolLM2-135M-Instruct-Q8_0.gguf`.
- Uncaptured / non-graph `cudaBackend.Argmax` slot path; `c-cc` host shared-library `dlopen` and larger multi-op CUDA-Graph kernel hot-swaps remain separate scope.
