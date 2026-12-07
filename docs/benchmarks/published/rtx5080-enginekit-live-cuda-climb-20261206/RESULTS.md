# RTX 5080 Live Autonomous CUDA Kernel Hill-Climb Receipt (`[HW-WITNESSED]`)

**Issue:** `anthony-chaudhary/fak#14685` (related: `#14672`, `#14681`, `#14697`) · **Date:** `2026-12-06` (`2026-12-06T18:27:39Z`) · **Artifact:** [`receipt.json`](receipt.json)

## Environment

- **GPU:** NVIDIA GeForce RTX 5080 (`sm_120` / `sm_120f`, 16,303 MiB VRAM)
- **Driver / CUDA:** `620.73.04` / CUDA `13.5` (`V13.5.37`)
- **Model:** `SmolLM2-135M-Instruct-Q8_0.gguf` (single continuous `fak-cuda serve` process, `151,430,400` bytes resident weights)
- **Revisions:** `fak@4100919d8e` (`rollback op`), `fak@efec0ef82e` (`#14681` include-order + GDN), `fak@41de4b92f0` (`#14672` unification + batch launches), `fak@45e7c9910a` (`fcuda_zero` CUDA build fix)
- **12-Slot CUDA Unit Witness:** `go test -tags cuda -count=1 -v ./internal/compute -run TestCUDAHotReload` — **19/19 PASS in `0.399s`** (NVRTC cold compile `sm_120`: `5.522 ms`)

## Live ABBA Hill-Climb Summary (`0` Bytes Weight Re-Upload)

| Slot | Mode / Rungs | Tournament Wall | Winner Kernel | Kernel Speedup | Live Decode Launches | ABBA Decode `tok/s` (`A -> B`) | TTFT (`A -> B`) | Bad Rung Rejected | Greedy Parity & Rollback |
|---|---|---:|---|---:|---:|---|---|---|---|
| **`q8_0_gemv`** | `--mode http` (4 rungs) | `132.89 ms` (`compile=63.65 ms`) | `r2_q8_dual_acc_int4.cu` (`gen 1`, `launches=51`) | `1.0068x` (`2.737 -> 2.718 us`) | **`107,188`** | **`394.48 -> 410.85`** (**`+4.15%`**) | `3.19 -> 2.95 ms` | `max_abs_diff=17.81` (**REJECTED**) | `128/128` exact, `0 B` re-upload, explicit `op` rollback PASS |
| **`rope`** | `--mode http` (4 rungs) | `94.12 ms` (`compile=33.20 ms`) | `r1_rope_sincos.cu` (`gen 1`, `launches=51`) | **`1.5199x`** (`4.989 -> 3.282 us`) | **`30,480`** | **`393.88 -> 412.17`** (**`+4.64%`**) | `2.82 -> 2.72 ms` | `max_abs_diff=6.52` (**REJECTED**) | `128/128` exact, `0 B` re-upload, explicit `op` rollback PASS |
| **`q4k_gemv`** | `--mode cli` (`fak engine climb --gateway --op q4k_gemv --tournament --concurrency 4`) | `66.86 ms` (**`59.82 cand/s`**) | `r1_q4k_paired_ldg.cu` (`gen 1`) | **`1.1204x`** (`1.537 -> 1.372 us`) | `0` (Q8_0 model) | `395.45 -> 395.18` (neutral) | `3.16 -> 2.97 ms` | `max_abs_diff=1952.55` (**REJECTED**) | `max_abs_diff=0`, `0 B` re-upload, explicit `op` rollback PASS |

## Reproduce

```sh
go run ./cmd/fak-dev build-cuda build --arch=sm_120f
go test -tags cuda -count=1 -v ./internal/compute -run TestCUDAHotReload
fak-cuda serve --model <path/to/SmolLM2-135M-Instruct-Q8_0.gguf>
fak engine climb --gateway --op q4k_gemv --tournament --concurrency 4
```

## Scope & Caveats

- Proves autonomous multi-rung CUDA PTX tournament hill-climbing (`NVRTC` `sm_120` compilation, device parity gating, bad-rung rejection, zero weight re-upload across swaps, and explicit per-`op` rollback) against a single live `fak-cuda serve` process.
- Bandwidth ceiling for 151.4 MB `SmolLM2-135M-Instruct-Q8_0` weights on RTX 5080 GDDR7 (`~960 GB/s`) is `~6,339 tok/s`; live single-stream decode at 135M scale (`~394-412 tok/s`) is launch-overhead and memory-latency bound.
- `q4k_gemv` tournament micro-benchmarked at `59.82 cand/s` (`1.12x` kernel speedup, `max_abs_diff=0`) against `fak-cuda serve`, with `0` live `q4k_gemv` decode launches because the loaded model weights are `Q8_0`.
