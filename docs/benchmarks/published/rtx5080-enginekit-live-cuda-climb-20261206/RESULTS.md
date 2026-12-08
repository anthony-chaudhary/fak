# CUDA lab GPU Live Autonomous CUDA Kernel Hill-Climb Receipt (`[HW-WITNESSED]`)

## Audit correction (2026-12-07)

- `q8_0_gemv` live ABBA decode `394.48 -> 410.85` tok/s (+4.15%): the raw phases in `receipt.json` (`runs.q8_0_gemv.phases`) confirm the numbers, but this is one run with n=2 per arm. The decode gain (+4.15%) is well above the kernel's own micro-benchmark gain of +0.68% (receipt `speedup_x` 1.00684 on unrounded kernel times; the rounded `2.737 -> 2.718` us would read +0.70%), and no in-situ kernel profile is recorded, so the decode gain is not attributed to that kernel. Corrected: the ABBA gain exceeds the micro-benchmark gain and its cause is not profiled (`receipt.json`, `runs.q8_0_gemv`).
- `q4k_gemv` kernel speedup `1.1204` (`1.537 -> 1.372` us, winner `r1_q4k_paired_ldg.cu`): the unmodified baseline copy `r0_q4k_baseline.cu` measured `1.0792` in the same micro-tournament run (`1.537 -> 1.424` us), so the winner's margin is within this harness's own spread. Single run, no repeat (`receipt.json`, `runs.q4k_gemv_cli.tournament_raw.rungs[0,1]`).
- `q4k_gemv` winner `max_abs_diff=0` and "greedy parity": `receipt.json` records only `parity: {checked: true, passed: true}` for the winning rung, with no `max_abs_diff` value. Recorded `max_abs_diff` values are for the failing rungs (`0.000488` for `r2`, `1952.55` for `r3`). Corrected: winner parity gate passed; greedy parity exact on the Q8_0 run (`runs.q4k_gemv_cli.phases[0].greedy_parity_exact`). `max_abs_diff=0` is not in the receipt for this kernel.
- `q4k_gemv` tournament "59.82 cand/s, kernel speedup 1.12, max_abs_diff=0": candidate rate `59.8247` matches `candidates_per_sec` (4 candidates in 66.862 ms). The speedup is the margin above, within the baseline-copy spread. The `max_abs_diff=0` is not recorded for the winner.
- "Bandwidth ceiling ~6,339 tok/s; live decode is launch-overhead and memory-latency bound": the arithmetic `151,430,400 B / 960 GB/s` is correct, but 960 GB/s is the CUDA lab GPU spec-sheet figure, not a measured bandwidth here. No profiler data (Nsight, ncu) is in the receipt, so the bottleneck attribution is unproven. Measured single-stream decode across phases is 393.44 to 413.02 tok/s (`receipt.json`, `runs.*.phases.decode_tok_per_sec`).
- Round 7 (table and scope lines): the `q4k_gemv` Greedy Parity cell and the Scope line no longer assert `max_abs_diff=0` for the winner; the receipt carries only `parity: {checked: true, passed: true}` for the winning rung (`receipt.json`, `runs.q4k_gemv_cli.tournament_raw.rungs`). The `1.12x` multiplier is replaced by the absolute kernel times `1.537 -> 1.372 us` against the `1.424 us` baseline copy (single run).
- Round 8 (Kernel column): every row of the Kernel column now shows absolute kernel times (`2.737 -> 2.718 us`, `4.989 -> 3.282 us`, `1.537 -> 1.372 us` with baseline copy `1.424 us`, single run). The `1.0068x` and `1.5199x` multipliers and the bare `1.1204` cell are removed from the table; the ratio `1.120408163` survives only as receipt `runs.q4k_gemv_cli.tournament_raw.overall_speedup_x`.

Original body below is kept as historical record.

**Issue:** `anthony-chaudhary/fak#14685` (related: `#14672`, `#14681`, `#14697`) · **Date:** `2026-12-06` (`2026-12-06T18:27:39Z`) · **Artifact:** [`receipt.json`](receipt.json)

## Environment

- **GPU:** NVIDIA GeForce CUDA lab GPU (`sm_120` / `sm_120f`, 16,303 MiB VRAM)
- **Driver / CUDA:** `620.73.04` / CUDA `13.5` (`V13.5.37`)
- **Model:** `SmolLM2-135M-Instruct-Q8_0.gguf` (single continuous `fak-cuda serve` process, `151,430,400` bytes resident weights)
- **Revisions:** `fak@4100919d8e` (`rollback op`), `fak@efec0ef82e` (`#14681` include-order + GDN), `fak@41de4b92f0` (`#14672` unification + batch launches), `fak@45e7c9910a` (`fcuda_zero` CUDA build fix)
- **12-Slot CUDA Unit Witness:** `go test -tags cuda -count=1 -v ./internal/compute -run TestCUDAHotReload` — **19/19 PASS in `0.399s`** (NVRTC cold compile `sm_120`: `5.522 ms`)

## Live ABBA Hill-Climb Summary (`0` Bytes Weight Re-Upload)

| Slot | Mode / Rungs | Tournament Wall | Winner Kernel | Kernel `us` (`A -> B`) | Live Decode Launches | ABBA Decode `tok/s` (`A -> B`) | TTFT (`A -> B`) | Bad Rung Rejected | Greedy Parity & Rollback |
|---|---|---:|---|---:|---:|---|---|---|---|
| **`q8_0_gemv`** | `--mode http` (4 rungs) | `132.89 ms` (`compile=63.65 ms`) | `r2_q8_dual_acc_int4.cu` (`gen 1`, `launches=51`) | `2.737 -> 2.718 us` | **`107,188`** | **`394.48 -> 410.85`** (**`+4.15%`**) | `3.19 -> 2.95 ms` | `max_abs_diff=17.81` (**REJECTED**) | `128/128` exact, `0 B` re-upload, explicit `op` rollback PASS |
| **`rope`** | `--mode http` (4 rungs) | `94.12 ms` (`compile=33.20 ms`) | `r1_rope_sincos.cu` (`gen 1`, `launches=51`) | **`4.989 -> 3.282 us`** | **`30,480`** | **`393.88 -> 412.17`** (**`+4.64%`**) | `2.82 -> 2.72 ms` | `max_abs_diff=6.52` (**REJECTED**) | `128/128` exact, `0 B` re-upload, explicit `op` rollback PASS |
| **`q4k_gemv`** | `--mode cli` (`fak engine climb --gateway --op q4k_gemv --tournament --concurrency 4`) | `66.86 ms` (**`59.82 cand/s`**) | `r1_q4k_paired_ldg.cu` (`gen 1`) | **`1.537 -> 1.372 us`** (baseline copy `1.424 us`, single run) | `0` (Q8_0 model) | `395.45 -> 395.18` (neutral) | `3.16 -> 2.97 ms` | `max_abs_diff=1952.55` (**REJECTED**) | winner parity gate passed (`receipt.json` `parity`; no `max_abs_diff` recorded for the winner), `0 B` re-upload, explicit `op` rollback PASS |

## Reproduce

```sh
go run ./cmd/fak-dev build-cuda build --arch=sm_120f
go test -tags cuda -count=1 -v ./internal/compute -run TestCUDAHotReload
fak-cuda serve --model <path/to/SmolLM2-135M-Instruct-Q8_0.gguf>
fak engine climb --gateway --op q4k_gemv --tournament --concurrency 4
```

## Scope & Caveats

- Proves autonomous multi-rung CUDA PTX tournament hill-climbing (`NVRTC` `sm_120` compilation, device parity gating, bad-rung rejection, zero weight re-upload across swaps, and explicit per-`op` rollback) against a single live `fak-cuda serve` process.
- Bandwidth ceiling for 151.4 MB `SmolLM2-135M-Instruct-Q8_0` weights on CUDA lab GPU GDDR7 (`~960 GB/s`) is `~6,339 tok/s`; live single-stream decode at 135M scale (`~394-412 tok/s`) is launch-overhead and memory-latency bound.
- `q4k_gemv` tournament micro-benchmarked at `59.82 cand/s` (kernel `1.537 -> 1.372 us` vs baseline copy `1.424 us`, single run; no `max_abs_diff` recorded for the winner) against `fak-cuda serve`, with `0` live `q4k_gemv` decode launches because the loaded model weights are `Q8_0`.
