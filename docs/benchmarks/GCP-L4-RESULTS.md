---
title: "fak-cuda on a real GCP L4, measured"
description: "The completed GCP head-to-head for Qwen2.5-3B Q8_0: llama.cpp CUDA, fak-cpu, and fak-cuda on one GPU with the 128 GB host-memory shape used for the completed run."
---

# GCP-L4-RESULTS - fak-cuda on one real GCP L4

Issue #18 asked for the missing fak-cuda device number from the GCP L4
head-to-head. The earlier cheap L4 shape (`g2-standard-8`, 32 GB RAM) had already
proved the build bug was fixed, but `modelbench-cuda` was SIGKILLed while loading
the f32 device path. The successful rerun uses the same single NVIDIA L4 GPU class
on `g2-standard-32` (32 vCPU, 128 GB RAM), so the earlier host-memory limit is avoided (the OOM cause is not separately verified; corrected 2026-12-07),
without switching to Hopper.

Closure gate for #18: the raw artifact below (a private gitignored run dir, not in the tree)
is expected to report `fak-cuda.ok=true`, backend `selected: "cuda"`, tier `sm_89`, and nonzero
prefill/decode tok/s. (Corrected 2026-12-07: no committed file contains `fak-cuda.ok`; the
catalog row for this run has null tok/s and no backend or tier fields.)

## Run

| | |
|---|---|
| GPU | NVIDIA L4, 23,034 MiB, `arch=sm_89` |
| Machine | GCP `g2-standard-32`, 1x L4, 32 vCPU, 128 GB RAM, `us-central1-b` |
| Model | Qwen2.5-3B-Instruct, `qwen2.5-3b-instruct-q8_0.gguf` |
| Harness | `python tools/gcp_bench.py --tier g2-l4-32 --zone us-central1-b --engine all --max-run-hours 2` |
| Artifacts | `experiments/benchmark/catalog.json` (durable index — survives absent run dirs). The raw run dir `experiments/benchmark/runs/by-machine/gcp-g2-l4-32/20260629T132955Z-gcp/` is private-by-default (gitignored: fleet infra tells); regenerate it via the Harness row above. |

## Head-to-head (single-stream, pp512 / tg128)

| Engine | Backend | Precision | Prefill tok/s | Decode tok/s |
|---|---|---|--:|--:|
| llama.cpp | llama.cpp CUDA (corrected 2026-12-07: no raw run artifact committed; llama flags not recorded) | Q8_0 | 6,638.3 | 70.8 |
| fak-cpu | fak-in-kernel pure-Go, CPU only (corrected 2026-12-07: no raw run artifact committed) | Q8_0 | 78.2 | 8.62 |
| fak-cuda | fak-in-kernel via compute HAL `cuda` (corrected 2026-12-07: backend selection only; a 2026-07-08 witness on sm_89 found degenerate output, so this is not a valid performance point) | f32 | 16.6 | 18.7 |

The fak-cuda row reports backend `selected: "cuda"` with tier `sm_89` (harness flags
`-backend cuda -require-non-reference`), but output coherence was not checked for that run.
Corrected 2026-12-07: a 2026-07-08 witness on sm_89 found `fak --backend cuda` emitting
degenerate output (a 2026-07-08 private agent-memory note, not in this repo). The rows are
not like-for-like: fak-cuda runs f32 weights while the llama row is Q8_0, and no same-run
ordering is witnessed here.

## What changed from the failed L4 run

The failed `gcp-g2-l4/20260624T142454Z-gcp` rerun reached CUDA build success on
sm_89, then the VM killed `modelbench-cuda`. This rerun keeps one L4 but uses the
128 GB host-memory shape. That is the likely reason fak-cuda can load and complete (not separately verified; corrected 2026-12-07); the original
32 GB proof tier remains useful for cheap plumbing checks, not for this f32
Qwen2.5-3B fak-cuda row.
