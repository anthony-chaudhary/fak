---
title: "Campaign record: Inkling-2-Mini resident CUDA decode on rtx5080-host RTX 5080"
description: "Campaign record, not a general claim: read the page's status and envelope before quoting it. fak rtx5080-host-inkling2-resident-cuda (2026-11-23): Inkling-2-Mini resident CUDA decode on rtx5080-host RTX 5080."
---

# Inkling-2-Mini resident CUDA decode on rtx5080-host RTX 5080 (2026-11-23)

Machine-readable receipt: [`perf-receipt-v2.json`](perf-receipt-v2.json). Raw logs are not shipped in this public tree; raw receipt retained in the private source tree (abba-resident-step6.txt, sha256 4930f4694c5111fa); raw receipt retained in the private source tree (abba-resident-step5.txt, sha256 1564f5e4336014ae); raw receipt retained in the private source tree (abba-resident-eager.txt, sha256 4fa8ffd675a6325b); raw receipt retained in the private source tree (abba-resident-graph.txt, sha256 92ccec854bfd1381); raw receipt retained in the private source tree (profile-step6.txt, sha256 4d24a9823dbd48df).

## Result

| | decode tok/s (127 steps, ABBA, profile off) | ms/token |
|---|---|---|
| fak d09931ed93 (host-driven per-matrix device MatVec) | 6.31 / 6.32 | 158.4 |
| fak 60b536f89f (resident forward + graph replay) | **82.55 / 82.54** | 12.11 |
| llama.cpp ad50351f5, llama-bench tg128 (same card, same GGUF; measured 2026-11-22 with zero prompt context, different harness and day) | 80.99 | 12.35 |

- The resident path (2026-11-23 ABBA run) measured 82.55 tok/s against 6.31 tok/s for d09931ed93, same box and same run. Against llama.cpp ad50351f5 llama-bench tg128 (80.99 tok/s, measured 2026-11-22 on the same card and GGUF with zero prompt context), it is 82.55 vs 80.99 tok/s. best available comparison: different harness and day (fak Go ABBA bench 2026-11-23 vs llama-bench 2026-11-22, zero prompt context). Both figures are backed by raw receipt retained in the private source tree (abba-resident-step6.txt, sha256 4930f4694c5111fa) and raw receipt retained in the private source tree (probes.jsonl, sha256 cadc8aec34774ec9), so read 82.55 vs 80.99 tok/s as rough parity, not a lead. (corrected 2026-12-07: the llama row uses a different harness and day; the 2026-11-24 trunk measured 104.65 tok/s on this card, so this is no longer the current fak figure)
- Greedy output: 64/64 tokens identical to the llama.cpp CPU oracle on the acceptance prompts (capitals, fibonacci), and 32/32 on chat-template.
- passphrase-recall-1946 (added in e4de7e2213) is red on **both** CUDA paths:
  - The resident path diverges at decode token 10; the older device path diverges at token 11.
  - llama.cpp's own top two candidates are 0.21 nats apart there, and they flip with `-ub 512`.
  - Tokens 0–9 match after 1946 context tokens, so the local ring KV works past the 1024-token window.

## What changed

The public lane `ticket-inkling2-cuda-decode-resident-20261122`, commit 60b536f89f:

- `internal/compute/cuda/inkling2_loop.cuh` holds the small-op kernels:
  - RMS and depth-mix
  - the fused loop-controller down GEMV and its apply step
  - short conv with dynamic taps
  - q/r/k/v post-processing with the KV ring append
  - relative-bias sink attention
  - warp top-8 routing
  - SITU, the MoE combine, and multi-block softcap+argmax
- The same file has expert-indexed GEMVs for NVFP4, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and Q3_K. The expert ids stay on the device, and the per-expert scale is applied when the output is written.
- `internal/ggufload/inkling2loop_resident.go` is the forward driver. A deterministic per-token arena makes device addresses repeat from token to token, so a single captured CUDA graph replays every token.
- Each token costs one H2D (embedding row plus position) and one 4-byte D2H (argmax).
- Opt-outs: `FAK_INKLING2_RESIDENT=0` switches back to the host-driven path, and `FAK_INKLING2_GRAPH=0` runs eagerly.

## Climb (token-time delta per step)

| step | decode tok/s | protocol |
|---|---|---|
| 1 resident forward, eager | 6.25/6.32 → 33.23/33.24 | ABBA 127 |
| 2 parallel route/qkv/argmax, NVFP4 shared-x | 46.2 | single run, 31 steps |
| 3 one-pass mix and RMS at 1024 threads; graph replay on by default | 60.32/60.26 | ABBA 127 |
| 4 expert scale folded into the GEMV; parallel softmax exp | 65.82 | single run |
| 5 attend weights in shared memory, 512 threads | 77.86/79.24 | ABBA 127 |
| 6 controller pair-RMS fused into the down GEMV | 82.55/82.54 | ABBA 127 |

## Next binding kernel

The profile-on run is [`receipts/profile-step6.txt`](receipts/profile-step6.txt): 15.8 GPU ms/token across 1689 ops.

1. `k_ink2_expert_nvfp4` is 16% of GPU time (33.05 us/call, 78 calls per token). No byte count is recorded, so no bandwidth figure is stated (corrected 2026-12-07: the 540 GB/s-of-960 figure is not in the raw profile, which records no byte count; raw receipt retained in the private source tree (profile-step6.txt, sha256 4d24a9823dbd48df). The same figure appears only as unreconciled text in the machine-readable receipt perf-receipt-v2.json, so it stays struck). A wider-load or tensor-core NVFP4 expert GEMV is the next move.
2. The 197 Q8 activation quantizations per token are redundant: q, gate, rel and sink all quantize the same input.
3. The IQ3_XXS, IQ2_S and IQ3_S expert GEMVs take about 100 µs per call.
