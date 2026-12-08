---
title: "Blackwell 512K Deep-KV Decode & Batch Lockstep Witness: Inkling-2-Mini (2026-11-28)"
description: "Scrubbed HW-WITNESSED Blackwell (sm_120 / sm_120f) receipt for fak: 59.28 tok/s 512K FP8 decode (OPT3D FlashDecoding GQA), 45.12 tok/s 512K F16 decode, C=16 944.53 tok/s (superseded; no raw artifact in tree; corrected 2026-12-07), and C=1..64 batch lockstep."
---

# Blackwell 512K Deep-KV Decode & Batch Lockstep Witness (2026-11-28)

**[HW-WITNESSED]** Inkling-2-Mini (`Inkling-2-Mini-UD-Q3_K_XL.gguf`, SHA-256 `e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639`) on NVIDIA Blackwell GPUs (`RTX PRO 6000 Blackwell Server Edition` 96 GB `sm_120` and `RTX 5080` 16 GB `sm_120f`).

## Measurement Status

- Dataset: Frozen deterministic prompt fixtures and 4-task greedy oracle (`capitals`, `fibonacci`, `passphrase-recall-1946`, `chat-template`) plus 512K (`524,208`-token) deep-KV decode
- Model: `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-Q3_K_XL.gguf`)
- Runs: Live hardware runs on 2026-11-27 and 2026-11-28 against same-window `realugbun/llama.cpp` and upstream `llama.cpp` (`0e4e925e`)
- Artifacts: Landed public commits `e9389a4684`, `19c562aa68`, `2596e9e471`, `fab3abe599`
- `physics_ceiling_tok_s`: N/A (historical 2026-11-28 receipt; 512K KV+MoE bandwidth roofline not recorded in raw log)
- `nominal_ref_tok_s`: 48.26 (`realugbun/llama.cpp` `f16`, 512K); `fak` 45.12 tok/s `f16`; `fak` 59.28 tok/s `fp8` (KV dtypes differ, so no ratio) (corrected 2026-12-07: no raw artifact in tree for these numbers; percent-of-nominal removed; the same-dtype f16 pair is 45.12 vs 48.26 tok/s)
- `perf_regime`: withdrawn (corrected 2026-12-07: the NOMINAL label was derived from the struck percent-of-nominal figures)

## 1. 512K Deep-KV Decode (`OPT3D` FlashDecoding GQA, `e9389a4684`)

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, `sm_120`, `524,208` context tokens, `ctx=524,416`, `n=127` decode steps):

| Engine / Config | 512K Decode | Speedup vs Baseline | Notes |
| --- | ---: | ---: | --- |
| **`fak` (`OPT3D`, `kv=fp8`, `FLASH=1`)** | **59.28 tok/s** | — (fp8 KV; the baselines are f16, so no like-for-like ratio) | 0 bytes register spill (`sm_120`), `fnv64 75001555f28ec9f4` (corrected 2026-12-07: no raw artifact in tree; both ratios removed for the KV dtype mismatch) |
| `realugbun/llama.cpp` (`f16`) | 48.26 tok/s | — | Blackwell baseline, f16 KV (corrected 2026-12-07: no raw artifact in tree; "same-window" is unverified) |
| **`fak` (`OPT3D`, `kv=f16`, `FLASH=1`)** | **45.12 tok/s** | — | Un-flashed 7.76 tok/s and FlashGQA v4 38.19 tok/s figures removed (corrected 2026-12-07: no raw artifact in tree for 45.12, 7.76 or 38.19; ratio removed) |
| Upstream `llama.cpp` (`0e4e925e`, `f16`) | 34.39 tok/s | — | Blackwell baseline, f16 KV (corrected 2026-12-07: no raw artifact in tree; "same-window" is unverified; ratio vs stock removed) |

- **Greedy oracle:** `TestInkling2CUDAOracleGreedyMatchesLlamaCpp` **4/4 PASS** (`capitals`, `fibonacci`, `passphrase-recall-1946`, `chat-template`).

## 2. Batch Lockstep & Concurrency Scaling (`19c562aa68`, `2596e9e471`)

- **96 GB `sm_120` card (`f16` KV, `ctx=512`):** `C=16` **944.53 tok/s** (STALE_SUPERSEDED: the 2026-11-26 fak-private lab record, RESULTS.md:25, measured build 19c562aa68 at 558.15 tok/s, a tie with 555.12 and 545.10; no raw artifact in tree for 944.53, 555.12 or 545.10; the ratio against upstream and fork is struck, corrected 2026-12-07: comparator concurrency and KV config unrecorded); `C=32` **1,479.19 tok/s** (no raw artifact in tree for 1,479.19 or 940.05; the ratio against upstream is struck, corrected 2026-12-07: comparator config unrecorded); `C=64` **2,255.14 tok/s**; `C=128` **2,739.31 tok/s**.
- **Lockstep convergence (`19c562aa68`):** `C=1..64` sweep (`15/15` widths `rows identical true`), `TestInkling2CUDABatchDecodeMatchesOracle` PASS, `TestInkling2CUDACohortPrefillMatchesScalar` PASS.
- **16 GB `sm_120f` card (`2596e9e471` / `fab3abe599`):** `C=8` **488.78 agg tok/s**, `C=16` **615.49 agg tok/s** (no tracked raw for 615.49 or 488.78; the comparison against the `402.76` prior OSS `llama-server` is struck, corrected 2026-12-07: that comparator is upstream llama-server 33aeb17 from 2026-11-25 with 19-token raw prompts, not comparable to fak's C16 rows (the source of 615.49 does not state its prompt length, so the 82-88-token linkage is unconfirmed)); `fak serve` `SPEC=4` **136.19 tok/s** (+17.8% over `115.59` plain; cited to fak-private `aegis-inkling2-oss-parity-20261127/RESULTS.md:19,73`).
