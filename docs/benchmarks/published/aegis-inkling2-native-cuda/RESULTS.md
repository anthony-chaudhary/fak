---
title: "Campaign record: fak-native Inkling-2-Mini: token-identical to llama.cpp, first CUDA decode on RTX 5080 host RTX 5080"
description: "Campaign record, not a general claim: read the page's status and envelope before quoting it. fak rtx5080-host-inkling2-native-cuda (2026-11-22): fak-native Inkling-2-Mini: token-identical to llama.cpp, first CUDA decode on RTX 5080 host RTX 5080."
---

# RESULTS — fak-native Inkling-2-Mini: token-identical to llama.cpp, first CUDA decode on RTX 5080 host RTX 5080 (2026-11-22)

**[HW-WITNESSED]** rtx5080-host (RTX 5080 16 GB, sm_120, driver 615.78.08, CUDA 13.4).
Measure leases `hwl-21a815ec860c796e` (window 1) and `hwl-6eb995ebd7704248` (window 2). Both
leases were released. `fak-llama-qwen27b.service` was stopped for each window, restarted after it,
and confirmed `active` with `/health` ok.
(corrected 2026-12-07: `perf-receipt-v2.json` and `receipts/` are not shipped in this public tree; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 d9a26c2e2b0b2235); raw receipt retained in the private source tree (cuda-bench-run1.log, sha256 fdf5a75ffcf45783); raw receipt retained in the private source tree (cuda-bench-run2.log, sha256 92c90a84d4b9254c); raw receipt retained in the private source tree (host-oracle-parity.log, sha256 7f58653fa522918e); raw receipt retained in the private source tree (cuda-oracle-window2.log, sha256 0d616c71ca63a38d).)

## Verdict

fak now runs Thinking Machines Inkling-2-Mini (`inkling2_loop`) natively, both as a host reference
and fully resident on CUDA. Each path matched the llama.cpp `ad50351f5` CPU-oracle greedy output on 2 prompts × 32 tokens
(64 of 64 tokens; summary in `perf-receipt-v2.json`, which is not shipped in this public tree; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 d9a26c2e2b0b2235); the oracle outputs are retained there too: raw receipt retained in the private source tree (llamacpp-cpu-oracle-capitals.json, sha256 01aef1fb452be6fe); raw receipt retained in the private source tree (llamacpp-cpu-oracle-fibonacci.json, sha256 072137d1270e166f), 32 tokens each). Longer-context
recall is not matched: passphrase-recall-1946 diverged at decode token 10 in the 2026-11-24 crossbox run
(`aegis-inkling2-crossbox-hitl/RESULTS.md`). (corrected 2026-12-07: the raw parity logs are not shipped in this public tree; raw receipt retained in the private source tree (host-oracle-parity.log, sha256 7f58653fa522918e) and raw receipt retained in the private source tree (cuda-oracle-window2.log, sha256 0d616c71ca63a38d) show PASS for both prompts, and the
"token-identical" wording is qualified by the 1946-token result.)
The first CUDA decode (fak `d09931ed93`, 127 decode steps after a capitals prompt, profiling off) measured
**6.32 tok/s** on the RTX 5080 16 GB. llama.cpp `ad50351f5` llama-server (all on GPU, ctx 32768, n=3) measured
**80.37 tok/s** on the same card and GGUF in a separate baseline window (`aegis-inkling2-mini-oss-baseline/RESULTS.md`; median of 80.37, 80.38, 80.34; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 f23e1b88050a6e0d)); the llama-bench tg128 figure for the same build is 80.99 tok/s (`aegis-inkling2-resident-cuda/RESULTS.md:16`), a different harness, so the two baselines are not interchangeable.
best available comparison: different harnesses (fak bench vs llama-server), prompts and decode lengths (19-token capitals prompt, 127 steps vs 57-token prompt, 256 tokens), and separate windows, so no ratio is quoted. (corrected 2026-12-07: the earlier ratio is struck.)
The gap is not yet attributed: the 6.32 tok/s run had profiling off, so per-GEMV launch, Read and sync cost is a
hypothesis until a profile-ON run lands. (corrected 2026-12-07: no profile is in the receipt.)

| arm | engine @ rev | weights | placement | parity vs oracle | decode tok/s | state |
| --- | --- | --- | --- | --- | --- | --- |
| H | fak host reference, fak `88dde7a2e8` | UD-Q3_K_XL mainline GGUF | rtx5080-host CPU, f32 | 64/64 tokens | ~1.4 incl. prefill | MEASURED |
| C | fak CUDA, fak `d09931ed93` | same | all on GPU, 12.35 GiB in 298 allocations | 64/64 tokens | **6.32** (6.32, 6.32; 127 steps) | MEASURED |
| L1 | llama.cpp `ad50351f5` llama-server (ctx 32768, `-b 512 -ub 128`) | same | all on GPU | n/a (it is the oracle's engine) | 80.37 (n=3, median; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 f23e1b88050a6e0d)); llama-bench tg128 80.99 (see resident-cuda RESULTS.md) | `aegis-inkling2-mini-oss-baseline/RESULTS.md:36-37` (corrected 2026-12-07: the linked `<host>-inkling2-mini-oss-baseline-20261122/` directory is not shipped in this public tree; different harness from the fak bench) |

The oracle is llama.cpp `ad50351f5` llama-server on the CPU backend (`CUDA_VISIBLE_DEVICES=` empty,
`-ngl 0 -fa off`), greedy with `top_k 1`. Prompts are passed as token IDs with no BOS.
Script: `receipts/oracle.sh` (not shipped in this public tree; raw receipt retained in the private source tree (oracle.sh, sha256 50b580f031114e29)); outputs: `receipts/llamacpp-cpu-oracle-*.json` (not shipped in this public tree; raw receipt retained in the private source tree (llamacpp-cpu-oracle-capitals.json, sha256 01aef1fb452be6fe); raw receipt retained in the private source tree (llamacpp-cpu-oracle-fibonacci.json, sha256 072137d1270e166f)).
The CUDA load takes 15.0 s. Prefill runs one token at a time at 6.56 tok/s.

## What was learned

1. **The llama.cpp graph is a complete spec.** The Go port of `src/models/inkling2.cpp` and
   `inkling2-loop.cpp` matched on the first run. Detail that had to be exact:
   - ggml NVFP4 (type 40) experts carry a per-expert F32 `.scale`, applied after each expert matmul.
   - The rel-bias table gets a zero pad row, and the sink is subtracted on every key.
   - Dynamic conv taps run over lags 0..3.
   - The loop bank reads only the core blocks of the previous pass.
   - An independent 4-lens review found 0 mismatches.
2. **Activation rounding did not flip any greedy token.** CUDA rounds NVFP4 W4A16 activations to
   BF16 and quantizes Q8_0 activations to int8, while the oracle runs f32 on the CPU. All 64
   tokens still matched.
3. **One device allocation per expert slice does not fit.** That layout needs about 6,100
   allocations, and the run hit 127 `cudaMalloc` OOMs on 16 GB (window 1). Each 128-expert
   stack is now uploaded once, and each expert reads through a non-owning `compute.RowView`
   (the same idea as llama.cpp `mul_mat_id`). The result is 298 allocations and 12.35 GiB.
4. **fak's CUDA backend had no kernels for IQ2_S, IQ3_XXS and IQ3_S.** Those types hold 2.4 GiB
   of this GGUF's gate_up experts. Ported warp-per-row GEMVs pass device parity
   (`TestCUDAIQ2SIQ3XXSIQ3SGemvMatchesRef`).

## Next

The highest-value next step is to remove the per-GEMV host sync. That means keeping the small ops on
the device (depth mix, controllers, short conv, clip, rel-bias attention with sink, SITU MoE) and
then capturing a CUDA graph per token. The current loop pays a launch plus Read for each of roughly
1000 GEMVs per token (unsourced; no committed count). Its 6.32 tok/s (`d09931ed93`) works out to 158 ms/token; llama.cpp llama-server measured 80.37 tok/s (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 f23e1b88050a6e0d)), about 12.4 ms/token, in a separate harness. (corrected 2026-12-07: the per-GEMV host sync this paragraph proposes to remove was already removed in `60b536f89f`, which measured 82.55 tok/s, 12.11 ms/token, on the same host; see `aegis-inkling2-resident-cuda/RESULTS.md:15`.)
Not done: the DSpark MTP sidecar, a >1024-token SWA-window oracle, and the varloop checkpoint.

## Audit correction (2026-12-07)

- Two llama.cpp baselines for the same build are cited: 80.37 tok/s (llama-server, n=3, raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 f23e1b88050a6e0d)) and 80.99 tok/s (llama-bench tg128, aegis-inkling2-resident-cuda/RESULTS.md). They are different harnesses and are not interchangeable.
- The roughly 1000 GEMVs per token count is unsourced; no committed count exists.
