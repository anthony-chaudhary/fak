---
title: "Campaign record: Inkling-2-Mini NVFP4 W4A4 CUDA prefill on an RTX 5080 (rtx5080-host, 2026-11-25)"
description: "Campaign record, not a general claim: read the page's status and envelope before quoting it. fak rtx5080-host-inkling2-prefill-nvfp4-w4a4 (2026-11-25): Inkling-2-Mini prefill with 4-bit expert weights and activations against the realugbun llama.cpp fork, HTTP prompt rate, on one RTX 5080. (corrected 2026-12-07: 'fastest' is not established; the same fork measured 5106.2 tok/s pp512 by llama-bench on this card on 2026-11-22)"
---

# Inkling-2-Mini NVFP4 W4A4 CUDA prefill on an RTX 5080 (rtx5080-host, 2026-11-25)

**[HW-WITNESSED]** One RTX 5080 16 GB (sm_120), CUDA build with `--arch sm_120f`.
Model `Inkling-2-Mini-UD-Q3_K_XL.gguf` (sha256 `e2d03e8c…273639`), the same file for
every engine. No raw logs are committed to this repo.

## Result

HTTP prompt rate on a 512-token prompt (`/v1/chat/completions`, streaming, context 4096,
concurrency 1, empty KV cache). Token time is the sum of prompt tokens over the sum of
server prompt milliseconds. Each arm has 12 timed samples in ABBA order.

| Engine | Prefill tok/s | Answer check |
|---|---:|---|
| **fak, NVFP4 W4A4 prefill** | **5861.0** (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)) | 12/12 correct |
| fak, int8 prefill (same binary, control) | 4585.8 (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)) | 12/12 correct |
| realugbun llama.cpp fork `2eb2530e` | 3012.4 (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)) | 12/12 correct |
| upstream llama.cpp `33aeb17` | 2144.6 (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)) | 12/12 correct |

(corrected 2026-12-07: not shipped in this public tree; the raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b) backs the 3012.4 and 2144.6 HTTP rows. The matched-campaign receipt (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 d6ee06faddf274e5)) lists the realugbun fork at 3092.2 tok/s by median prompt_ms (line 2150); it is not reconciled with this table.)

- fak with W4A4 prefill has an HTTP prompt rate of 5861.0 tok/s against 3012.4 tok/s for the
  realugbun llama.cpp fork (same HTTP harness, 512-token prompts, concurrency 1; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)). The same fork measured 5106.2 tok/s pp512 by llama-bench on this card (dated 2026-11-22; raw receipt retained in the private source tree (probes.jsonl, sha256 7bc6a25bafa717b0)), so this is not the fastest llama.cpp figure. The int8
  control in the same binary is 4585.8 tok/s. (corrected 2026-12-07: the ratios are restored from the on-page operands and the raw. best available comparison: different engines (fak vs the llama.cpp fork build 2eb2530e) on the same card, same HTTP harness and prompts; 5861.0 / 3012.4 = 1.95x (the receipt's full-panel verdict is REFUSED, scoped to the excluded upstream arm, so these fak and fork ratios are not a passing-panel comparison; see the refused-panel note below). Same-box same-session A/B of the feature under test, W4A4 vs int8 prefill in one binary: 5861.0 / 4585.8 = 1.28x.)
- The same pair in process (`TestInkling2CUDAPrefillBench`, pp512, 8 warm rows per arm):
  4507.9 tok/s int8, 5638.5 tok/s W4A4 (+25.1%). Both arms pick the same next tokens in
  every row. (corrected 2026-12-07: in-process harness, not HTTP; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b); best available comparison: same binary, W4A4 vs int8 paths, the feature under test is the only difference)
- Measured at public commit `d3317d16fc` (landed as `659b4e8219`) with
  `FAK_INKLING2_PREFILL_NVFP4_W4A4=1`.

## Quality gate and default

W4A4 became the default prefill path at public `27355b23dd` after a KL gate on the same
card (trunk `4b5fa3e11f`, sm_120f build):

| Path | Mean KL vs per-token step (nats) | Max | Same top token |
|---|---:|---:|---:|
| int8 | 0.001457 | 0.0456 | 84/85 |
| W4A4 | 0.003728 | 0.105 | 84/85 |

- The gate is mean KL at most 0.01 nats. Its derivation is not recorded in this repo; the llama.cpp
  fork's batch-size KLD of 0.009511 at physical batch 64 (`docs/benchmarks/published/aegis-inkling2-realugbun-fork-ab/RESULTS.md:44`) is a nearby reference value, not a stated source. (corrected 2026-12-07: the rounding derivation is unsupported.)
  W4A4 measures 0.003728 nats and int8 0.001457 nats against the fak per-token step, a different
  reference, so no ratio to llama.cpp is claimed. (corrected 2026-12-07: different reference and build.) Five prompts, scored at the prompt end and over 16
  teacher-forced decode steps (85 positions).
- The W4A4 increase sits almost entirely in one low-margin long prompt
  (passphrase-recall-1946); neither path loses a greedy token there.
- The greedy oracle against llama.cpp passes 4/4 on both paths in this run (corrected 2026-12-07: oracle prompts and llama.cpp build are not recorded in this public tree; raw receipt retained in the private source tree (nvf4-20261125T083533Z-hwl-02e2bbd3f2c86f86.tar.gz, sha256 826040a1dcb5f601; members oracle-A.log and oracle-B.log)).

## Where this does not reach

- **Prompt rate only.** In this W4A4 run, median first visible token was 1165.6 ms for fak
  against 195.5 ms for the fork, and median full request 1166.2 ms against 952.3 ms (raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)). A later same-card receipt measured C1_p512 TTFT at 274.35 ms for fak
  against 267.81 ms for realugbun (`docs/benchmarks/published/rtx5080-inkling2-v060/RESULTS.md:39`).
  Server prompt time is about 87 ms per request (1.048285 s over 12 samples = 87.4 ms; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b)), so the rest is non-prefill latency this run did
  not diagnose. Do not quote a prompt-rate ratio as an end-to-end latency win, and do not quote a
  TTFT ratio from either run (corrected 2026-12-07: the newer v0.60 receipt is on the same card).
- **Build-gated.** The W4A4 default only applies to a CUDA image built with
  `--arch sm_120f` or `sm_120a`. A plain `sm_120` or fat build keeps int8 silently.
- **Not in v0.58.0.** The default flip landed on `main` after the v0.58.0 tag.
- One card, one window. A fifth arm (upstream llama.cpp `29b52d39`) returned empty
  completions and is excluded. The harness marked the full panel REFUSED, so the ratios above are
  drawn from a refused panel and are not a passing comparison (the refusal is scoped to the excluded upstream arm; see the caveat on the headline ratios above). (corrected 2026-12-07: panel status
  was not surfaced in the headline.)

## Audit correction (2026-12-07)

- The bold 5861.0 and 4585.8 tok/s cells are not shipped in this public tree; each cell now cites raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b).
- The server prompt time of about 87 ms per request is derivable from raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 308ff0937de9c47b) and was not diagnosed.
- The prefill.http.native.pp512_tok_s ratio is struck in published/HEADLINES.json (value 3880.4 and comparator 3092.2 are not reconciled).
