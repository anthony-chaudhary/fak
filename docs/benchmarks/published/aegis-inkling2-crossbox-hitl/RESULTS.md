---
title: "Campaign record: Inkling-2-Mini fak-native CUDA decode: cross-box check on rtx5080-host"
description: "Campaign record, not a general claim: read the page's status and envelope before quoting it. fak rtx5080-host-inkling2-crossbox-hitl (2026-11-24): Inkling-2-Mini fak-native CUDA decode: cross-box check on rtx5080-host."
---

# Inkling-2-Mini fak-native CUDA decode: cross-box check on rtx5080-host (2026-11-24)

**[HW-WITNESSED]** rtx5080-host RTX 5080 16 GB (sm_120). Raw logs and `perf-receipt-v2.json` are not shipped in this public tree; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 4332dc4ca154eb24); raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf).

The kernel changes were climbed and measured on rtx5080-host-2. This run repeats the end-to-end check on the other box (rtx5080-host), against the trunk that contains all of them.

## Result

| arm | build | decode tok/s (127 steps, ABBA, profile off) | ms/token |
|---|---|---|---|
| A | fak a8030e394b (the resident path from the 2026-11-23 receipt) | 82.33 / 82.66 (raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf)) | 12.12 (derived) |
| B | fak trunk 203f56bbcd | **104.65 / 104.64** (raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf)) | 9.56 (derived) |

(Raw for both arms is not shipped in this public tree; raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf): arm A is lines 1 and 4 (82.33, 82.66), arm B is lines 2 and 3 (104.65, 104.64); the arm-to-build mapping is from xbox.sh and perf-receipt-v2.json lines 31-32. The tracked 2026-11-23 receipt reads 82.55 / 82.54 for the A build, and the B build reads 104.04 / 104.65 in another 2026-11-24 window in `aegis-inkling2-fork-parity`.)

- Trunk 203f56bbcd measured 104.65 / 104.64 tok/s against 82.33 / 82.66 tok/s for a8030e394b in the same crossbox run (same-box, same-session A/B; raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf)). Same-run ratio 1.27x (104.65 / 82.33, first run of each arm; the receipt's run-mean speedup field is 1.268). Per-token difference 2.56 ms (12.12 minus 9.56, from the table's rounded values). A reproduces the tracked 2026-11-23 receipt (82.55 / 82.54) to within 0.3%.
- The bar is the realugbun/llama.cpp fork at 119.28 tok/s (8.38 ms/token) from a 2026-11-22 llama-bench tg128 run (build 2eb2530; raw receipt retained in the private source tree (probes.jsonl, sha256 7bc6a25bafa717b0), labels B1 119.32 and B2 119.23, mean 119.28). best available comparison: different session, harness and build (llama-bench tg128 against the fak greedy CUDA decode test); not a paired run with the fak arms. Same-day fork arm on the same box: 119.50 / 119.44 tok/s, against fak b64405de76 at 119.90 / 119.88 tok/s at depth 0 (`aegis-inkling2-fork-parity`; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 253f4419b37d105d)). (corrected 2026-12-07: the 1.18 ms gap was measured for trunk 203f56bbcd, which is superseded by b64405de76.)
- The 19-token prefill read 81 -> 103 tok/s in this run (first run pair 80.59 -> 103.35; raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf); fak-internal, not an engine comparison). The default path still runs one token at a time; batched prefill landed as 66bcd27c6e behind `FAK_INKLING2_BATCHED_PREFILL=1` (`aegis2-inkling2-batched-prefill`, rtx5080-host-2: pp19 91.50 -> 162.16 tok/s). (corrected 2026-12-07: the work landed as 66bcd27c6e; the 81 -> 103 pair is raw-backed, see above.)

## Greedy parity against llama.cpp ad50351f5 (CPU oracle), trunk 203f56bbcd

| case | result |
|---|---|
| capitals | PASS |
| fibonacci | PASS |
| chat-template | PASS |
| passphrase-recall-1946 | FAIL at decode token 10: fak 153536 vs llama.cpp 150409 |

The passphrase-recall-1946 failure was already there before these changes. It has the same divergence token as the 2026-11-23 receipt. There, llama.cpp's own top two candidates were 0.21 nats apart and flipped with `-ub 512`.

## What the trunk contains

These are public fak commits since a8030e394b, with the queue row each one closes. Per-step ABBA numbers on rtx5080-host-2 are in their own receipts.

- 28bb2c14a1, realugbun-3: MIX cluster with the following RMS folded in.
- 1d7f1dcf92, realugbun-1, realugbun-5, realugbun-2, plus a fak-native change that quantizes each activation to Q8 once instead of again for each consumer. The land merged these four steps into one commit. Receipt: inkling2-fused-climb (RTX 5080 host 2), 85.2 -> 101.6 tok/s on rtx5080-host-2 (figures are in `aegis2-inkling2-fused-climb/RESULTS.md`; raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 d926daadf5683c14); cumulative from fak a4e0af4066 across the fused chain, not the crossbox A arm).
- 6eba862214, strata-8: the NVFP4 expert GEMV runs as a single wave and is bit-identical to before. Receipt: inkling2-expert-gemv-climb (RTX 5080 host 2), 85.2 -> 89.3 tok/s on rtx5080-host-2.
- Host-side and wiring rows that do not change token time:
  - 1dcd99f9fb and 6426d2ddb5 (realugbun-6)
  - 1b891b9a09 and 141375fed2 (strata-15)
  - 5213bc8f78 (strata-13)
  - 442f83a10e (strata-4)
  - 206c8d0091 (strata-2)
  - b49ebcfec1 (strata-3)
  - 917fc1d1b3 (realugbun-8)

## Window

- Measure lease hwl-acd9760d98b22682 was held from 06:39:32Z to 06:42:52Z.
- `fak-llama-qwen27b.service`, the live router backend, was stopped for the run and restarted by an exit trap. `receipts/restore.txt` records it as `active`.
- A peer's CPU-only llama-server for deveval was paused for the window: its share lease was released and the process stopped with SIGSTOP. It was resumed afterwards.
- The script is [`receipts/xbox.sh`](receipts/xbox.sh).

## Next binding kernels

Taken from the rtx5080-host-2 profiles in the receipts linked above.

1. The IQ expert GEMVs (IQ3_XXS, IQ2_S, IQ3_S, IQ2_XS) cost about 1.43 ms per token. A shared-memory lookup-table and wide-load variant is in progress.
2. 96 post-conv launches per token are still separate kernels.
3. A GPU multi-token verify pass in the resident driver landed as opt-in spec decode (public fak `2730bebdff`, which measured 136.70 tok/s at depth 2); the current tree (public `93b941b07f`) measures depth 2 at 151.6 to 151.7 tok/s against 119.8 plain, 2.40 tokens per verify (`aegis-inkling2-spec-decode/RESULTS.md`). The host acceptance mean of 2.50 of 7 uses a different harness; the acc.txt receipt that the spec-decode page cites (raw receipt retained in the private source tree (acc.txt, sha256 3aa26d78d38d24f8)) carries the 1.29 base and 2.35 top-16 means, but its shortlist 64 section is empty, so no raw value for 2.50 was found (the 2.50 tok/verify figure in that file is a different metric). Rows strata-10 and strata-11 are not checked here. (corrected 2026-12-07: the verify pass exists since 2730bebdff; 2.50 is a host acceptance harness, not the device run.)

## Audit correction (2026-12-07)

- The table values for trunk A (82.33 / 82.66 tok/s) and trunk B (104.65 / 104.64 tok/s), and the derived per-token difference (2.56 ms), are raw-backed; raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf); raw receipt retained in the private source tree (perf-receipt-v2.json, sha256 4332dc4ca154eb24), not shipped in this public tree.
- The 119.28 tok/s fork bar (2026-11-22) is raw-backed; raw receipt retained in the private source tree (probes.jsonl, sha256 7bc6a25bafa717b0), not shipped in this public tree.
- The 19-token prefill first-run pair (80.59 to 103.35 tok/s, shown as 81 to 103) is raw-backed; raw receipt retained in the private source tree (abba.txt, sha256 eb686f83fe16c1cf), not shipped in this public tree.
