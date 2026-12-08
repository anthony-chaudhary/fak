---
title: "fak Benchmarks — Latest Witnessed Results"
description: "Latest witnessed hardware benchmarks for fak, highlighting recent runs (Nov 24–27, 2026) and the newest record per platform."
---

# Benchmarks

fak Benchmarks is the front door for witnessed hardware runs and platform records.

> **TL;DR:**
> - Active (2026-11-26): 16 GB sm_120 card native CUDA on Inkling-2-Mini hits 122.34 tok/s in-process plain decode (not compared to the fork's HTTP figure), W4A4 prefill of 5,861 tok/s (no committed raw), and C4 TTFT of 2,017.61 ms against 3,718.34 ms for `realugbun/llama.cpp` (corrected 2026-12-07: bare multiplier removed).
> - Prior-only / historical: Mac M3 Pro (2026-11-24 retired Splash port; pure `internal/metalgemm` pending) and AMD Strix Halo (2026-10-22).
> - Authority: [BENCHMARK-AUTHORITY.md](../../BENCHMARK-AUTHORITY.md) · Charts: [BENCHMARK-GALLERY.md](../../BENCHMARK-GALLERY.md).

Run Inkling-2-Mini locally on CUDA (`sm_120`):

```sh
fak serve --engine inkernel --backend cuda --gguf /path/to/Inkling-2-Mini-UD-Q3_K_XL.gguf
```

## Latest hardware results — 2026-11-28

One row per hardware family: the newest committed performance receipt and its claim boundary. Each row stays historical until a newer quality-complete run replaces it.

| Platform | Latest witnessed result | Status & Details |
| --- | --- | --- |
| Mac | Historical (2026-11-24): Inkling-2-Mini UD-Q3_K_XL on 36 GB laptop, on the retired vendored Splash Metal port. Throughput figures withdrawn 2026-12-07: the Splash-relative and llama.cpp comparator numbers have no retained raw artifact (corrected). | Retracted as a fak-native Metal claim; pure internal/metalgemm resident receipts are pending. [Mac historical record](published/m3pro-inkling2-mini-metal/RESULTS.md) |
| AMD | Historical (2026-10-22): DeepSeek-V4.1-Flash-Q2_K on 128 GB Strix Halo (Radeon 8060S, Vulkan) hit 4.61 tok/s warm decode (+29% vs 3.57 base), 32/32 greedy parity. | Hardware-only prior record (30 tok/s target unmet); stands until a newer AMD run exists. [Strix Halo results](STRIX-HALO-DEEPSEEK-V41-FLASH.md) |
| NVIDIA | Active (2026-11-28, CUDA sm_120 family): Inkling-2-Mini UD-Q3_K_XL hits 59.28 tok/s 512K decode with fp8 KV, against 48.26 tok/s realugbun and 34.39 tok/s stock llama.cpp, both f16 KV (corrected 2026-12-07: KV dtype mismatch; at matched f16 KV fak is 45.12 tok/s against 48.26 tok/s realugbun; no raw artifact is committed for 59.28, 45.12, 48.26 or 34.39, so these are unverified), and a 944.53 tok/s C=16 figure that is superseded (no current raw artifact in tree; corrected 2026-12-07); 122.34 tok/s in-process plain decode and C4 TTFT 2,017.61 ms vs 3,718.34 ms (realugbun) on a 16 GB sm_120f card. | HW-witnessed (C1–C64, 512K FP8/F16, 4/4 greedy oracle). Trails single-stream HTTP decode at short context. [512K receipt](published/rtx6000-inkling2-512k-20261128/RESULTS.md) |

## Recent published runs (Nov 24–28, 2026)

| Date | Hardware & Run | Key Result | Receipt |
| --- | --- | --- | --- |
| 2026-11-28 | 96 GB sm_120 & 16 GB sm_120f — Inkling-2-Mini 512K & Batch (`OPT3D`, `C1–C64`) | 59.28 tok/s 512K decode with fp8 KV vs 48.26 tok/s realugbun f16 KV (corrected 2026-12-07: KV dtype mismatch; matched f16 KV fak is 45.12 tok/s; no raw artifact is committed for 59.28, 45.12 or 48.26, so these are unverified); 944.53 tok/s C=16 (superseded; corrected 2026-12-07); 4/4 greedy oracle | [Receipt](published/rtx6000-inkling2-512k-20261128/RESULTS.md) |
| 2026-11-26 | RTX 5080 16 GB — Inkling-2-Mini v0.60.0 (`C1–C4 <= 16K`, `32K fp8`) | 122.34 tok/s decode; C4 TTFT 2,017.61 ms (vs 3,718.34 ms realugbun); 32K `fp8` KL 0.004225 | [Receipt](published/rtx5080-inkling2-v060/RESULTS.md) |
| 2026-11-25 | 16 GB sm_120 card — NVFP4 W4A4 CUDA prefill | 5,861.0 tok/s pp512 HTTP (no committed raw) vs 3,012.4 realugbun (no committed raw; ratio withdrawn 2026-12-07: "fastest llama.cpp" not established, since the same fork measured 5,106.2 tok/s by llama-bench on 2026-11-22); default on `sm_120f`; KL 0.003728 | [Receipt](published/aegis-inkling2-prefill-nvfp4-w4a4/RESULTS.md) |
| 2026-11-24 | M3 Pro 36 GB — Inkling-2-Mini (historical) | Retired vendored Splash port (40.3 tok/s); pure `internal/metalgemm` receipts pending | [Record](published/m3pro-inkling2-mini-metal/RESULTS.md) |

## Archive & governance

- Full sheet archive: [CATALOG.md](CATALOG.md) (older runs, fleet/safety sheets, pending plans, runbooks) · [Published campaigns](published/INDEX.md)
- Repro & models: [repro packet](../repro-packet.md#inkling-2-mini-reproducer-cli-only) · [pinned model sources](../supported/models.md#exact-hugging-face-pins-for-witnessed-models)
- Authority & claims: [BENCHMARK-AUTHORITY.md](../../BENCHMARK-AUTHORITY.md) · [BENCHMARK-GALLERY.md](../../BENCHMARK-GALLERY.md) · [CLAIMS.md](../../CLAIMS.md)
- Qwen model index: [QWEN-PERFORMANCE-INDEX.md](QWEN-PERFORMANCE-INDEX.md) · [QWEN38-27B-LATEST.md](QWEN38-27B-LATEST.md)
- Policies: [fak-native engine identity](../native-inference-goal.md) · [compute placement tax](../serving/compute-placement-tax.md) · update the latest table and [hardware-latest.json](hardware-latest.json) together.
