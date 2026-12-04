# MiniMax-M4 Architecture Support & Single 96 GB Blackwell Feasibility

**Status:** `[SW-VERIFIED]` CPU + MFlashKV + CUDA kernel implementation landed (`#14614`); real 2.74T checkpoint serving is `PENDING_WEIGHTS` (upstream `MiniMax-AI/MiniMax-M4` weights not yet released).

## Architecture Contract (`MiniMax_M4_Technical_Report.pdf`)

| Component | Specification | fak Implementation |
|---|---|---|
| **Backbone** | 2.74T total, 66B active, 68 layers (`4` dense + `64` MoE), `H=7168`, `1M` ctx | `internal/model/config.go`, `minimax_config.go` |
| **MSA2 Main Branch** | Shared-KV MQA (`H_q=128, H_kv=1, d_h=256, d_R=64`), rotary-free `v ∈ R^192` | `internal/model/minimax_m4.go`, `minimax_m4_session.go` |
| **MSA2 Indexer** | `H_I=16, d_I=128`, `4×` learned softmax compression (`q_hat`), `B_k=16, k=128`, `init_block=1` | `minimaxM4IndexerSelect`, `msa2CompressWindow` |
| **Indexer Lookahead** | `m=2` layers (`RMSNorm_n(x'_{n-2})` for `n >= 2`) | `layerMiniMaxM4`, `tokenHiddenMiniMaxM4` |
| **MFlashKV** | `17,408 B/tok` FP8 KV (`68 × 256 B`), `4,096 B` (`16 × 256 B`) SSD page-aligned blocks | `MFlashKVStore` (`Prefetch` / `GetBlock`) |
| **MoE FFN** | `384` routed experts (`top-4`, sigmoid + bias + renorm + `gamma`) + `1` shared, `I=5120`, 1D FP4 QAT | `glmMoeFFN`, `minimaxM4DenseFFN` |
| **CUDA Kernel** | `k_msa2_compress_index_keys_f32`, `k_msa2_index_score_blocks_f32`, `k_msa2_shared_kv_mqa_attn_f32` | `internal/compute/cuda/minimax_m4_msa2.cuh` |

## Software Verification (`[SW-VERIFIED]`)

- `TestMiniMaxM4CPUNumericOracle`: cacheless `Forward`, incremental `Session` (`Prefill` + `Step`), middle-span `Evict` bit-exact re-RoPE, tail `Evict + Step`, and non-vacuity (`lookahead=2 vs 1`, `topK=3 vs 5`) PASS (`maxAbsDiff <= 1e-4`) against independent scalar reference (`make_minimax_m4_tiny.py` also PASS).
- `TestMiniMaxM4MFlashKVOffloadParity`: 4 KiB page-aligned `MFlashKVStore` round-trip + lookahead prefetch PASS.
- `TestMiniMaxM4RealDimsGeometryAndKVBudget`: 68-layer `H=7168` geometry, `ClassifyForwardPath == ForwardMiniMaxM4`, `17,408 B/tok` FP8 KV, and `4,096 B` SSD page alignment PASS.
- `BenchmarkMiniMaxM4Indexer` (`N=64..4096`): `20.5 µs` (`N=64`) to `978.9 µs` (`N=4096`).

## Generalized Inkling-2 & DS4.1 Performance Levers (`[SW-VERIFIED]`)

- **Zero-Sync Device State, Speculative Online Softmax, Packed 32-bit TopK & PDL Opt-In** (`internal/compute/cuda/minimax_m4_msa2.cuh`, `internal/model/minimax_m4_device_plan.go`): pre-allocated `MSA2DeviceState` (`0` per-step `cudaMalloc`), speculative online softmax with exact rescaling fallback, `(fp16, u16)` 32-bit TopK for 65,536 blocks at 1M ctx, and `FAK_M4_PDL=1` opt-in (default OFF on `sm_120`).
- **1D Block-Scaled FP4 MoE, Batched Prefill Panel & Bulk-DMA VRAM-LRU Ring** (`internal/model/minimax_m4_fp4_moe.go`): 16-element E2M1 FP4 blocks (zero Hadamard), `RunM4BatchedMoEPrefillPanel` (matches `glmMoeFFN` `<= 1e-4`), and `M4ExpertRing` pinned + LRU staging.
- **FP8 E4M3 Shared-KV & Async 4 KiB MFlashKV Lookahead** (`internal/model/minimax_m4_mflashkv_async.go`): `PackMSA2FP8Block` (`16×256` -> `4,096 B` page, `cosine=0.999673`) and `AsyncMFlashKV` 2-layer lookahead prefetch (`100%` hit rate, `-race` clean, `5.16 ms/op` over 128 pages).
- **5-Layer Dense DSpark Speculative Draft** (`internal/model/minimax_m4_dspark.go`): `FuseDSparkTaps` (`< 1e-6` vs scalar ref) and `VerifyDSparkDraft` lossless greedy verification (`full/partial/zero` accept).

## Single 96 GB Blackwell (`sm_120`) Feasibility Envelope

- **Resident non-routed + KV:** Attention + shared experts + embeddings + norms (`~35B` params, `~35 GB` FP8) plus `128K` FP8 shared KV (`~2.12 GiB`) fit inside 96 GB GDDR7 VRAM alongside an activated-expert ring (`~52 GiB`).
- **2.74T routed experts:** `~2.705T` routed params require `~1.52 TB` (native FP4), `~710 GB` (`IQ2_XXS`), or `~590 GB` (`IQ1_M`), exceeding a stock ~235 GB ephemeral disk and requiring attached high-capacity NVMe/storage streaming.
