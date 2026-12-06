// cuda_kernels.cu — the CUDA C++ hardware seam behind the typed compute.Backend.
//
// Compiled offline by nvcc into a static lib (libfakcuda.a) that the cgo wrapper
// (cuda.go, //go:build cuda) links. Every op here is f32: this first device backend is
// an *Approx* peer of the cpuref *Reference* — held to the argmax-exact + logit-cosine
// gate, NOT to max|Δ|=0. cuBLAS SGEMM (a different reduction order than the model's fdot
// tree) is what makes that distinction real and honest. Quantized weight dtypes are not
// implemented on device yet; the Go MatMul refuses them with a clear message so the
// boundary stays explicit (see the deferred-work GitHub issues).
//
// DIRECTION.md: this is a sanctioned hardware seam in a statically-typed compiled
// language, OFF the request path, behind a re-validated typed boundary (the flat C ABI
// in cuda_backend.h). The default `go build` excludes it; only `-tags cuda` links it.

#include "cuda_backend.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>  /* __half + __float2half — the fp16 compute path (#484) */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <atomic>
#include <unordered_map>
#if defined(FAK_CUDA_FLASHMLA_DECODE) || defined(FAK_CUDA_V41_EMBED_GATHER) || defined(FAK_CUDA_V41_INDEX_SELECT) || defined(FAK_CUDA_Q2K_MMQ_PREFILL) || defined(FAK_CUDA_Q3K_MMQ_PREFILL) || defined(FAK_CUDA_Q8_MMQ_PREFILL)
#define FAK_CUDA_V41_CHECKED_STREAM 1
static std::atomic<bool> g_v41_checked_stream_uncertain{false};
#endif
#include <vector>

#include "cuda/alloc_ledger.h"

static cublasHandle_t g_blas = nullptr;
static cublasLtHandle_t g_cublas_lt = nullptr; // shared by explicit FP8 and NVFP4 arms
static void *g_blas_workspace = nullptr; // explicit cuBLAS workspace so it never cudaMalloc's mid-capture (#969)
static bool g_capture_open = false;      // true between fcuda_graph_begin and end/abort: arms the #969 dalloc guard
static int g_graph_fence_test_fault = 0; // test hook: the next graph fence reports a replayed fault
// All device work runs on g_stream (a blocking stream, so a synchronous cudaMemcpy on the
// legacy default stream still fences it). One stream is what makes the whole per-token op
// sequence CAPTURABLE into a CUDA graph — the only way to collapse ~600 WSL CUDA calls/
// token (proven floor ~12 tok/s) down to one graph launch.
static cudaStream_t g_stream = 0;

#define CK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
  fprintf(stderr, "fak-cuda: %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); } } while (0)

// Caching device allocator. cudaMalloc/cudaFree are slow (~0.5 ms each on WSL and they
// implicitly serialize the device), and the forward loop allocates ~hundreds of small
// output buffers per token. A size-bucketed free list recycles freed buffers so a steady-
// state decode pays ~zero allocation cost after warm-up — the same arena trick llama.cpp's
// graph allocator uses, kept minimal. Single-threaded by the Go-side cudaMu mutex.
static std::unordered_map<size_t, std::vector<void *>> g_pool; // free buffers, by exact byte size
static std::unordered_map<void *, size_t> g_live;              // live ptr -> its byte size
static std::unordered_map<void *, size_t> g_managed_live;      // live cudaMallocManaged ptr -> byte size
// Prompt-panel scratch (model prompt panel, cuda_prompt_panel.go). Panel transients scale with
// the chunk's row count, so they get their own exact-size free list that fcuda_panel_release
// empties when the panel ends. They never enter g_pool, where fcuda_graph_prewarm would deepen
// every panel-sized bucket to its spare count before the next captured decode.
static std::unordered_map<size_t, std::vector<void *>> g_panel_pool;
static std::unordered_map<void *, size_t> g_panel_live;
// Panel bytes held by callers and cached in g_panel_pool, and the scope's peak of their sum.
static size_t g_panel_live_bytes = 0, g_panel_cached_bytes = 0, g_panel_peak_bytes = 0;

#ifdef FAK_CUDA_V41_BF16_PUBLISH
// A failed drain is not permission to recycle memory. At most one uncertain
// publication can be retained: the candidate closes permanently until process
// teardown. Preserve its source as well as both operation-owned allocations.
static const void *g_v41_bf16_quarantine[3] = {nullptr, nullptr, nullptr};
static bool g_v41_bf16_uncertain = false;
#endif

#ifdef FAK_CUDA_V41_TAIL_ROPE
// One terminal uncertain QK operation retains at most five exact allocation
// bases. Rows/readback retain fewer. Never overwrite or reset this quarantine.
static const void *g_v41_rope_quarantine[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
static bool g_v41_rope_uncertain = false;
static uint64_t g_v41_rope_operations = 0;
static uint64_t g_v41_rope_launches = 0;
#ifdef FAK_CUDA_V41_TAIL_ROPE_TEST
static int g_v41_rope_test_fault = 0;
static uint64_t g_v41_rope_test_free_attempts = 0;
#endif
#endif

#ifdef FAK_CUDA_V41_MHC
static const void *g_v41_mhc_quarantine[4] = {};
static bool g_v41_mhc_uncertain = false;
#endif

#ifdef FAK_CUDA_V41_COMPRESSOR_POOL
static const void *g_v41_pool_quarantine[3] = {};
static bool g_v41_pool_uncertain = false;
#endif

#ifdef FAK_CUDA_V41_ROUTED_SWIGLU
static const void *g_v41_routed_swiglu_quarantine[4] = {};
static bool g_v41_routed_swiglu_uncertain = false;
#endif

#ifdef FAK_CUDA_V41_ENGRAM_GATE
static const void *g_v41_engram_quarantine[5] = {};
static bool g_v41_engram_uncertain = false;
#endif

#ifdef FAK_CUDA_V41_INDEXER
// Terminal uncertain score operation retains its three inputs and one output.
static const void *g_v41_indexer_quarantine[4] = {nullptr, nullptr, nullptr, nullptr};
static bool g_v41_indexer_uncertain = false;
static uint64_t g_v41_indexer_completed = 0;
#endif

#ifdef FAK_CUDA_FLASHMLA_PREFILL
static const void *g_flashmla_quarantine[14] = {};
static bool g_flashmla_uncertain = false;
#endif

#ifdef FAK_CUDA_DEEPGEMM_WKV
#include "cuda/deepgemm_wkv_state.cuh"
#endif

#ifdef FAK_CUDA_V41_SHARED_ATTENTION
// An uncertain shared-attention drain closes this candidate and its peers.
static const void *g_v41_sa_quarantine[4] = {};
static bool g_v41_sa_uncertain = false;
static uint64_t g_v41_sa_completed = 0;
#endif

#ifdef FAK_CUDA_V41_COMPRESSOR
// An uncertain compressor drain closes this candidate and its peers.
static bool g_v41_compressor_uncertain = false;
static uint64_t g_v41_compressor_completed = 0;
#endif

// Router source is compiled in every CUDA profile; its terminal stream
// uncertainty must be visible before the allocation release fragments.
static bool g_v41_router_uncertain = false;
// The routed-expert mmid kernels (cuda_v41_routed_mmid.cu) are compiled in every
// CUDA profile too. Their failed drain can leave any earlier g_stream work in
// flight, so it closes every peer and freezes every allocation release.
static bool g_v41_mmid_uncertain = false;

// Failed checked allocator cleanup retains its first native error and all remaining
// storage until process teardown; a later successful fence cannot clear it.
static int g_cuda_cleanup_status = 0;

// Both candidates share g_stream. A successful peer call cannot rehabilitate
// an uncertain operation, even when the Go backend has no fault latch.
static bool v41_candidates_stream_uncertain(void) {
#ifdef FAK_CUDA_V41_CHECKED_STREAM
  if (g_v41_checked_stream_uncertain.load()) return true;
#endif
  if (g_cuda_cleanup_status != 0) return true;
  if (g_v41_router_uncertain) return true;
  if (g_v41_mmid_uncertain) return true;
#ifdef FAK_CUDA_V41_ROUTED_SWIGLU
  if (g_v41_routed_swiglu_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_ENGRAM_GATE
  if (g_v41_engram_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_COMPRESSOR_POOL
  if (g_v41_pool_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_MHC
  if (g_v41_mhc_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_BF16_PUBLISH
  if (g_v41_bf16_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_TAIL_ROPE
  if (g_v41_rope_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_INDEXER
  if (g_v41_indexer_uncertain) return true;
#endif
#ifdef FAK_CUDA_FLASHMLA_PREFILL
  if (g_flashmla_uncertain) return true;
#endif
#ifdef FAK_CUDA_DEEPGEMM_WKV
  if (g_deepgemm_wkv_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_SHARED_ATTENTION
  if (g_v41_sa_uncertain) return true;
#endif
#ifdef FAK_CUDA_V41_COMPRESSOR
  if (g_v41_compressor_uncertain) return true;
#endif
  return false;
}

// Always linked: native MMQ options do not select Go build tags. Keep every
// CUDA Go profile connected to the native terminal state, including MMQ-only.
// Caller holds cudaMu, as do writers of existing non-atomic peer flags.
// Not a lock-free readiness/telemetry API; no thread-safety widening.
extern "C" int fak_v41_checked_stream_terminal(void) {
  return v41_candidates_stream_uncertain() ? 1 : 0;
}

// Host-transfer witnesses (#482/#4738): cumulative bytes in each direction. Every successful
// h2d/d2h copy adds to its own counter so a whole-operation test can prove zero traffic in both
// directions after initial upload. Monotonic; tests reset them around each measured step.
static std::atomic<size_t> g_host_bytes{0};
static std::atomic<size_t> g_h2d_bytes{0};
// Qwen3.8 PLE hash dispatch witness. This counts successful kernel enqueues,
// not preparation copies or result reads; Go samples it around Dispatch.
static size_t g_qwen4exp_ple_hash_launches = 0;

// Whole-operation Qwen3.5/3.6 GDN witness (#4725/#4738). This counts confirmed
// completed operations, not enqueues; the Go fixture reads it together with both
// transfer counters to prove one real recurrent operation ran without host staging.
static size_t g_qwen35_gdn_operations = 0;
// One-shot deterministic failure injection used only through the unexported Go test helper.
// Stages 2..6 model a launch check failure; stage 7 models final async execution failure.
static int g_qwen35_gdn_test_fault_stage = 0;

// Implementation fragments remain in this single translation unit so they share the stream,
// allocators, library handles, capture state, and counters. Preserve this dependency order.
#include "cuda/kernel_profile.cuh"
#include "cuda/v41_compressor_pending.cuh"
#define FAK_CUDA_INKLING2_PREFILL_NVFP4 1
#include "cuda/runtime_memory.cuh"
#include "cuda/runtime_services.cuh"
#include "cuda/sampling_candidates.cuh"
#include "cuda/async_upload.cuh"
#include "cuda/model_candidates.cuh"
#include "cuda/v41_checked_stream.cuh"
#include "cuda_v41_indexer.cu"
#include "cuda_v41_engram_gate.cu"
#include "cuda_v41_routed_swiglu.cu"
#include "cuda_v41_shared_attention.cu"
#include "cuda_v41_mhc.cu"
#include "cuda_v41_compressor_pool.cu"
#include "cuda/v41_compressor.cuh"
#include "cuda_v41_router.cu"
#include "cuda/hotreload_ptx.cuh"
#include "cuda/qwen35_gdn.cuh"
#include "cuda/q4k_mmq.cuh"
#include "cuda/q2k_mmq.cuh"
#include "cuda/q3k_mmq.cuh"
#include "cuda/q8_mmq.cuh"
#include "cuda/q4k_mmvq.cuh"
#include "cuda/q4k_shared_input.cuh"
#include "cuda/q4k_shared_input_qualification.cuh"
#include "cuda/q56k_mmq.cuh"
#include "cuda/certified_q5_probe.cuh"
#include "cuda/certified_q5_prepared.cuh"
#include "cuda/quant_matmul.cuh"
#include "cuda/q3k_matmul.cuh"
#include "cuda/q3k_mmvq.cuh"
#include "cuda_v41_routed_mmid.cu"
#include "cuda/v41_routed_panel.cuh"
#include "cuda/iq_gemv.cuh"
#include "cuda/iq_gemv_multirow.cuh"
#include "cuda/quant_matmul_multirow.cuh"
#include "cuda/iq23s_gemv.cuh"
#include "cuda/v41_exact_routed_batch.cuh"
#include "cuda/v41_q8c_mmid.cuh"
#include "cuda/v41_sparse_sink_exact.cuh"
#include "cuda/situ_moe.cuh"
#include "cuda/nvfp4_warp_gemv.cuh"
// Embedding IQ4_NL reuses iq_gemv's canonical device codebook definition.
#include "cuda/v41_embed_gather.cuh"
#include "cuda/iq4xs_mmvq.cuh"
#include "cuda/v41_prefill_dequant.cuh"
#include "cuda/v41_prefill_stage.cuh"
#include "cuda/v41_prefill_routed.cuh"
#include "cuda/v41_prefill_routed_grouped.cuh"
#include "cuda/hotreload_nvrtc.cuh"
#include "cuda/transformer_ops.cuh"
#include "cuda/qwen35_mtp.cuh"
#include "cuda/qwen35_attention_postprocess.cuh"
#include "cuda/qwen35_qknorm_rope_cache_vllm.cuh"
#include "cuda/qwen35_residual_norm.cuh"
#include "cuda/fattn_mma_hd256.cuh"
#include "cuda/attention_generic.cuh"
#include "cuda/attention.cuh"
#include "cuda/paged_attention_vllm.cuh"
#include "prefill_paged.cu"
#include "cuda/kv_precision.cuh"
#include "cuda/spec_graph.cuh"
#include "cuda/kernel_slot.cuh"
#ifdef FAK_CUDA_CAPTURE_ONCE_QUALIFICATION
#include "cuda/graph_capture_once.cuh"
#endif
#include "cuda/weight_formats.cuh"
#include "cuda/q4k_fp8lt.cuh"
#include "cuda/mxfp8_cast.cuh"
#include "cuda/blockscaled_wkv.cuh"
#ifdef FAK_CUDA_DEEPGEMM_WKV
#include "cuda/deepgemm_wkv_bridge.cuh"
#endif
#include "cuda/peer_handoff.cuh"
#ifdef FAK_CUDA_FLASHMLA_PREFILL
#include "cuda_flashmla_sparse_prefill_bridge.cuh"
#endif

#ifdef FAK_CUDA_FLASHMLA_DECODE
#include "cuda_flashmla_sparse_decode_owner.cuh"
#endif

// SM90 pull-style FP4 MegaMoE task-shape contract and K128 stage-ordering
// invariants (structure and constexpr oracle only; no kernels, no ABI).
#include "cuda/mega_moe_fp4.cuh"

// inkling2_loop resident decode ops; uses the IQ grids and NVFP4 decoders above.
#include "cuda/inkling2_pdl.cuh"
#include "cuda/inkling2_async_stage.cuh"
#include "cuda/inkling2_loop.cuh"
#include "cuda/inkling2_prefill.cuh"
#include "cuda/inkling2_dspark.cuh"
#include "cuda/inkling2_dspark_markov.cuh"
#include "cuda/inkling2_verify_rows.cuh"
#include "cuda/certified_q5_filter.cuh"
#include "cuda/certified_q5_filter_tiled.cuh"
#include "cuda/certified_q5_rescore.cuh"
#include "cuda/certified_q5_dense_fallback.cuh"
#include "cuda/inkling2_kquant_packed.cuh"
#include "cuda/inkling2_q8_packed.cuh"
#include "cuda/inkling2_verify_f32_packed.cuh"
#include "cuda/inkling2_prefill_misc.cuh"
#include "cuda/inkling2_conv_fast_log_batch.cuh"
#include "cuda/inkling2_prefill_dense.cuh"
#include "cuda/inkling2_prefill_nvfp4.cuh"
#include "cuda/inkling2_prefill_attn.cuh"
#include "cuda/inkling2_prefill_iq.cuh"
#ifdef FAK_CUDA_MEGAKERNEL_NVFP4_DECODE
#include "cuda/megakernel_nvfp4_decode.cuh"
#endif
#ifdef FAK_CUDA_FP8_GEMM_ALLREDUCE
#include "cuda/fp8_gemm_allreduce.cuh"
#endif
#ifdef FAK_CUDA_ALPHA_MOE_FUSED
#include "cuda/alpha_moe_fused.cuh"
#endif
#ifdef FAK_CUDA_MEGAKERNEL_SM120_DECODE
#include "cuda/megakernel_sm120_decode.cuh"
#endif
#ifdef FAK_CUDA_MKERNEL_COLLECTIVE
#include "cuda/mkernel_collective.cuh"
#endif
#ifdef FAK_CUDA_PDL_CHAIN
#include "cuda/pdl_chain.cuh"
#endif
#ifdef FAK_CUDA_MEGAKERNEL_TASKGRAPH
#include "cuda/megakernel_taskgraph.cuh"
#endif
#include "cuda/dfly2_dsa.cuh"

#include "cuda/inkling2_dflash_conv.cuh"

#include "cuda/inkling2_dflash_linear.cuh"
#include "cuda/inkling2_dflash_linear_pair.cuh"
#include "cuda/inkling2_dflash_linear_quad.cuh"
#include "cuda/inkling2_dflash_linear_tc.cuh"

#include "cuda/inkling2_dflash_select.cuh"
#include "cuda/v41_fp4_dense_gemm.cuh"
#include "cuda/session.cuh"
#include "cuda/vmm_slab.cuh"
#include "cuda/cascade_attention.cuh"
#include "cuda/cascade_2d_tile.cuh"
