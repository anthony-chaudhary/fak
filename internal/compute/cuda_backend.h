/* cuda_backend.h — the flat C ABI between the Go cgo wrapper (cuda.go) and the CUDA
 * kernels (cuda_kernels.cu). It is the typed hardware seam DIRECTION.md sanctions: the
 * Go side owns the Backend interface and re-checks every result; this header carries
 * only data (device pointers + shapes), never trust. All matmul/elementwise ops are
 * f32 — the first device backend is an Approx peer of the cpuref Reference, held to the
 * argmax-exact + logit-cosine gate, NOT to bit-identity. Quantized weight dtypes are
 * not yet implemented on device (the Go MatMul panics with a clear message; see the
 * deferred-work issues). */
#ifndef FAK_CUDA_BACKEND_H
#define FAK_CUDA_BACKEND_H
#include <stddef.h>  /* size_t */
#include <stdlib.h>  /* free */
#include <stdint.h>  /* uint8_t — needed by the AWQ kernels below; do NOT rely on a
                      * transitive include (WSL's nvcc pulls it in via <stddef.h>, but a
                      * datacenter CUDA toolchain — GCP DLVM, DGX — does not, and the
                      * header then fails to compile with "identifier uint8_t is
                      * undefined", which cascades into bogus "C linkage" overload errors
                      * on the matching definitions in cuda_kernels.cu). */
#ifdef __cplusplus
extern "C" {
#endif

/* fcuda_init selects device 0, creates the cuBLAS handle (idempotent), and reports the
 * device name (into name, up to namelen-1 chars), SM version (major*10+minor), and total
 * VRAM bytes. Returns 0 on success, non-zero if no CUDA device is reachable. */
int fcuda_init(char *name, int namelen, int *sm, size_t *total_mem);
/* Current CUDA device memory from cudaMemGetInfo. Returns 0 on success and fills free/total;
 * returns non-zero when the CUDA runtime cannot provide a fresh snapshot. */
int fcuda_mem_info(size_t *free_mem, size_t *total_mem);
/* Explicit-device property queries; each returns the cudaError_t as an int
 * (0 on success). Output is usable only on success. Runtime queries may
 * initialize internal state or report preceding asynchronous errors. */
int fcuda_device_l2_cache_size(int *bytes, int device);
int fcuda_device_warp_size(int *threads, int device);
/* Driver version via cudaDriverGetVersion; returns its cudaError_t as an int
 * (0 on success). Output is usable only on success. */
int fcuda_driver_get_version(int *version);

/* device memory + transfers (the residency seam). */
void *fcuda_malloc(size_t bytes);
void *fcuda_malloc_managed(size_t bytes);
void fcuda_free(void *d);
/* Retire exactly one unpublished g_live reservation after a checked stream drain.
 * Caller holds allocator serialization and owns d exclusively. Zero means freed;
 * on failure the live ownership record remains, never returned to a pool. */
int fcuda_discard_unsubmitted(void *d, size_t expected_bytes);
/* Number of pooled/managed allocations currently checked out by callers. This
 * is an additive diagnostic ABI used to prove failed whole operations retain
 * no transient allocations; pooled free buffers are deliberately excluded. */
size_t fcuda_live_allocations(void);
void fcuda_trim_pool_large(size_t max_keep_bytes);
/* Checked trim retains failed/remaining cache entries and their ledger records.
 * Zero means completed; nonzero is a sticky cleanup error or uncertainty refusal. */
int fcuda_trim_pool_large_checked(size_t max_keep_bytes);
/* Sequence-owned compensated split scratch; never enters either reusable pool.
 * Call under the CUDA recording mutex, outside capture. A failed retirement
 * retains exact private owners until process teardown; there is no reset API. */
enum {
  FCUDA_SEQUENCE_SPLIT_CONTRACT = 1,
  FCUDA_SEQUENCE_SPLIT_ALLOCATE = 2,
  FCUDA_SEQUENCE_SPLIT_ROLLBACK = 3,
  FCUDA_SEQUENCE_SPLIT_FENCE = 4,
  FCUDA_SEQUENCE_SPLIT_FREE = 5,
  FCUDA_SEQUENCE_SPLIT_QUARANTINE = 6,
  FCUDA_SEQUENCE_SPLIT_CAPTURE_QUERY = 7
};
typedef struct {
  int phase;
  int code;
  int allocation_code;
  int allocation_was_oom;
  size_t failed_bytes;
} fcuda_sequence_split_status;
int fcuda_sequence_split_begin(size_t weight_half_bytes, size_t activation_half_bytes,
                               unsigned long long *token, fcuda_sequence_split_status *status);
int fcuda_sequence_split_end(unsigned long long token, fcuda_sequence_split_status *status);
/* End sequence-owned compensated split scratch ABI. */
/* Prompt-panel scratch: a separate exact-size free list that fcuda_panel_release empties, so
 * panel-sized buffers never reach the decode pool. fcuda_malloc_panel returns NULL on failure
 * (no managed fallback); fcuda_panel_release returns the panel buffers still held. */
void *fcuda_malloc_panel(size_t bytes);
/* Tagged device-allocation ledger (cuda/alloc_ledger.h). cls/site are the ledger's class
 * ordinal and an interned site id; the untagged entry points record class other. */
void *fcuda_malloc_tagged(size_t bytes, int cls, int site);
void *fcuda_malloc_managed_tagged(size_t bytes, int cls, int site);
void *fcuda_malloc_panel_tagged(size_t bytes, int cls, int site);
void *fcuda_malloc_on_tagged(int device, size_t bytes, int cls, int site);
int fcuda_alloc_site_intern(const char *name);
int fcuda_alloc_ledger_read(int64_t *out, int cells, int64_t *untracked_frees);
int fcuda_alloc_site_read(int i, char *name, int namelen, int64_t *out5);
void fcuda_alloc_ledger_reset_peak(void);
/* Capture-once qualification reservation ID for an exact base and complete byte
 * extent. Zero means unsupported, unknown, idle, host-only, wrong extent or
 * exhausted identity space; never accept zero as a matching ticket. The caller
 * holds cudaMu and retains the allocation while checking/using it. Track/retag
 * changes the ID; peak reset does not. This is neither a fence nor content/COW
 * identity. Ordinary native archives return zero without generation bookkeeping. */
uint64_t fcuda_alloc_reservation_id(const void *p, size_t bytes);
/* Observational all-or-nothing batch comparison of previously acquired nonzero
 * reservation IDs. Each of the three arrays is readable for count entries and
 * borrowed only for this call. Exact bases and complete extents must still match.
 * The caller holds cudaMu and retains every allocation through check and use.
 * Returns 1 only on a complete qualification match, otherwise 0 (also on ordinary
 * native profiles). This is not a completion fence, ownership grant or content ID. */
int fcuda_alloc_reservations_match(const void *const *pointers,
                                  const size_t *bytes, const uint64_t *ids, int count);
/* Test seam: the Nth next dequant + fp16 GEMM scratch allocation misses (1 = the f32 dequant
 * copy, 2..5 = the fp16 split halves); 0 disarms. */
void fcuda_scratch_alloc_test_fault(int nth);
size_t fcuda_panel_release(void);
/* Same release, with live count in *live and zero only after checked cleanup.
 * Nonzero is a sticky native cleanup error or an existing uncertainty refusal;
 * failed fence/free retains the remaining pool entries and allocation ledger. */
int fcuda_panel_release_checked(size_t *live);
void fcuda_pool_stats(size_t *pooledBytes, size_t *buckets, size_t *largestBucket,
                      size_t *panelCachedBytes, size_t *panelLive, size_t *panelPeakBytes);
/* Idle decode-pool byte cap: set it (evicting down to it when legal) and read the cap,
 * pooled bytes, their peak, and hit/miss/eviction counts. */
void fcuda_pool_set_cap(size_t cap_bytes);
void fcuda_pool_cap_stats(size_t *cap, size_t *bytes, size_t *peak, unsigned long long *hits,
                          unsigned long long *misses, unsigned long long *evictions);
void fcuda_pool_trim_to_watermark(size_t watermark_bytes);
int fcuda_pool_trim_to_watermark_checked(size_t watermark_bytes);
/* fcuda_panel_peak_reset restarts the peak of panel bytes held plus cached. */
void fcuda_panel_peak_reset(void);
void fcuda_h2d(void *d, const void *h, size_t bytes);
/* Returns the CUDA copy status; failure does not certify stream drain. */
int fcuda_h2d_checked(void *d, const void *h, size_t bytes);
/* Immutable mapped-host weight storage: host owns allocation, device is only an alias. */
int fcuda_mapped_host_alloc(size_t bytes, void **host, void **device);
int fcuda_mapped_host_free(void *host);
/* Private, single-owner host-prefill input. All calls require cudaMu. */
int fcuda_prefill_input_admit(void);
int fcuda_prefill_input_acquire(const void *host, size_t bytes, int panel, void **out, int *managed);
void fcuda_prefill_input_failed(int status);
int fcuda_prefill_input_retire(void *expected, size_t bytes);
/* Checked D2H: 0 only after a completed copy; otherwise 1000 + cudaError_t
 * from device selection or the copy. Bytes count only successful copies.
 * The ordinary helper uses the current device, like its legacy void wrapper. */
int fcuda_d2h_checked(void *h, const void *d, size_t bytes);
void fcuda_d2h(void *h, const void *d, size_t bytes);
void fcuda_d2d(void *dst, const void *src, size_t bytes);
/* fcuda_d2d_status: status-returning device-to-device copy on g_stream for the V4.1 row log.
 * Returns 0 or the enqueue cudaError_t (as int); the caller treats non-zero as a selected failure. */
int fcuda_d2d_status(void *dst, const void *src, size_t bytes);
void fcuda_sync(void);
double fcuda_event_elapsed_ms_start(void);
double fcuda_event_elapsed_ms_end(void);

/* Opt-in kernel timestamp profile (FAK_CUDA_TIMESTAMP_PROFILE=1, cuda/kernel_profile.cuh),
 * the mirror of the fvk_ts_* ABI. Rows are cumulative per (kid, grid x, grid y); one row is
 * one event-pair-timed g_stream launch, cuBLAS call or async copy/fill. untimed_compute counts
 * launches inside a graph capture, untimed_transfer synchronous host copies; barriers_elided
 * stays 0 (one in-order stream). The caller serializes every call (Go holds cudaMu). */
typedef struct fak_cuda_ts_row {
  uint32_t kid, gx, gy, pad;
  uint64_t calls;
  double ns;
} fak_cuda_ts_row;
typedef struct fak_cuda_ts_totals {
  int32_t enabled, usable, init_tried, pad;
  uint64_t batches, ops, truncated, untimed_compute, untimed_transfer, barriers_elided;
  double gpu_ns, wall_ns;
} fak_cuda_ts_totals;
int fcuda_ts_enabled(void);
int fcuda_ts_init(void);
void fcuda_ts_boundary(void);
int fcuda_ts_snapshot(fak_cuda_ts_totals *tot, fak_cuda_ts_row *rows, int cap);
const char *fcuda_ts_kernel_name(uint32_t kid);

/* Qwen3.8-Flash-Next PLE row-id hash. All buffers are already device-resident.
 * One block owns one token; the request/local index, boundary walk, wrapped
 * multiply/XOR hash, floored modulo, and every head offset execute in this one
 * launch. The call enqueues onto the backend stream and returns after launch
 * validation WITHOUT a host fence. Preparation H2D and result D2H are separate
 * Go plan phases. */
int fcuda_qwen4exp_ple_hash_i64(
    const int64_t *input_ids, const int64_t *ngram_context,
    const int32_t *cu_seqlens, const int64_t *multipliers,
    const int64_t *vocab_sizes, const int64_t *offsets, int64_t *rows,
    int tokens, int requests, int context_len, int ngram_size,
    int heads_per_ngram, int num_heads, int64_t boundary_token);
int fcuda_qwen4exp_ple_hash_sync(void);
size_t fcuda_qwen4exp_ple_hash_launches(void);

/* Routed-expert GEMV over PACKED weights with raw F8_E8M0 scales (routed_expert_gemv.cu).
 * format 0 = float8_e4m3fn [O,I] with one scale per 32x32 tile; format 1 = MXFP4 [O,I/2]
 * I8-packed E2M1 (low nibble = even K) with row-major [O,ceil(I/32)] scales. Host slices
 * in, y out: uploads, launches, fences and reads back in one call, bit-identical to the
 * Go scalar oracles. Returns 0, -1 (geometry), -2 (graph capture open), -3 (allocation),
 * or a positive cudaError_t. timing_ms may be NULL or point at 3 doubles. */
int fcuda_routed_expert_gemv_e8m0(
    int format, const uint8_t *weight, size_t weight_bytes,
    const uint8_t *scales, size_t scale_bytes, const float *x, float *y,
    int64_t O, int64_t I, double *timing_ms);
size_t fcuda_routed_expert_gemv_launches(void);
/* One-shot deterministic fault seam for package-local -tags cuda tests: kind 1 fails the
 * next call's device allocation (-3), kind 2 rejects its launch with a positive cudaError
 * before any kernel runs, 0 disarms. Production Go APIs do not expose this knob. */
void fcuda_routed_expert_gemv_test_fault(int kind);
/* Resident routed-expert weights: the same formats, kernels and statuses, but the packed
 * weight/scale bytes are uploaded ONCE into pooled device memory named by a never-reused id
 * (*handle, 0 on failure); each resident GEMV moves only x and y. format/O/I must match the
 * upload; an unknown or released id returns -1. Release returns -2 and keeps the id while a
 * graph capture is open. uploads is cumulative; live counts ids currently resident. The
 * test fault seam above also arms the next upload (kind 1) or resident GEMV (kinds 1, 2). */
int fcuda_routed_expert_resident_upload(
    int format, const uint8_t *weight, size_t weight_bytes,
    const uint8_t *scales, size_t scale_bytes, int64_t O, int64_t I, uint64_t *handle);
int fcuda_routed_expert_resident_gemv_e8m0(
    uint64_t handle, int format, const float *x, float *y, int64_t O, int64_t I,
    double *timing_ms);
int fcuda_routed_expert_resident_release(uint64_t handle);
size_t fcuda_routed_expert_resident_uploads(void);
size_t fcuda_routed_expert_resident_live(void);

/* Device-specific allocation/copy helpers for multi-GPU collectives. The ordinary
 * fcuda_malloc/fcuda_h2d/fcuda_d2h path is device-0 + pooled. These helpers deliberately use
 * direct cudaMalloc/cudaFree on the requested device so rank-r collective buffers cannot be
 * recycled into the device-0 pool. */
int fcuda_set_device(int device);
void *fcuda_malloc_on(int device, size_t bytes);
void fcuda_free_on(int device, void *d);
void fcuda_h2d_on(int device, void *d, const void *h, size_t bytes);
/* Select and copy in one invocation, using the existing caller-device scope.
 * Uses the same checked status encoding. Scope restoration failures remain
 * diagnostic-only, as in the legacy helpers; they do not undo a completed copy. */
int fcuda_d2h_on_checked(int device, void *h, const void *d, size_t bytes);
void fcuda_d2h_on(int device, void *h, const void *d, size_t bytes);
void fcuda_d2d_on(int device, void *dst, const void *src, size_t bytes);

/* Host-transfer witnesses (#482/#4738): independent cumulative byte counts in each
 * direction. The two host fences are the only d2h transfers and both add to the D2H
 * counter — fcuda_d2h (a full Read) adds vector bytes, fcuda_argmax_f32 adds only
 * sizeof(int). Every successful fcuda_h2d/fcuda_h2d_on copy adds to H2D. Separate
 * reset/accessors let a whole-operation fixture prove neither direction moved inside
 * its measured interval. */
/* Cross-device hidden-state handoff between layer bands (cuda/peer_handoff.cuh). Each call
 * restores the caller's current device; every copy is synchronous. Status 0 = ok,
 * -1 = null out-pointer, else 1000 + cudaError_t. */
int fcuda_handoff_device_count(int *n);
int fcuda_handoff_peer_probe(int src, int dst, int *can);
int fcuda_handoff_peer_enable(int src, int dst);
void *fcuda_handoff_alloc(int device, size_t bytes);
int fcuda_handoff_free(int device, void *d);
void *fcuda_handoff_pinned_alloc(size_t bytes);
int fcuda_handoff_pinned_free(void *h);
int fcuda_handoff_h2d(int device, void *d, const void *h, size_t bytes);
int fcuda_handoff_d2h(int device, void *h, const void *d, size_t bytes);
int fcuda_handoff_peer_copy(int dst_device, void *dst, int src_device, const void *src, size_t bytes);

size_t fcuda_hostxfer_bytes(void);
void fcuda_hostxfer_reset(void);
size_t fcuda_h2dxfer_bytes(void);
void fcuda_h2dxfer_reset(void);

/* Explicit opt-in F32 MTP pre-layer; same private CUDA stream/owner as ordinary
 * execution. Negative status refuses before producers; positive status closes
 * the shared stream. Success includes final checked completion. Caller retains
 * all pointers until success or process teardown. No capture/profile support. */
int fcuda_qwen35_mtp_admit(const float *prior, const float *embedding,
    const float *hidden_norm, const float *embedding_norm, const float *fc,
    int hidden, float eps);
int fcuda_qwen35_mtp_f32(const float *prior, const float *embedding,
    const float *hidden_norm, const float *embedding_norm, const float *fc,
    float *joined, float *out, int hidden, float eps);
void fcuda_qwen35_mtp_stop(void);

/* Async H2D for compute.AsyncUploader (cuda/async_upload.cuh). fcuda_upload_async stages
 * through a bounded pinned slot pool onto a non-blocking copy stream ordered after g_stream's
 * position at issue: 0 = issued (slot/gen name the fence), 1 = not issued (slot pool exhausted,
 * oversize, or capture open; caller copies synchronously), >=1000 = 1000 + cudaError_t.
 * fcuda_upload_async_fence: 1 = landed, 0 = in flight (block=0 only), >=1000 = failure. */
int fcuda_upload_async(void *d, const void *h, size_t bytes, int *slot, uint64_t *gen);
int fcuda_upload_async_fence(int slot, uint64_t gen, int block);
void fcuda_upload_async_stats(uint64_t *issued, uint64_t *fallback, size_t *pinned);

/* Qwen3.5/3.6 Gated-DeltaNet decode, one complete recurrent token-mixer operation.
 * All pointers are already resident device memory. Projection kind 0 is F32 and
 * kind 1 is Q8_0 with separate block-32 float scales. Only inQKVQ8/inZQ8 additionally
 * accept kind 2=raw Q4_K (144 bytes/256) and kind 3=raw Q6_K (210 bytes/256),
 * canonical row-major [out,hidden], hidden divisible by 256, no separate scales.
 * Packed inputs use the existing configured packed-matmul precision/dispatch,
 * refuse graph capture before submission, and require int-safe panels, tokens
 * <=65535 and capacity for the eight-lane admission envelope. B/A/out stay 0/1.
 * The operation launches packed QKV/Z projections where selected, then the
 * remaining fused input projections, causal depthwise conv + in-place conv-state shift,
 * per-key-head q/k L2 normalization, per-value-head decay/beta delta-rule recurrence
 * fused with gated RMSNorm, and the output GEMV. conv_state [(K-1),convDim] and
 * recurrent_state [nV,kHd,vHd] are updated in place; out [hidden] remains resident.
 * Scratch buffers are caller-owned device allocations. No host pointer/copy or generic
 * attention primitive occurs inside this ABI. The function clears stale launch status,
 * checks every launch, drains already-enqueued work before returning an early error,
 * and finally synchronizes g_stream so asynchronous execution faults propagate. Returns
 * 0 only after confirmed completion; invalid ABI arguments return -1 and stage-coded
 * CUDA launch/execution errors are non-zero. Any non-zero result invalidates dOut and
 * both in-place state buffers at the Go boundary. */
int fcuda_qwen35_gdn_decode_f32(
    const float *dX,
    const void *dInQKV, const float *dInQKVScale, int inQKVQ8,
    const void *dInZ, const float *dInZScale, int inZQ8,
    const void *dInB, const float *dInBScale, int inBQ8,
    const void *dInA, const float *dInAScale, int inAQ8,
    const float *dConvW, const float *dALog, const float *dDtBias,
    const float *dNorm,
    const void *dOutW, const float *dOutWScale, int outWQ8,
    float *dConvState, float *dRecurrentState, float *dOut,
    float *dMixed, float *dZ, float *dB, float *dA, float *dConvOut,
    float *dQNorm, float *dKNorm, float *dCore,
    int hidden, int nK, int nV, int kHd, int vHd, int convKernel, float rmsEps);

/* Whole-operation execution witness. The counter increments once only after every GDN
 * stage above has completed and final stream synchronization succeeds. */
size_t fcuda_qwen35_gdn_operations(void);
void fcuda_qwen35_gdn_operations_reset(void);

/* Multi-token resident twin of fcuda_qwen35_gdn_decode_f32. dX and dOut are
 * row-major [tokens,hidden] device panels; mutable state is carried between rows
 * without any host transfer. Algorithm adapted from llama.cpp gated_delta_net.cu
 * at 0e1d9185c5fe82e905d1f5ae6b2e5dcd607a8dfd (MIT). */
int fcuda_qwen35_gdn_sequence_f32(
    const float *dX, int tokens,
    const void *dInQKV, const float *dInQKVScale, int inQKVQ8,
    const void *dInZ, const float *dInZScale, int inZQ8,
    const void *dInB, const float *dInBScale, int inBQ8,
    const void *dInA, const float *dInAScale, int inAQ8,
    const float *dConvW, const float *dALog, const float *dDtBias,
    const float *dNorm,
    const void *dOutW, const float *dOutWScale, int outWQ8,
    float *dConvState, float *dRecurrentState, float *dOut,
    float *dMixed, float *dZ, float *dB, float *dA, float *dConvOut,
    float *dQNorm, float *dKNorm, float *dCore,
    int hidden, int nK, int nV, int kHd, int vHd, int convKernel, float rmsEps);

/* Experimental opt-in MTP post-convolution replay entry. This declaration
 * exposes the native seam only; it does not advertise a backend capability. */
int fcuda_qwen35_gdn_mtp_post_conv_f32(
    const float *dConvOut, const float *dA, const float *dB,
    const float *dALog, const float *dDtBias,
    float *dStatePool, const float *dZ, const float *dNorm, float *dCore,
    const int *dSnapshots,
    int tokens, int accepted, int nK, int nV, int kHd, int vHd,
    int convDim, float rmsEps);

/* Lane-panel twin of fcuda_qwen35_gdn_decode_f32 for 2..8 independent one-token decode
 * lanes. dX/dOut and every scratch are row-major [lanes, width] panels; lane l reads and
 * updates only convStates[l] / recurrentStates[l]. Each projection weight row is streamed
 * once for the whole lane panel (multi-column GEMV, after the llama.cpp
 * multi-column pattern, MIT). No stream synchronization: the caller fences the batch. */
int fcuda_qwen35_gdn_decode_lanes_f32(
    const float *dX, int lanes,
    const void *dInQKV, const float *dInQKVScale, int inQKVQ8,
    const void *dInZ, const float *dInZScale, int inZQ8,
    const void *dInB, const float *dInBScale, int inBQ8,
    const void *dInA, const float *dInAScale, int inAQ8,
    const float *dConvW, const float *dALog, const float *dDtBias,
    const float *dNorm,
    const void *dOutW, const float *dOutWScale, int outWQ8,
    float *const *convStates, float *const *recurrentStates, float *dOut,
    float *dMixed, float *dZ, float *dB, float *dA, float *dConvOut,
    float *dQNorm, float *dKNorm, float *dCore,
    int hidden, int nK, int nV, int kHd, int vHd, int convKernel, float rmsEps);
/* Count of lane-panel GDN launches that enqueued every stage (execution witness). */
size_t fcuda_qwen35_gdn_lane_panel_launches(void);

/* One-shot deterministic fault seam for package-local -tags cuda tests. stage 2..6
 * simulates that launch check failing (after draining queued work); stage 7 simulates
 * final asynchronous execution failure. Production Go APIs do not expose this knob. */
void fcuda_qwen35_gdn_test_fault(int stage);

/* Decode recurrence path seam for package-local -tags cuda tests: on != 0 forces the
 * global-state kernel where the register-state kernel would run; the counter reports
 * register-state launches, so a test can prove which path a decode took. */
void fcuda_qwen35_gdn_decode_force_global_state(int on);
void fcuda_qwen35_gdn_rowdot_force(int mode);
size_t fcuda_qwen35_gdn_decode_register_state_launches(void);

/* y[P,out] = x[P,in] @ W[out,in]^T   (all row-major f32) via cuBLAS SGEMM. */
void fcuda_matmul_f32(const float *dW, const float *dX, float *dY, int out, int in, int P);

/* fcuda_set_tf32 toggles the cuBLAS math mode for the f32 SGEMM above (Lever 4 of the
 * H100-KERNEL-5X-ROADMAP). on!=0 routes the f32 prefill GEMMs through Hopper/Ampere TENSOR
 * CORES at TF32 input precision with F32 accumulation (a large compute-bound prefill win at a
 * small, disclosed mantissa-only precision cost); on==0 (default) keeps the pedantic FP32-core
 * path the recorded cosine floors were witnessed against. The Go side reads FAK_CUDA_TF32 at
 * init and applies it; a host can flip it post-init via compute.EnableCUDATF32(). Idempotent
 * and safe before fcuda_init (no handle => no-op). The F16 HGEMM path is unaffected. */
void fcuda_set_tf32(int on);

/* fp16 compute path (#484, Caps.UploadDtype + tensor-core HGEMM). __half pointers are
 * passed as void* so THIS header stays free of <cuda_fp16.h> — the cgo type-check (`go vet
 * -tags cuda`) parses it with a plain host compiler and no CUDA toolkit (the #479/#482/#483
 * bar); the .cu casts back to __half. */

/* fcuda_f32_to_f16 narrows a staged f32 device buffer to F16 element-for-element (row-major:
 * dDstHalf[i] = (half)dSrc[i]). The H2D copy lands f32; this is the device-side dtype narrow
 * that makes the resident weight F16 — the Upload(t, F16) narrowing under Caps.UploadDtype. */
void fcuda_f32_to_f16(void *dDstHalf, const float *dSrc, int n);

/* fcuda_f32_to_f16_T narrows AND transpose-repacks a row-major f32 weight [out,in] into a
 * COLUMN-MAJOR F16 weight [out,in] (element (o,i) at o + i*out): dDstHalf[o + i*out] =
 * (half)dSrc[o*in + i]. This is the `Layout` repack at H2D — a ColMajor weight is laid out
 * once at upload so the HGEMM consumes it with op_N (no per-call transpose). */
void fcuda_f32_to_f16_T(void *dDstHalf, const float *dSrc, int out, int in);

/* fcuda_matmul_f16: Y[P,out] = X[P,in] @ W[out,in]^T via cuBLAS tensor-core HGEMM
 * (cublasGemmEx, CUDA_R_16F inputs, CUBLAS_COMPUTE_32F accumulate, CUBLAS_GEMM_DEFAULT_TENSOR_OP).
 * W is resident as __half (uploaded under Caps.UploadDtype); X is f32 and is converted to
 * __half in an internal scratch; Y is f32 (the F32 accumulate keeps the rest of the op chain —
 * RMSNorm/RoPE/SwiGLU/Attention — f32 and unchanged). colMajor==0 => W is row-major [out,in]
 * (op_T, lda=in, the SGEMM recipe); colMajor!=0 => W was transpose-repacked to col-major
 * [out,in] at H2D by fcuda_f32_to_f16_T (op_N, lda=out). Both compute the same Y. */
void fcuda_matmul_f16(const void *dWhalf, const float *dX, float *dY, int out, int in, int P, int colMajor);

/* fcuda_matmul_f16_status: fcuda_matmul_f16 that returns 0 on success, else the cuBLAS status of the
 * failing call (CUBLAS_STATUS_ALLOC_FAILED when the X scratch allocation fails). Used by the V4.1 prefill
 * panel, which must not publish an unwritten Y. Native-only: no cgo binding calls it today. */
int fcuda_matmul_f16_status(const void *dWhalf, const float *dX, float *dY, int out, int in, int P, int colMajor);

/* native quantized device GEMM (#485): the weight stays narrow in VRAM (int8 codes / Q4_K
 * super-block bytes) and the GEMM consumes it directly — no dequant-to-f32 round trip, so the
 * VRAM/bandwidth win the quantized format buys is kept. Both are Approx peers of the cpuref
 * Reference (per-dtype recorded cosine floors in cuda.go: cudaQ8CosineMin tighter than
 * cudaQ4KCosineMin), NOT bit-identity. The activation arrives f32-resident; the kernels quantize
 * (Q8_0) or dequant-fuse (Q4_K) on device, accumulate in F32, and write f32 Y so RMSNorm/RoPE/
 * SwiGLU/Attention stay f32 and unchanged. */

/* fcuda_q8_matmul_f32: Y[P,out] = X[P,in] @ W[out,in]^T where W is resident Q8_0 — int8 codes
 * dCodes[out*in] plus per-block(=block) f32 scales dScales[out*(in/block)] (the side-channel a
 * real Q8 weight carries). X (f32) is quantized to int8 ON DEVICE per block (d=amax/127, the
 * cpuref q8round), then each block's integer dot is scaled by (weight block scale * activation
 * block scale) — the same per-block scheme as cpuref qdot8scalar, so the dynamic range of every
 * group is carried in full f32 and only the in-block code rounds. in must be divisible by block. */
int fcuda_q8_matmul_f32(const int8_t *dCodes, const float *dScales, const float *dX, float *dY,
                        int out, int in, int P, int block);
/* fcuda_q8_matmul_rows_f32 is fcuda_q8_matmul_f32 pinned to the per-row path for every P
 * (1 <= P <= 65535): each row's output is bitwise the P=1 GEMV's, through a row-tiled kernel
 * that reads each weight block once per tile of rows. Both return 0, -1 on bad
 * arguments, 80001 when the activation-code or f32 dequant scratch misses, or 80002 (P>=128
 * fcuda_q8_matmul_f32 only) when the fp16 split scratch misses; nothing launched on a miss. */
int fcuda_q8_matmul_rows_f32(const int8_t *dCodes, const float *dScales, const float *dX, float *dY,
                             int out, int in, int P, int block);

/* fcuda_q4k_matmul_f32: Y[P,out] = X[P,in] @ W[out,in]^T where W is resident Q4_K — the raw
 * llama.cpp k-quant super-block bytes dQ4K, 256 elements per 144-byte super-block (f16 d, f16
 * dmin, 12 bytes of 6-bit-packed sub-block scales+mins, 128 bytes of 4-bit codes). The kernel
 * DEQUANTS each weight fused into the GEMM tile — w = d*scale*code - dmin*min, with (scale,min)
 * unpacked per 32-elem sub-block exactly as the GGUF loader's getScaleMinK4 — and dots it with the
 * f32 activation, F32 accumulate. in must be divisible by 256. There is no activation quant on this
 * decode/small-panel path. P>=128 uses the selected arm: compensated retains f32
 * activation semantics, MMQ quantizes activation to Q8_1, and experimental fp8lt
 * rounds both operands to per-tensor E4M3 with F32 accumulation/output. */
int fcuda_q4k_matmul_f32(const uint8_t *dQ4K, const float *dX, float *dY, int out, int in, int P);
/* Row-exact prompt panels use the selected P=1 decode arm independently for each row. */
int fcuda_q4k_matmul_rows_f32(const uint8_t *w, const float *x, float *y, int out, int in, int rows);
int fcuda_q6k_matmul_rows_f32(const uint8_t *w, const float *x, float *y, int out, int in, int rows);
/* fcuda_q4k_matmul_f32 and fcuda_q2k_matmul_f32 return 0, or 80001 (f32 dequant scratch) or
 * 80002 (fp16 split scratch) when a P>=128 scratch allocation fails (nothing launched).
 * fcuda_q4k_matmul_f32 also returns 80003 for P>=128 when the selected prefill arm is refused, and
 * on the mmq arm 80004 when the device or its loaded MMQ image is below sm_80, the activation is
 * not 16-byte aligned, or the panel geometry is unsupported before any submission.
 * Only that certified 80004 decline permits small-panel fallback. CUDA API/launch errors retain
 * their status; scratch and post-submission failures are terminal, never panel success.
 * fp8lt returns 80005 for unsupported toolkit/device/geometry/capture/heuristic;
 * 81000+cudaError or 82000+cublasStatus preserve runtime failures. It admits only
 * sm_89/sm_90, in%256==0, out%16==0, aligned pointers and int-bounded panels.
 * Non-aligned prompt lengths are padded and trimmed inside the arm. */

/* fcuda_set_q4k_prefill_arm selects the P>=128 Q4_K GEMM arm (P-04): 0 compensated (the f32
 * dequant + three compensated FP16 GEMMs above), 1 mmq, 2 fp8lt, -1 refused. The Go side resolves
 * FAK_CUDA_Q4K_PREFILL and only passes an arm this build implements; any other code refuses. */
void fcuda_set_q4k_prefill_arm(int arm);
/* fcuda_q4k_mmq_launch_count counts completed mmq-arm launches (P-04 parity witness). */
unsigned long long fcuda_q4k_mmq_launch_count(void);
/* Successful MMQ enqueues, not completion fences. Caller serializes with CUDA submission. */
unsigned long long fcuda_q2k_mmq_launch_count(void);
unsigned long long fcuda_q3k_mmq_launch_count(void);
unsigned long long fcuda_q8_mmq_launch_count(void);
/* fcuda_set_q4k_decode_arm selects the P<4 Q4_K GEMV arm (fak#8635): 0 f32 (k_q4k_gemm), 1 mmvq
 * (llama.cpp q8_1 DP4A, cuda/q4k_mmvq.cuh). The mmvq arm returns 80001 when its persistent q8_1
 * scratch misses and 80006 for a shape it refuses; nothing is launched on either. */
void fcuda_set_q4k_decode_arm(int arm);
int fcuda_get_q4k_decode_arm(void);
/* Shared private-stream terminal state, present in every native build profile.
 * Caller holds cudaMu; this is not a lock-free Ready/telemetry query. Nonzero
 * refuses further operand submission until process teardown. Feature macros
 * only select contributing native states, never availability of this bridge. */
int fak_v41_checked_stream_terminal(void);

/* Dormant candidate: P=1 Q/K/V projections share one freshly quantized F32 input.
 * No automatic model dispatch or capture support. Caller holds backend submission
 * serialization, validates device/allocation provenance, and owns immutable X/W
 * and distinct writable outputs/workspace until a successful stream fence.
 * Workspace needs (in/32)*36 bytes with 4-byte alignment; no allocation/cache here.
 * 80006 declines before any launch (including capture); ordinary separate GEMVs
 * may be selected then. Any 70000+CUDA status is a fault, NEVER a fallback signal:
 * retain all operands/workspace and invalidate all outputs until checked drain
 * establishes safe retirement. Zero means enqueued, not completed/Ready.
 * Each invocation quantizes X anew, even if its address matches a previous call. */
int fcuda_q4k_qkv_shared_input_f32(
    const uint8_t *wQ, const uint8_t *wK, const uint8_t *wV,
    const float *x, float *yQ, float *yK, float *yV,
    int outQ, int outK, int outV, int in, void *workspace, size_t workspaceBytes);
/* Qualification-only checked adapter; the tagged Go binding remains opt-in.
 * These declarations do not enable serving dispatch. Without the checked-stream
 * build, state/f32 decline and finish fails; caller still owns submission serialization. */
unsigned long long fcuda_q4k_qkv_qualification_operations(void);
int fcuda_q4k_qkv_qualification_state(void);
int fcuda_q4k_qkv_qualification_finish(void);
int fcuda_q4k_qkv_qualification_f32(
    const uint8_t *wQ, const uint8_t *wK, const uint8_t *wV,
    const float *x, float *yQ, float *yK, float *yV,
    int outQ, int outK, int outV, int in, void *workspace, size_t workspaceBytes);
int fcuda_q4k_qkv_async_finish(void);
int fcuda_q4k_qkv_async_f32(
    const uint8_t *wQ, const uint8_t *wK, const uint8_t *wV,
    const float *x, float *yQ, float *yK, float *yV,
    int outQ, int outK, int outV, int in, void *workspace, size_t workspaceBytes);
/* fcuda_q4k_mmvq_launch_count counts mmvq-arm GEMV launches (parity witness). */
unsigned long long fcuda_q4k_mmvq_launch_count(void);
int fcuda_q4k_mmvq_matmul_f32(const uint8_t *dQ4K, const float *dX, float *dY, int out, int in, int P);
/* Counts accepted fp8lt GEMM enqueues; a synchronized read is still required. */
unsigned long long fcuda_q4k_fp8lt_launch_count(void);

/* fcuda_q2_0_matmul_f32: Y[P,out] = X[P,in] @ W[out,in]^T where W is resident PACKED TERNARY
 * Q2_0 (#4872) — 2-bit codes dCodes[out*in/4] (4 weights/byte, LSB-first, u∈{0,1,2} → t=u-1)
 * plus per-block(=block) f32 scales dScales[out*(in/block)]. The weight never expands to f32/f16:
 * the kernel unpacks the signed ternary indicator and multiply-accumulates the f32 activation X
 * directly, folding one block scale at block end (the cpuref q2RowDot scheme). No activation quant
 * — the weight is the narrow operand. F32 accumulate/output. in must be divisible by block. */
void fcuda_q2_0_matmul_f32(const uint8_t *dCodes, const float *dScales, const float *dX, float *dY,
                           int out, int in, int P, int block);
/* NVFP4 W4A16 correctness baseline. dPayload is NewNVFP4's packed row-major E2M1 bytes
 * [out,in/2], immediately followed by raw E4M3FN scales [out,in/16]. F32 activations are
 * rounded to BF16 RNE in-kernel; products/additions are serial FP32 without FMA, and the
 * tensor scale is multiplied once per output after the K reduction. Activations are required
 * to be finite and remain finite after BF16 RNE; this asynchronous ABI does not scan device
 * data. The weight remains packed in device memory. Returns 0 or a positive cudaError_t from
 * launch validation. */
int fcuda_nvfp4_w4a16_f32(const uint8_t *dPayload, const float *dX, float *dY,
                          int out, int in, int P, float globalScale);
/* fcuda_nvfp4_w4a16_f32 with the [out,in/16] scale plane at its own pointer, so a
 * row view of a stacked weight addresses codes and scales independently. */
int fcuda_nvfp4_w4a16_split_f32(const uint8_t *dPacked, const uint8_t *dScales,
                                const float *dX, float *dY, int out, int in, int P,
                                float globalScale);
enum {
  FCUDA_NVFP4_LT_OK = 0,
  FCUDA_NVFP4_LT_GEOMETRY = -1,
  FCUDA_NVFP4_LT_CAPTURE = -2,
  FCUDA_NVFP4_LT_COMPILE_UNSUPPORTED = -3,
  FCUDA_NVFP4_LT_RUNTIME_UNSUPPORTED = -4,
  FCUDA_NVFP4_LT_WORKSPACE_UNAVAILABLE = -5,
  FCUDA_NVFP4_LT_HEURISTIC_UNAVAILABLE = -6,
  FCUDA_NVFP4_LT_CUBLAS_ERROR_BASE = -100,
  FCUDA_NVFP4_LT_CUDA_ERROR_BASE = -200
};

/* Preflight performs no device allocation or launch and returns
 * cublasLtGetVersion's major*10000+minor*100+patch value. Architecture and
 * affected-version policy stays in nvfp4CUBLASLtPolicy on the Go side. */
int fcuda_nvfp4_w4a4_preflight(size_t *library_version);

/* W and A are canonical packed-E2M1 + linear-E4M3 resident payload regions.
 * The caller supplies distinct device-only scratch buffers; this operation
 * zero-fills and permutes them to VEC16_UE4M3 128x4 tiles on g_stream before
 * the equivalent column-major TN GEMM. */
int fcuda_nvfp4_w4a4_f32(const uint8_t *dW, const uint8_t *dWLinearScale,
                         uint8_t *dWScaleScratch, size_t wScaleScratchBytes,
                         const uint8_t *dA, const uint8_t *dALinearScale,
                         uint8_t *dAScaleScratch, size_t aScaleScratchBytes,
                         float *dY, int out, int k, int rows,
                         float alpha, int skip_algo_66);

/* Monotonic count of successful cublasLtMatmul enqueues, for device QA. */
uint64_t fcuda_nvfp4_w4a4_lt_calls(void);
// Typed default-off Q5/Q6 q8_1 qualification; legacy void ABI stays unchanged.
// Default-off retained Q5_K/Q6_K P>=128 MMQ family; matching native archive required.
int fcuda_q56k_mmq_enabled(void);
unsigned long long fcuda_q56k_mmq_launch_count(int kind);
int fcuda_q56k_mmq_preflight(const uint8_t *w, const float *x, int out, int in, int p, int kind);
int fcuda_q56k_mmq_matmul_checked_f32(const uint8_t *w, const float *x, float *y, int out, int in, int p, int kind);
void fcuda_q56k_mmq_retirement_failed(int first);
/* Default Q6_K P>=8 prompt arm over the same MMQ family: 1 = mmq, 0 = legacy k_q6k_gemm.
 * fcuda_q6k_prefill_mmq_f32 returns 80011 (declined) before any enqueue when the caller must
 * run fcuda_q6k_matmul_checked_f32 instead. */
void fcuda_set_q6k_prefill_arm(int arm);
int fcuda_q6k_prefill_mmq_f32(const uint8_t *w, const float *x, float *y, int out, int in, int p);
void fcuda_set_q6k_decode_arm(int arm);
unsigned long long fcuda_q6k_mmvq_launch_count(void);
int fcuda_q56k_mmvq_enabled(void);
int fcuda_q56k_mmvq_terminal(void);
unsigned long long fcuda_q56k_mmvq_launch_count(int kind);
int fcuda_q56k_mmvq_preflight(const uint8_t *w, const float *x, int out, int in, int p, int kind);
int fcuda_q5k_matmul_checked_f32(const uint8_t *w, const float *x, float *y, int out, int in, int p);
int fcuda_q6k_matmul_checked_f32(const uint8_t *w, const float *x, float *y, int out, int in, int p);
void fcuda_q5k_matmul_f32(const uint8_t *dQ5K, const float *dX, float *dY, int out, int in, int P);
void fcuda_q6k_matmul_f32(const uint8_t *dQ6K, const float *dX, float *dY, int out, int in, int P);
/* Exact DS4.1 Q5_K vocabulary head cohort. P=1 preserves the ordinary scalar
 * specialization; P=2..4 runs one four-row tile over the same resident weight. */
int fcuda_v41_q5k_shared_head_f32(const uint8_t *dQ5K, const float *dX, float *dY,
                                  int out, int in, int P);
unsigned long long fcuda_v41_q5k_shared_head_launch_count(void);

/* fcuda_q2k_matmul_f32: Y[P,out] = X[P,in] @ W[out,in]^T where W is resident Q2_K — the raw
 * llama.cpp k-quant super-block bytes dQ2K, 256 elements per 84-byte super-block (16 scale bytes,
 * 64 quant bytes, f16 d, f16 dmin). Fused dequantization on device, F32 accumulate.
 * Eliminates A100 CPU decode offload on sm_80/sm_89/sm_90 (#11945). */
int fcuda_q2k_matmul_f32(const uint8_t *dQ2K, const float *dX, float *dY, int out, int in, int P);
void fcuda_q2k_gemv(const uint8_t *dQ2K, const float *dX, float *dY, int out, int in, int P);
void fcuda_q2k_gemm_panel(const uint8_t *dQ2K, const float *dX, float *dY, int out, int in, int P);

/* fcuda_q3k_matmul_f32: Y[P,out] = X[P,in] @ W[out,in]^T where W is resident Q3_K — the verbatim
 * llama.cpp 110-byte 256-element super-block stream (32 B hmask, 64 B low codes, 12 B 6-bit scales,
 * f16 d). P < 128 runs the f32 dequant-fused panel (cuda/q3k_matmul.cuh), or for P <= 3 with the
 * mmvq decode arm (fcuda_set_q4k_decode_arm(1), FAK_CUDA_Q4K_DECODE=mmvq) llama.cpp's q8_1 DP4A MMVQ
 * (cuda/q3k_mmvq.cuh); P >= 128 dequantizes to a transient f32 image and runs the compensated fp16
 * GEMM. Returns 0, a cudaError_t for refused operands or a launch error (panel arm), 80001 (scratch
 * miss), or 80002/83000+ (fp16 split scratch); nothing is launched on a scratch miss. */
int fcuda_q3k_matmul_f32(const uint8_t *dQ3K, const float *dX, float *dY, int out, int in, int P);
/* fcuda_q3k_mmvq_launch_count counts Q3_K MMVQ kernel launches (parity witness). */
unsigned long long fcuda_q3k_mmvq_launch_count(void);

/* fcuda_iq2xxs_gemv / fcuda_iq2xs_gemv: Y[P,out] = X[P,in] @ W[out,in]^T where W is the resident
 * verbatim llama.cpp IQ2_XXS (66 B) / IQ2_XS (74 B) 256-element super-block stream; decode fused
 * into a warp-per-row GEMV, f32 activations, F32 accumulate (cuda/iq_gemv.cuh, oss-index TICKET-01). */
void fcuda_iq2xxs_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
/* V4.1 grouped routed-expert panels (cuda/v41_routed_panel.cuh): activation and BF16 publication over
 * borrowed F32 panels. Return 0 when enqueued (status record issued, caller reads it later), else a
 * negative refusal or a positive/offset status. base is the element offset of the first lane row. */
int fak_v41_routed_panel_compiled(int kind);
int fak_v41_routed_panel_swiglu_chunk(const float *gate, const float *up, float *out, unsigned *status,
                                      int width, int base, int rows, float limit, const float *weights, int site);
int fak_v41_routed_panel_down_publish(const float *panel, float *out, unsigned *status,
                                      int width, int base, int rows, unsigned site);
/* fcuda_iq2xxs_gemv_multi / fcuda_q2k_gemv_multi (cuda/iq_gemv_multirow.cuh, cuda/quant_matmul_multirow.cuh):
 * the same Y[P,out] = X[P,in] @ W^T contract, one launch per <=8 rows, each row bit-identical to the
 * P=1 launch of the legacy kernel. Weight bytes are read once per super-block for all rows.
 * Return 0, or 1 when the geometry is refused (nothing launched). */
int fcuda_iq2xxs_gemv_multi(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
int fcuda_q2k_gemv_multi(const uint8_t *dQ2K, const float *dX, float *dY, int out, int in, int P);
/* fcuda_iq2xs_gemv_multi / fcuda_iq1m_gemv_multi (cuda/iq_gemv_multirow.cuh): the same multi-row contract over
 * resident IQ2_XS (74 B) and IQ1_M (56 B) weights; each row bit-identical to the rows=1 legacy launch. */
int fcuda_iq2xs_gemv_multi(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
int fcuda_iq1m_gemv_multi(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
void fcuda_iq2xs_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
/* fcuda_iq1m_gemv / fcuda_iq4nl_gemv: the same contract over resident verbatim IQ1_M (56 B / 256)
 * and IQ4_NL (eight 18 B / 32 blocks = 144 B / 256) weights (cuda/iq_gemv.cuh, llama.cpp @571d0d54). */
void fcuda_iq1m_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
void fcuda_iq4nl_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
/* fcuda_iq2s_gemv / fcuda_iq3xxs_gemv / fcuda_iq3s_gemv: the same contract over resident verbatim
 * IQ2_S (82 B / 256), IQ3_XXS (98 B / 256) and IQ3_S (110 B / 256) weights (cuda/iq23s_gemv.cuh). */
void fcuda_iq2s_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
void fcuda_iq3xxs_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
void fcuda_iq3s_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
/* fcuda_situ_act_f32 / fcuda_situ_combine_f32: elementwise halves of a routed situ-activation
 * expert MLP (cuda/situ_moe.cuh), rounding in the host forward's order (no FMA contraction). */
void fcuda_situ_act_f32(const float *dGU, int guStride, const float *dGUScale, float *dAct,
                        int actStride, int width, int picks, double beta, double linBeta);
void fcuda_situ_combine_f32(const float *dD, int dStride, const float *dDnScale,
                            const float *dWeight, float *dOut, int hidden, int picks);
/* fcuda_nvfp4_w4a16_warp_f32: fcuda_nvfp4_w4a16_split_f32's math with a warp-per-row, lane-split
 * K reduction (cuda/nvfp4_warp_gemv.cuh); not bit-equal to the serial reference order. */
int fcuda_nvfp4_w4a16_warp_f32(const uint8_t *dPacked, const uint8_t *dScales, const float *dX,
                               float *dY, int out, int in, int P, float globalScale);
/* fcuda_iq4xs_matmul_f32: Y[P,out] = X[P,in] @ W[out,in]^T where W is resident verbatim llama.cpp
 * IQ4_XS (136 B / 256: f16 d, u16 scales_h, scales_l[4], qs[128]). P < 32 runs the f32 warp-per-row
 * GEMV, or for P <= 3 with the mmvq decode arm (fcuda_set_q4k_decode_arm(1)) llama.cpp's q8_1 DP4A
 * MMVQ; P >= 32 decodes into fp16 hi/lo halves and runs the compensated fp16 GEMM
 * (cuda/iq4xs_mmvq.cuh, llama.cpp @571d0d54). Returns 0, cudaErrorInvalidValue for refused operands,
 * 80001 (scratch miss), or 80002/83000+ (fp16 split scratch); nothing is launched on a refusal. */
int fcuda_iq4xs_matmul_f32(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
/* Launch counters for the IQ4_XS MMVQ and dequant-GEMM arms (parity witness). */
unsigned long long fcuda_iq4xs_mmvq_launch_count(void);
unsigned long long fcuda_iq4xs_dequant_gemm_launch_count(void);

/* fcuda_v41_prefill_dequant_fp16 (cuda/v41_prefill_dequant.cuh): whole-matrix dequant of a resident
 * [out,in] IQ matrix to fp16 scratch dY (row-major, RNE). fmt 0 = IQ2_XXS, 1 = IQ2_XS, 2 = IQ1_M.
 * Returns 0 when launched, 1 for refused geometry or fmt (nothing launched), else a cudaError_t. */
int fcuda_v41_prefill_dequant_fp16(int fmt, const uint8_t *dW, uint16_t *dY, int out, int in);

/* fcuda_v41_prefill_gemm_panel (cuda/v41_prefill_dequant.cuh): Y[P,out] = X[P,in] @ W[out,in]^T for
 * a resident IQ matrix W via a fp16 dequant scratch and cublasGemmEx (F32 accumulate, F32 out).
 * Returns 0 on success, 1 refused arguments, 2 scratch allocation failure, 3+ dequant launch error,
 * or 100+cublasStatus_t when the HGEMM failed (Y not written). */
int fcuda_v41_prefill_gemm_panel(int fmt, const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);

/* Staged upload of host-resident expert weights (cuda/v41_prefill_stage.cuh). reserve is all-or-nothing:
 * it sizes two device slots, two pinned host slots and the fp16 dequant scratch once, or rolls back.
 * upload issues an async H2D on a copy stream into the next FREE slot (*slot and *gen out; the ticket is
 * the (slot, gen) pair): 0 issued, 1 refused, else 1000+cudaError_t. compute_wait makes g_stream wait on
 * the ticket; release records the g_stream position after the consumers. Every ticket call refuses a
 * stale generation. The staged GEMM returns 0, 1 refused, 2 scratch, 3+ dequant, or 100+cublasStatus_t. */
int fcuda_v41_stage_reserve(size_t slot_bytes, size_t fp16_bytes);
int fcuda_v41_stage_upload(const void *h, size_t n, int *slot, unsigned long long *gen);
int fcuda_v41_stage_compute_wait(int slot, unsigned long long gen);
int fcuda_v41_stage_release(int slot, unsigned long long gen);
void *fcuda_v41_stage_dev(int slot);
void fcuda_v41_stage_flush_timing(void);
void fcuda_v41_stage_counters(unsigned long long *uploads, unsigned long long *bytes, double *device_ms);
int fcuda_v41_prefill_gemm_panel_staged(int slot, unsigned long long gen, size_t off, int fmt, const float *dX, float *dY, int out, int in, int P);
/* fcuda_v41_prefill_routed_layer (cuda/v41_prefill_routed.cuh): the routed MoE of one prefill layer on
 * g_stream over a staged blob of U used experts (gate, up, down raw IQ bytes per expert, stride 2*gb+db).
 * dRowF/dWtF hold P (token row as f32, weight) pairs grouped by expert; hGroupOff[U+1] is host. dOut
 * (T x H f32) is zeroed then accumulated. Returns 0, 1 refused, 2 not reserved, 3+ dequant, 5 fp16 range
 * guard tripped (dOut invalid; run the per-projection f32 arm),
 * 100+cublasStatus_t, or 1000+cudaError_t. fcuda_v41_routed_reserve(tmax, H, I) must succeed first. */
int fcuda_v41_routed_reserve(int tmax, int H, int I);
int fcuda_v41_prefill_routed_layer(int slot, unsigned long long gen, int fmt, const float *dX, const float *dRowF, const float *dWtF, const int *hGroupOff, int U, int H, int I, int T, float limit, float *dOut);
/* fcuda_v41_routed_grouped_reserve (cuda/v41_prefill_routed_grouped.cuh): scratch for the grouped (bucketed,
 * strided-batched) routed layer: tmax rows, E blob experts, H x I; slab_bytes bounds the fp16 weight slab and
 * must hold at least one expert. All or nothing: 0 ok, 1 refused, 2 allocation failed. */
int fcuda_v41_routed_grouped_reserve(int tmax, int E, int H, int I, size_t slab_bytes);
/* fcuda_v41_prefill_routed_layer_grouped: same arguments and return codes as fcuda_v41_prefill_routed_layer.
 * Experts are bucketed by padded row count and batched. Not bit-identical to the per-expert entry: the
 * route-weighted scatter sums with atomicAdd. Requires U <= E of the grouped reservation. */
int fcuda_v41_prefill_routed_layer_grouped(int slot, unsigned long long gen, int fmt, const float *dX, const float *dRowF, const float *dWtF, const int *hGroupOff, int U, int H, int I, int T, float limit, float *dOut);

/* per-row RMSNorm: y[r,:] = x[r,:] * rsqrt(mean(x[r,:]^2) + eps) * w[:]  (rows x n). */
void fcuda_rmsnorm_f32(const float *dX, const float *dW, float *dY, int rows, int n, float eps);
/* shape-aware dispatched RMSNorm: selects warp-per-row for fitting widths or block-per-row for wide rows */
void fcuda_rmsnorm_dispatched_f32(const float *dX, const float *dW, float *dY, int rows, int n, float eps);
/* fused RMSNorm + residual add: residual_out = x + residual_in; y = rmsnorm(residual_out, w, eps).
 * Supports in-place aliasing (residual_out == dResidualIn or dX). */
void fcuda_rmsnorm_fused_residual_add_f32(const float *dX, const float *dResidualIn, const float *dW,
                                         float *dResidualOut, float *dY, int rows, int n, float eps);

/* RoPE (HF non-interleaved rotate_half) on x[nHeads*headDim] at absolute position pos. */
void fcuda_rope_f32(float *dX, int pos, int nHeads, int headDim, double theta);
/* Qwen3.5/3.6 partial RoPE: preserve the unrotated tail of each head while rotating
 * only rotaryDim values. Inputs remain unchanged; qOut/kOut are full-width copies. */
void fcuda_partial_rope_qk_f32(const float *dQ, const float *dK, float *dQOut, float *dKOut,
                               int pos, int nQHeads, int nKHeads, int headDim,
                               int rotaryDim, double theta);
/* In-place x *= sigmoid(gate), used by Qwen3.5/3.6's full-attention output gate. */
void fcuda_sigmoid_mul_f32(float *dX, const float *dGate, int n);
/* Split Qwen3.5/3.6 head-interleaved [query,gate] projection output on device. */
void fcuda_split_qwen35_qg_f32(const float *dQG, float *dQ, float *dGate,
                               int nHeads, int headDim);

/* SwiGLU: y = silu(g) * u, elementwise, length n. */
void fcuda_swiglu_f32(const float *dG, const float *dU, float *dY, int n);

/* dst += src (length n); and dst[r,:] += bias[:] (rows x width). */
void fcuda_add_f32(float *dDst, const float *dSrc, int n);
void fcuda_add_bias_f32(float *dDst, const float *dBias, int rows, int width);

/* append n floats from src into dstBase at a SCALAR float offset (the KV-append, kernel
 * form so cudaGraphExecUpdate can patch the offset across a growing cache). */
void fcuda_kv_write(float *dstBase, const float *src, int offset, int n);

/* Decode attention: q[nH*hd] (one position), K/V [nPos, nKV*hd] row-major; causal by
 * construction (the cache holds exactly the attendable keys). grp = nH/nKV. out[nH*hd].
 *
 * fcuda_attention_f32 is the NAIVE baseline (#486): it materializes a full scores[nH*nPos]
 * row in a persistent global scratch (g_attn_scratch, grown once to nH*maxPos) and makes
 * four passes over it. Retained only as the fused-vs-naive microbench baseline.
 *
 * fcuda_flash_attention_f32 is the FUSED replacement on the live Attention path (#486): a
 * FlashAttention online-softmax kernel that streams the KV window with a running (max, sum,
 * acc) so NO scores[nPos] buffer is materialized — its only scratch is per-block shared
 * memory (query row + reduction row), so there is no per-call global allocation. maxPos is
 * accepted for a signature parallel to the naive baseline but is unused. Same f32 result as
 * the naive kernel up to reduction order (the Approx cudaFlashAttnCosineMin floor). */
void fcuda_attention_f32(const float *dQ, const float *dK, const float *dV, float *dOut,
                         int nPos, int maxPos, int nH, int nKV, int hd, float scale);
void fcuda_flash_attention_f32(const float *dQ, const float *dK, const float *dV, float *dOut,
                               int nPos, int maxPos, int nH, int nKV, int hd, float scale);

/* Paged KV (opt-in FAK_CUDA_PAGED_KV; cuda/paged_attention_vllm.cuh, vLLM v0.11.0).
 * Caches use vLLM's block layout: K [blocks, nKV, hd/4, block, 4], V [blocks, nKV, hd, block].
 * fcuda_paged_attention_f32 is decode attention of q [num_seqs, nH*hd] through
 * block_tables [num_seqs, max_blocks] and device seq_lens [num_seqs]; it picks upstream's
 * v1 or partitioned v2 kernel and needs fcuda_paged_attention_scratch_floats() floats of
 * scratch for v2. fcuda_paged_kv_write_f32 writes `tokens` rows into one page from
 * block_offset (k2 / k2_cache: an optional second key-layout plane). fcuda_paged_kv_gather_f32
 * unpacks rows [0, tokens) of one plane back to row-major. All return 0 or a refusal. */
long long fcuda_paged_attention_scratch_floats(int num_seqs, int num_heads, int head_size,
                                               int max_seq_len);
int fcuda_paged_attention_f32(float *out, const float *q, const float *k_cache,
                              const float *v_cache, const int *block_tables, const int *seq_lens,
                              int num_seqs, int num_heads, int num_kv_heads, int head_size,
                              int max_num_blocks_per_seq, int max_seq_len, float scale,
                              float *scratch, long long scratch_floats);
int fcuda_paged_attention_supported(int head_size, int block_size);
int fcuda_paged_kv_write_f32(float *k_cache, float *v_cache, float *k2_cache, const float *k,
                             const float *v, const float *k2, int block_idx, int block_offset,
                             int tokens, int num_kv_heads, int head_size, int block_size);
/* Multi-page append: copies 1..64 distinct host block IDs into a by-value kernel
 * argument before returning. No host pointer is retained. Caller holds cudaMu,
 * prepares all pages, and preserves source/arena lifetimes on g_stream as above. */
int fcuda_paged_kv_write_pages_f32(float *k_cache, float *v_cache, float *k2_cache,
                                   const float *k, const float *v, const float *k2,
                                   const int *block_ids, int num_blocks, int capacity_blocks,
                                   int block_offset, int tokens, int num_kv_heads,
                                   int head_size, int block_size);
int fcuda_paged_kv_gather_f32(float *dst, const float *cache, const int *block_table, int tokens,
                              int num_kv_heads, int head_size, int block_size, int key_layout);
int fcuda_paged_store_int(int *dst, int value);
int fcuda_paged_rebuild_block_table(int *dst, const int *spans, const int *live_values,
                                    const int *live_offsets, int rows, int total_cols);
int fcuda_paged_chunked_prefill_attention_f32(
    const float *dQ, const float *dKCache, const float *dVCache,
    const int *dBlockTable, int maxBlocksPerSeq,
    const float *dKFresh, const float *dVFresh, float *dOut,
    int tokens, int prefix, int nH, int nKV, int hd, int block_size, float scale);

/* Dense HAL prompt panel (model.promptPanelBackend). fcuda_rope_panel_f32 rotates row t of
 * dX [tokens, nHeads*headDim] at start+t into dY. fcuda_causal_attention_panel_f32 attends
 * query row t of dQ [tokens, nH*hd] to K/V rows [0, prefix+t]. Both return 0 or a refusal. */
int fcuda_rope_panel_f32(const float *dX, float *dY, int tokens, int start,
                         int nHeads, int headDim, double theta);
int fcuda_causal_attention_panel_f32(const float *dQ, const float *dK, const float *dV, float *dOut,
                                     int tokens, int prefix, int nH, int nKV, int hd, float scale);

/* Split-KV multi-query speculative verify attention (#11100).
 * Q is [qLen, nH, hd], K is [kvLen, nKV, hd], V is [kvLen, nKV, hd], Out is [qLen, nH, hd].
 * Query tiling across BLOCK_M with KV sequence splitting across NUM_SEGMENTS
 * thread blocks and online softmax merging. */
int fcuda_spec_verify_attention_f32(const float *dQ, const float *dK, const float *dV, float *dOut,
                                   int qLen, int kvLen, int nH, int nKV, int hd, float scale);
int fcuda_spec_verify_attention_batch_invariant_f32(
    const float *dQ, const float *dK, const float *dV, float *dOut,
    int qLen, int kvLen, int nH, int nKV, int hd, float scale);
int fcuda_spec_verify_recompute_check_f32(
    const float *dQ, const float *dK, const float *dV, const float *dVerifyOut,
    int qLen, int kvLen, int nH, int nKV, int hd, float scale, int *outFirstMismatch);

/* Arbitrary 2D causal tree verification attention for K=qLen<=32. Mask row q
 * is a host uint32 bitset containing exactly self plus candidate ancestors;
 * prefix keys [0,kvLen-qLen) are always visible. The rows are passed through
 * CUDA launch-parameter space, so mask lookup performs no global-memory load. */
int fcuda_tree_verify_attention_f32(
    const float *dQ, const float *dK, const float *dV, float *dOut,
    const uint32_t *hMaskRows,
    int qLen, int kvLen, int nH, int nKV, int hd, float scale);

/* GLM-MoE-DSA sparse attention (model.glmDsaAttendCached's inner loop) for ONE query position
 * over nSel host-SELECTED, gathered, causal keys: per query head h, scores[i]=scale·dot(q_h,
 * selK_i_h), softmax over i, out_h=Σ softmax_i·selV_i_h. selK is [nSel, nH*kd], selV [nSel, nH*vd]
 * (the host gather laid all nH heads contiguous per selected position: head h at i*nH*kd+h*kd /
 * i*nH*vd+h*vd). kd (qkNope+qkRope) and vd DIFFER under MLA, so both are carried. Online-softmax
 * (running max/sum/acc) — no scores[nSel] row. The selection itself (index scores + top-k) is
 * computed host-side, so this attends the SAME keys as the host loop; Approx vs cpuref only in f32
 * reduction order (cudaDsaSparseAttnCosineMin). out[nH*vd]. */
void fcuda_dsa_sparse_attend_f32(const float *dQ, const float *dSelK, const float *dSelV, float *dOut,
                                 int nSel, int nH, int kd, int vd, float scale);

/* argmax over logits[n]: returns the SMALLEST index attaining the maximum value (the
 * cpuref first-max tie-break), copied back to the host as the single scalar fence. */
int fcuda_argmax_f32(const float *dLogits, int n);

/* GLM-MoE-DSA learned-indexer SCORE + top-k SELECTION for ONE query position, on-device.
 * For each cached key k (0..nKeys-1) with position k<=queryPos: score(k) = Σ_h weights[h] *
 * relu(scale * Σ_d indexQ[h*indexDim+d] * indexK[k*indexDim+d]); the per-key/per-head dot is
 * accumulated in DOUBLE precision so the device scores match the host f64 scores bit-closely
 * (selection-stable, not merely cosine-close — the indexer drives a discrete top-k, so it must be
 * reduction-faithful). dIndexQ is [nH*indexDim], dIndexK [nKeys*indexDim], dWeights [nH], all
 * device-resident. The kernel writes the per-key scores to dScores[nKeys] (device scratch), then a
 * selection kernel picks the top-k positions (score descending, ties by lower position — the
 * dsaTopKIndices order). The f64 score scratch is allocated internally. The selected positions are
 * copied back into host outIdx[0..ret-1]; ret = min(topK, #valid keys) is returned. outIdx must have
 * room for topK ints. */
int fcuda_dsa_index_select_f32(const float *dIndexQ, const float *dIndexK, const float *dWeights,
                               int nKeys, int nH, int indexDim, int queryPos,
                               int topK, float scale, int *outIdx);
int fcuda_dsa_index_quant_and_cache_i8(
    const float *dIndexK, int8_t *dKCache, float *dScaleCache,
    const int *blocks, int num_map_blocks, int num_cache_blocks,
    int first_offset, int tokens, int indexDim);
int fcuda_dsa_index_select_quant_i8(const float *dIndexQ, const int8_t *dIndexKQ,
                                    const float *dIndexKScales, const float *dWeights,
                                    int nKeys, int nH, int indexDim, int queryPos,
                                    int topK, float scale, int *outIdx);

/* AWQ (Activation-aware Weight Quantization) 4-bit kernels.
 * AWQ format: 4-bit weights packed 2 per byte (nibble-packed), per-channel scales.
 * Dequantization: weight = scale[o] * (code - 8), where 8 is the zero-point. */

/* fcuda_awq_gemv: y[out] = AWQ[out,in] @ x[in] where AWQ is 4-bit packed [out, in/2].
 * dScales[out] holds per-channel scales. */
void fcuda_awq_gemv(const uint8_t *dW, const float *dScales, const float *dX, float *dY, int out, int in);

/* fcuda_awq_gemm: Y[P,out] = X[P,in] @ AWQ[out,in]^T (batched AWQ matmul). */
void fcuda_awq_gemm(const uint8_t *dW, const float *dScales, const float *dX, float *dY, int out, int in, int P);

/* GPTQ (AutoGPTQ/GPTQModel) int32-packed weight-only kernels.
 * Codes are packed pack=32/bits per int32 along the input dim (dW [in/pack, out]);
 * zero-points are packed the same way along the output dim (dZeros [nGroups, out/pack]);
 * dScales is f32 [nGroups, out]. dGidx is an optional int32 [in] activation-order group
 * index (NULL => group = i/groupSize, clamped to nGroups-1). Dequant mirrors
 * internal/model/gptq.go: weight[o,i] = (code - (zero+1)) * scale[g,o]. */

/* fcuda_gptq_gemv: y[out] = GPTQ[out,in] @ x[in], dequant fused into the GEMV tile. */
void fcuda_gptq_gemv(const uint32_t *dW, const uint32_t *dZeros, const float *dScales,
                     const int32_t *dGidx, const float *dX, float *dY,
                     int out, int in, int bits, int groupSize, int nGroups);

/* CUDA-graph decode: capture one token's whole op stream on g_stream, then replay it as a
 * single launch — collapsing ~600 WSL CUDA calls/token into one (the only way past the
 * proven ~12 tok/s op-per-call floor). begin starts capture; end_launch ends it,
 * instantiates, launches, fences, and frees the graph. Both return 0 on success. The
 * caller guarantees: no cudaMalloc happens during capture (the pool is pre-warmed and the
 * KV is fixed-capacity), and the host stays pinned to one OS thread across the token. */
/* Qualification-only capture-once #10945, native build macro
 * FAK_CUDA_CAPTURE_ONCE_QUALIFICATION. No ordinary HAL/default activation.
 * Caller serializes with cudaMu, pins device 0, and retains every captured buffer
 * (including pooled scratch) at a stable address until release returns 0.
 * Owner != NULL after a failed create must still be released. A nonzero release
 * retains owner and caller storage. Never retry an uncertain execution eagerly.
 * Input contents may change only outside capture, on g_stream before replay;
 * addresses and geometry never change. Position must increase by exactly one.
 * At each replay refill any in-place RoPE inputs before launching. Dense F32
 * flash attention only; these entrypoints do not admit hybrid/typed-KV routes.
 * Codes: 1 admission, 2 allocation/free, 3 capture/native, 4 launch, 5 drain.
 * After a begin succeeds, end is mandatory even when a capture operator fails. */
int fak_graph_once_create(int capacity, void **owner);
int fak_graph_once_begin(void *owner, int pos);
int fak_graph_once_rope(void *owner, float *x, int heads, int hd, double theta);
int fak_graph_once_kv_write(void *owner, float *dst, const float *src, int width);
int fak_graph_once_attention(void *owner, const float *q, const float *k,
    const float *v, float *out, int heads, int kvHeads, int hd, float scale);
int fak_graph_once_end(void *owner);
int fak_graph_once_replay(void *owner, int pos);
int fak_graph_once_release(void **owner);
int fak_graph_once_copy_input(void *owner, void *dst, const void *src, size_t bytes);
int fak_graph_once_abort(void *owner);

int fcuda_graph_begin(void);
/* fcuda_graph_end_launch returns 0, or the first failing step: end capture, instantiate,
 * launch, or the fence synchronize where a fault inside the replayed graph appears.
 * graph_fence.go mirrors these codes. */
#define FCUDA_GRAPH_END_CAPTURE_FAILED 1
#define FCUDA_GRAPH_INSTANTIATE_FAILED 2
#define FCUDA_GRAPH_LAUNCH_FAILED 3
#define FCUDA_GRAPH_FENCE_FAILED 4
int fcuda_graph_end_launch(void);
/* fcuda_graph_reset drops the kept exec graph so the next session captures fresh (the exec
 * is tied to one session's buffer addresses). Called at session start. */
void fcuda_graph_reset(void);
/* fcuda_graph_abort ends an open capture and discards it WITHOUT launching — the recovery
 * half of fcuda_graph_begin for a Go-side panic mid-capture. Clears the stream's capture
 * state (and any sticky error) so the next op/request runs normally instead of cascading. */
void fcuda_graph_abort(void);
/* fcuda_graph_prewarm deepens every pooled scratch size class by `extra` spare buffers,
 * called OUTSIDE capture right before fcuda_graph_begin so a captured decode forward that
 * holds several same-size transients live at once (per-layer RMSNorm outputs, etc.) is served
 * entirely from the free list and never hits an illegal mid-capture cudaMalloc (#969). */
void fcuda_graph_prewarm(int extra);

/* NK/CKR: shared NCCL/CUDA error-handling macros for the NCCL device-collective .cu files
 * (cuda_nccl.cu, cuda_nccl_pg.cu) — one copy instead of each file duplicating the same
 * boilerplate. The guard lets a .cu file define its own before including this header if it
 * ever needs different behavior. The macro bodies name ncclResult_t/cudaError_t/fprintf,
 * which must be visible at the point of USE (not at this definition) — every .cu file in this
 * repo includes cuda_backend.h first and only expands these macros later, after
 * <cuda_runtime.h>/<nccl.h>/<stdio.h> follow, so this stays a standalone-parseable plain-C
 * header (no expansion happens here). */
#ifndef NK
#define NK(call) do { ncclResult_t _r = (call); if (_r != ncclSuccess) { \
  fprintf(stderr, "fak-nccl: %s:%d %s\n", __FILE__, __LINE__, ncclGetErrorString(_r)); \
  return (int)_r; } } while (0)
#endif

#ifndef CKR
#define CKR(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
  fprintf(stderr, "fak-nccl: %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
  return (int)_e + 1000; } } while (0)
#endif

/* ---- NCCL device collectives (#971, multi-GPU expert/tensor parallelism) ----------------
 *
 * The cross-DEVICE reduction seam the CollectiveBackend interface needs to be REAL: a true
 * NCCL all-reduce/all-gather/reduce-scatter over distinct GPUs, not a host-staged copy. This
 * first cut is SINGLE-PROCESS, MULTI-GPU (ncclCommInitAll over the visible devices) — exactly
 * the shape of the acceptance witness (a device tensor reduced across 2 GPUs matching cpu-ref),
 * and the in-process form the one-process fak serve drives. (Multi-PROCESS NCCL over a rank
 * file is the follow-on; this proves the device communicator works first.)
 *
 * Build adds NCCL to the link only under `-tags cuda,nccl` (fak-dev build-cuda legacy:
 * FAK_CUDA_NCCL=1). Plain `-tags cuda` stays single-device and does not require NCCL headers or
 * libnccl; the default pure-Go binary never sees any of this.
 *
 * fcuda_nccl_init(n): create one communicator per device 0..n-1 in a single process (the
 * canonical ncclCommInitAll single-process-multi-GPU setup). Returns 0 on success, an NCCL/
 * CUDA error code otherwise (and registers nothing — Caps().Collective stays false on the Go
 * side until this returns 0). Idempotent: a second call with the same n is a no-op success. */
int fcuda_nccl_init(int n);

/* fcuda_nccl_world(): the number of ranks (devices) the communicator was initialized over,
 * or 0 if fcuda_nccl_init has not succeeded. The Go side reads it to advertise world_size and
 * to validate that a collective's part count matches the communicator. */
int fcuda_nccl_world(void);

/* fcuda_nccl_allreduce_f32(dbufs, n, count): in-place NCCL all-reduce-SUM of `count` f32
 * elements, where dbufs[r] is the device pointer of rank r's buffer RESIDENT ON DEVICE r. All
 * n buffers must be the same length (count). On return every dbufs[r] holds the element-wise
 * sum across all ranks (the row-parallel partial-sum collective). Wrapped in ncclGroupStart/
 * End and fenced (cudaDeviceSynchronize per device) so the result is materialized on return.
 * Returns 0 on success, the NCCL/CUDA error code otherwise. */
int fcuda_nccl_allreduce_f32(void **dbufs, int n, int count);

/* fcuda_nccl_allgather_f32(dsend, drecv, n, sendcount): NCCL all-gather. dsend[r] (sendcount
 * f32 on device r) is gathered into drecv[r] (n*sendcount f32 on device r), rank-ordered
 * (drecv = send[0]||send[1]||...). Equal shard sizes only (the even-band column-parallel
 * gather). Returns 0 on success. */
int fcuda_nccl_allgather_f32(void **dsend, void **drecv, int n, int sendcount);

/* fcuda_nccl_reducescatter_f32(dsend, drecv, n, recvcount): NCCL reduce-scatter-SUM. dsend[r]
 * (n*recvcount f32 on device r) is reduced element-wise across ranks, then scattered so
 * drecv[r] (recvcount f32 on device r) holds rank r's 1/n band of the reduced vector — the
 * dual of all-gather (AllReduceSum == AllGather(ReduceScatter)). Returns 0 on success. */
int fcuda_nccl_reducescatter_f32(void **dsend, void **drecv, int n, int recvcount);

/* ---- Multi-process NCCL process group (ncclGetUniqueId/ncclCommInitRank) ---------------
 *
 * The multi-PROCESS follow-on the block above documents as deferred: one OS process holds
 * ONE GPU and joins a group of `world` such processes via an out-of-band-distributed unique
 * ID, instead of one process owning every device (ncclCommInitAll above). This is the shape
 * a sharded EP serve needs — N separate `fak serve --expert-parallel N` processes, one per
 * GPU — to swap its host DistComm reduce (internal/model/dist_collective.go) for a real
 * device-tensor reduce. Distinct globals from the ncclCommInitAll path above: the two
 * collectives are independent and must not share communicator state.
 *
 * Build/link gating is identical to the block above (`-tags cuda,nccl`, FAK_CUDA_NCCL=1). */

/* fcuda_nccl_pg_get_unique_id(out_id): fills out_id (caller-owned buffer, exactly
 * NCCL_UNIQUE_ID_BYTES==128 bytes) via ncclGetUniqueId. Called ONCE by the rank that will
 * bootstrap the group (rank 0); the resulting bytes are distributed to every other rank by
 * the caller (over DistComm.BroadcastFromRoot, an existing host TCP primitive — no new
 * transport needed for a 128-byte out-of-band payload). Returns 0 on success. */
int fcuda_nccl_pg_get_unique_id(void *out_id);

/* fcuda_nccl_pg_init(id, world, rank, device): cudaSetDevice(device), then
 * ncclCommInitRank(&g_pg_comm, world, id, rank) — every process in the group calls this with
 * the SAME id (from fcuda_nccl_pg_get_unique_id, distributed by the caller) and ITS OWN
 * rank/device. This call blocks until every rank in the group has called it (NCCL's
 * rendezvous). Returns 0 on success, an NCCL/CUDA error code otherwise; on failure the
 * process group is left uninitialized (a retry needs a fresh unique ID). */
int fcuda_nccl_pg_init(const void *id, int world, int rank, int device);

/* fcuda_nccl_pg_allreduce_f32(dbuf, count): in-place NCCL all-reduce-SUM of `count` f32
 * elements at dbuf, resident on THIS process's device, through g_pg_comm. Unlike
 * fcuda_nccl_allreduce_f32 above (one process, N device pointers, ncclGroupStart/End over
 * all of them), this process holds exactly one buffer on exactly one device — no group
 * bracket needed, mirroring the natural one-rank-per-process NCCL call shape. Returns 0 on
 * success, the NCCL/CUDA error code otherwise. Fails closed (returns non-zero, does not
 * silently no-op) if the process group has not been initialized. */
int fcuda_nccl_pg_allreduce_f32(void *dbuf, int count);

/* fcuda_nccl_pg_destroy(): ncclCommDestroy(g_pg_comm) and resets the process-group globals so
 * a later fcuda_nccl_pg_init can form a fresh group. Safe to call when no group is active
 * (no-op). Called on serve shutdown. */
void fcuda_nccl_pg_destroy(void);

/* Checked raw top-k+1 transport for the opt-in serial sampler. */
size_t fcuda_sampling_candidates_workspace_bytes(void);
int fcuda_sampling_candidates_capability(void);
/* Read and latch pending non-OOM allocation errors before owner release. */
int fcuda_sampling_candidates_allocation_status(void);
int fcuda_sampling_candidates(const uint32_t *row, int vocab, int k,
    void *workspace, uint32_t *retained, uint32_t *host_words);
int fcuda_sampling_candidates_release(void *owned);

/* inkling2_loop resident decode ops (cuda/inkling2_loop.cuh). All launch on g_stream and
 * return 0 or a cudaError_t; meta[0] carries the token position as int bits. */
int fcuda_ink2_zero(void *p, size_t bytes);
int fcuda_ink2_rms_rows(const float *x, const float *w, float *y, int rows, int n, float eps);
int fcuda_ink2_ctrl_pair(const float *cur, const float *msg, float *pair, int n);
int fcuda_ink2_mix(const float *const *states, int ns, const float *queries, int nq,
    const float *const *norms, float eps, float *out, int n);
int fcuda_ink2_q8_matvec(const int8_t *W, const float *Wscale, const float *x, const float *gate, void *q,
    int quantize, float *y, int out, int in, int block);
/* 1: bandwidth-shaped Q8_0 GEMV where it applies, 0: k_q8_gemm; returns the previous mode. */
int fcuda_ink2_q8_gemv_select(int mode);
int fcuda_ink2_gemv_f32(const float *W, const float *x, float *y, int rows, int cols);
/* ptrs: cur[4], msg[4], down[4], gain[4], forget[4] (first nj of each used). */
int fcuda_ink2_control(const float *const *ptrs, int nj, float *g, float *out, int n, int rank,
    const float *const *norms, float eps);
int fcuda_ink2_conv(const float *x, const float *w, const float *dyn, float *hist, float *out,
    const float *resid, int n, int heads, int kn, float norm);
int fcuda_ink2_combine_conv(const float *down, const float *wts, int k, const float *w, float *hist,
    float *out, const float *resid, int n, int kn, float norm);
int fcuda_ink2_qkv_post(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, float *kcache, float *vcache, const float *meta, int heads, int kvHeads,
    int headDim, int relLen, float qkClip, float relClip, float eps, int global, float alpha,
    float floorTok, int cap, const float *const *conv, float kNorm, float vNorm, int kn);
int fcuda_ink2_attend(const float *q, const float *r, const float *sinks, const float *relBias,
    const float *kcache, const float *vcache, double *scores, float *out, const float *meta,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale);
int fcuda_ink2_sigmoid_mul(float *x, const float *gate, int n);
int fcuda_ink2_relu2(float *x, int n);
int fcuda_ink2_route(const float *logits, const float *bias, int *ids, float *wts, int nexp, int k, float wscale);
int fcuda_ink2_expert_scale(float *y, const int *ids, const float *scale, int k, int rows);
int fcuda_ink2_situ(const float *gu, float *act, int k, int width, int actStride, double beta, double lb);
int fcuda_ink2_moe_combine(const float *down, const float *wts, float *out, int k, int n);
int fcuda_ink2_add(const float *a, const float *b, float *out, int n);
int fcuda_ink2_softcap_argmax(float *logits, int n, float cap, int *outIdx);
int fcuda_ink2_expert_gemv(int fmt, const uint8_t *W, const uint8_t *scales, const int *ids,
    const float *X, int xStride, float *Y, int k, int rows, int in, const float *escale, int situW,
    double beta, double lb);
int fcuda_ink2_expert_gemv_ptrs(int fmt, const uint8_t *W, const uint8_t *const *Wptrs,
    const uint8_t *scales, const int *ids, const float *X, int xStride, float *Y, int k,
    int rows, int in, const float *escale, int situW, double beta, double lb);
int fcuda_ink2_ptr_table_alloc(int nExperts, void **outDevPtrs);
void fcuda_ink2_ptr_table_free(void *devPtrs);
int fcuda_ink2_ptr_table_write(void *devPtrs, const void *const *hostPtrs, int nExperts);
int fcuda_ink2_copy_expert_async(void *dstSlotDevPtr, const void *srcHostPtr, size_t nbytes);
int fcuda_ink2_stream_sync(void);
int fcuda_ink2_nvfp4_gemv_select(int mode);
int fcuda_ink2_iq_gemv_select(int mode);
int fcuda_ink2_attend_split_select(int mode);
/* Sequence-batched variants: one launch per kernel for C sequences. st holds 15 element
 * strides in the order q, r, k, v, kdyn, vdyn, sinks, kc, vc, hist, scores (floats, even),
 * out, meta, x, resid; each sequence's operand sits stride*i past the given pointer.
 * kvHalf != 0: kcache/vcache hold __half elements and the kc/vc strides count halves. */
int fcuda_ink2_qkv_post_seq(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, float *kcache, float *vcache, const float *meta, int heads, int kvHeads,
    int headDim, int relLen, float qkClip, float relClip, float eps, int global, float alpha,
    float floorTok, int cap, const float *const *conv, float kNorm, float vNorm, int kn,
    int kvHalf, const long long *st, int C);
int fcuda_ink2_attend_seq(const float *q, const float *r, const float *sinks, const float *relBias,
    const float *kcache, const float *vcache, double *scores, float *out, const float *meta,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    int kvHalf, const long long *st, int C);
int fcuda_ink2_qkv_post_suffix_seq(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, float *sufKC, float *sufVC, const float *meta, int heads, int kvHeads,
    int headDim, int relLen, float qkClip, float relClip, float eps, int global, float alpha,
    float floorTok, int prefLen, int sufCap, const float *const *conv, float kNorm, float vNorm, int kn,
    int kvHalf, const long long *st, int C);
int fcuda_ink2_attend_cascade_seq(const float *q, const float *r, const float *sinks, const float *relBias,
    const float *prefKC, const float *prefVC, const float *sufKC, const float *sufVC, float *out,
    const float *meta, int heads, int kvHeads, int headDim, int relLen, int extent, int window, int prefLen,
    int prefCap, int sufCap, float scale, int kvHalf, const long long *st, int C);
/* OCP FP8 E4M3FN global KV cache ops: kcache/vcache hold uint8_t E4M3FN codes
 * [cap][kvHeads][headDim], kscale/vscale hold float32 per-(token, kvHead) scales
 * [cap][kvHeads], overflow (optional, may be NULL) is a 1-int device flag set via
 * atomicOr(1) on non-finite element or scale overflow. */
int fcuda_ink2_qkv_post_fp8(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, float *kscale, float *vscale, int *overflow,
    const float *meta, int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip,
    float eps, int global, float alpha, float floorTok, int cap, const float *const *conv,
    float kNorm, float vNorm, int kn);
int fcuda_ink2_attend_fp8(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const float *kscale, const float *vscale,
    double *scores, float *out, const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale);
int fcuda_ink2p_qkv_post_fp8(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, float *kscale, float *vscale, int *overflow,
    int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip, float eps, int global,
    float alpha, float floorTok, int cap, int pos0, int T);
int fcuda_ink2p_attend_v2_fp8(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const float *kscale, const float *vscale, float *out,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    int pos0, int T);
/* Block-16 NVFP4 global KV cache ops: kcache/vcache hold packed uint8_t E2M1 codes
 * [cap][kvHeads][headDim/2] (low nibble = even dim, high nibble = odd dim),
 * kscale/vscale hold uint8_t OCP E4M3FN per-16-element block scales
 * [cap][kvHeads][headDim/16], overflow (optional, may be NULL) is a 1-int device flag
 * set via atomicOr(1) on non-finite element or block scale overflow (amax16/6 > 448). */
int fcuda_ink2_qkv_post_nvfp4(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, uint8_t *kscale, uint8_t *vscale, int *overflow,
    const float *meta, int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip,
    float eps, int global, float alpha, float floorTok, int cap, const float *const *conv,
    float kNorm, float vNorm, int kn);
int fcuda_ink2_attend_nvfp4(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const uint8_t *kscale, const uint8_t *vscale,
    double *scores, float *out, const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale);
int fcuda_ink2p_qkv_post_nvfp4(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, uint8_t *kscale, uint8_t *vscale, int *overflow,
    int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip, float eps, int global,
    float alpha, float floorTok, int cap, int pos0, int T);
int fcuda_ink2p_attend_v2_nvfp4(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const uint8_t *kscale, const uint8_t *vscale, float *out,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    int pos0, int T);
/* Device-position verify variants for F16, FP8, and NVFP4 global KV caches (CUDA-graph-capturable). */
int fcuda_ink2p_qkv_post_h_dev(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, void *kcache, void *vcache, int heads, int kvHeads, int headDim, int relLen,
    float qkClip, float relClip, float eps, int global, float alpha, float floorTok, int cap,
    const int *posDev, int T);
int fcuda_ink2p_attend_v2_h_dev(const float *q, const float *r, const float *sinks, const float *relBias,
    const void *kcache, const void *vcache, float *out, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale, const int *posDev, int T);
int fcuda_ink2p_qkv_post_fp8_dev(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, float *kscale, float *vscale, int *overflow,
    int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip, float eps, int global,
    float alpha, float floorTok, int cap, const int *posDev, int T);
int fcuda_ink2p_attend_v2_fp8_dev(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const float *kscale, const float *vscale, float *out,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    const int *posDev, int T);
int fcuda_ink2p_qkv_post_nvfp4_dev(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, uint8_t *kscale, uint8_t *vscale, int *overflow,
    int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip, float eps, int global,
    float alpha, float floorTok, int cap, const int *posDev, int T);
int fcuda_ink2p_attend_v2_nvfp4_dev(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const uint8_t *kscale, const uint8_t *vscale, float *out,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    const int *posDev, int T);
/* Asymmetric global KV cache ops (K = block-16 FP8 E4M3FN with uint8_t E4M3FN block scales,
 * V = block-16 NVFP4 E2M1 with uint8_t E4M3FN block scales). */
int fcuda_ink2_qkv_post_asym(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, uint8_t *kscale, uint8_t *vscale, int *overflow,
    const float *meta, int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip,
    float eps, int global, float alpha, float floorTok, int cap, const float *const *conv,
    float kNorm, float vNorm, int kn);
int fcuda_ink2_attend_asym(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const uint8_t *kscale, const uint8_t *vscale,
    double *scores, float *out, const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale);
int fcuda_ink2p_qkv_post_asym(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, uint8_t *kscale, uint8_t *vscale, int *overflow,
    int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip, float eps, int global,
    float alpha, float floorTok, int cap, int pos0, int T);
int fcuda_ink2p_attend_v2_asym(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const uint8_t *kscale, const uint8_t *vscale, float *out,
    int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
    int pos0, int T);
int fcuda_ink2_conv_seq(const float *x, const float *w, float *hist, float *out, const float *resid,
    int n, int kn, float norm, const long long *st, int C);
int fcuda_ink2_softcap_argmax_seq(float *logits, int n, long long ld, float cap, int *outIdx, int C);
int fcuda_ink2_attend_exact_select(int mode);
int fcuda_ink2_graph_begin(void);
int fcuda_ink2_graph_end(void);
int fcuda_ink2_graph_launch(void);
void fcuda_ink2_graph_reset(void);

/* Per-session non-blocking stream, cuBLAS handle, and stream-ordered pool (#13986).
 * Each session is independent of g_stream/g_blas and never requires cudaMu across sync. */
typedef struct fcuda_session fcuda_session_t;
int fcuda_session_create(fcuda_session_t **out, int tf32);
void fcuda_session_destroy(fcuda_session_t *s);
void fcuda_session_set_tf32(fcuda_session_t *s, int on);
int fcuda_session_sync(fcuda_session_t *s);
void *fcuda_session_malloc(fcuda_session_t *s, size_t bytes);
void fcuda_session_free(fcuda_session_t *s, void *d);
size_t fcuda_session_live_allocations(fcuda_session_t *s);
int fcuda_session_h2d_async(fcuda_session_t *s, void *d, const void *h, size_t bytes);
int fcuda_session_d2h_async(fcuda_session_t *s, void *h, const void *d, size_t bytes);
int fcuda_session_d2d_async(fcuda_session_t *s, void *dst, const void *src, size_t bytes);
int fcuda_session_matmul_f32(fcuda_session_t *s, const float *dW, const float *dX, float *dY, int out, int in, int P);
int fcuda_session_matmul_f16(fcuda_session_t *s, const void *dWhalf, const float *dX, float *dY, int out, int in, int P, int colMajor);
int fcuda_session_q8_matmul_f32(fcuda_session_t *s, const int8_t *dW, const float *dScales, const float *dX, float *dY, int out, int in, int P, int block);
int fcuda_session_q4k_matmul_f32(fcuda_session_t *s, const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
void fcuda_session_rmsnorm_f32(fcuda_session_t *s, const float *dX, const float *dW, float *dY, int rows, int n, float eps);
void fcuda_session_rope_f32(fcuda_session_t *s, float *dX, int pos, int nHeads, int headDim, double theta);
void fcuda_session_swiglu_f32(fcuda_session_t *s, const float *dG, const float *dU, float *dY, int n);
void fcuda_session_add_f32(fcuda_session_t *s, float *dDst, const float *dSrc, int n);
void fcuda_session_add_bias_f32(fcuda_session_t *s, float *dDst, const float *dBias, int rows, int width);
void fcuda_session_flash_attention_f32(fcuda_session_t *s, const float *dQ, const float *dK, const float *dV, float *dOut,
                                       int nPos, int maxPos, int nH, int nKV, int hd, float scale);
void fcuda_session_kv_write(fcuda_session_t *s, float *dstBase, const float *src, int offset, int n);
int fcuda_session_argmax_f32(fcuda_session_t *s, const float *dLogits, int n);

int fcuda_vmm_available(void);
size_t fcuda_vmm_granularity(void);
int fcuda_vmm_slab_create(size_t bytes, void **base_ptr, int *export_fd);
int fcuda_vmm_slab_import(int export_fd, size_t bytes, void **base_ptr);
int fcuda_vmm_slab_release(void *base_ptr, size_t bytes);
int fcuda_vmm_h2d_copy(void *dst_device, const void *src_host, size_t bytes);
int fcuda_slab_pinned_alloc(size_t bytes, void **host_ptr);
void fcuda_slab_pinned_free(void *host_ptr);
int fcuda_slab_h2d_multistream(void *dst_slab, const void *pinned_host_slab, size_t bytes, int num_streams);

/* Hot-swappable PTX kernel slots (CUDA runtime library API, CUDA 12+). load: 0 ok,
 * 2 unsupported toolkit, else 1000+cudaError_t. argmax returns the index or < 0. */
int fcuda_kslot_supported(void);
int fcuda_kslot_load(const void *image, const char *entry, void **out_lib, void **out_kern);
int fcuda_kslot_unload(void *lib);
int fcuda_kslot_argmax_f32(void *kern, const float *d_logits, int n);

enum {
  FCUDA_HR_RMSNORM = 0,
  FCUDA_HR_SWIGLU = 1,
  FCUDA_HR_ADD = 2,
  FCUDA_HR_ARGMAX = 3,
  FCUDA_HR_Q4K_GEMV = 4,
  FCUDA_HR_Q8_0_GEMV = 5,
  FCUDA_HR_ROPE = 6,
  FCUDA_HR_FLASH_ATTENTION = 7,
  FCUDA_HR_GDN_DECODE = 8,
  FCUDA_HR_ROUTED_EXPERT_GEMV = 9,
  FCUDA_HR_QKNORM_ROPE_CACHE = 10,
  FCUDA_HR_PLE_HASH = 11,
  FCUDA_HR_Q4K_MMVQ = 12,
  FCUDA_HR_Q6K_LM_HEAD = 13,
  FCUDA_HR_GDN_SSM_DECODE = 14,
  FCUDA_HR_Q4K_MMQ_PREFILL = 15,
  FCUDA_HR_CASCADE_ATTEND = 16,
  FCUDA_HR_Q8_0_MMQ_PREFILL = 17,
  FCUDA_HR_INKLING2_IQ_EXPERT_GEMV = 18,
  FCUDA_HR_INKLING2_ATTEND_DECODE = 19,
  FCUDA_HR_SLOT_COUNT = 20
};
uint32_t fcuda_hotreload_active_mask(void);
uint64_t fcuda_hotreload_graph_generation(void);
uint64_t fcuda_hotreload_slot_generation(int slot);
int fcuda_hotreload_available(void);
int fcuda_hotreload_load_ptx(int slot, const void *image, size_t image_bytes, const char *symbol,
                             int block_dim, int shared_mem_bytes, char *err_buf, int err_cap);
int fcuda_hotreload_bind_slot(int slot, void *mod, void *fn, int block_dim, int shared_mem_bytes);
int fcuda_hotreload_unload(int slot);
uint64_t fcuda_hotreload_launches(int slot);
void fcuda_hotreload_reset_launches(int slot);
int fcuda_hotreload_active(int slot);
int fcuda_hotreload_try_ple_hash(
    const int64_t *input_ids, const int64_t *ngram_context,
    const int32_t *cu_seqlens, const int64_t *multipliers,
    const int64_t *vocab_sizes, const int64_t *offsets, int64_t *rows,
    int tokens, int requests, int context_len, int ngram_size,
    int heads_per_ngram, int num_heads, int64_t boundary_token);
int fak_qwen35_vllm_qk_f32(
    const float *Q, const float *K, const float *V,
    const float *QW, const float *KW, float *QOut,
    float *KRawCache, float *KCache, float *VCache,
    int row, int position, int nq, int nk, int hd, int rotary,
    float eps, double theta);
int fcuda_nvrtc_init(void);
int fcuda_nvrtc_compile(const char *src, const char *arch_opt, char **out_ptx, size_t *out_ptx_len, char **out_log);
void fcuda_nvrtc_free(void *p);
int fcuda_ink2_stage_h2d_async(void *dst, const void *src, size_t nbytes);
void fcuda_ink2_stage_stats(uint64_t *copies, uint64_t *handoffs);

#ifdef __cplusplus
}
#endif
#endif
