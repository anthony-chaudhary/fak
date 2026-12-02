// v41_prefill_stage.cuh - double-buffered staged upload of host-resident routed-expert weights for
// the DS4.1 batched prefill panel (ticket ds41-prefill-gemm-20261202, step 3).
//
// A routed expert that is not resident in VRAM is packed by the caller into one blob per layer per
// ubatch: the raw IQ super-block bytes of every used expert's gate, up and down projections, back
// to back. The blob is copied pageable -> pinned staging on the host, then cudaMemcpyAsync'd on a
// dedicated non-blocking copy stream into one of FCUDA_V41_STAGE_SLOTS device slots. The compute
// stream (g_stream) waits on the slot's ready event before the panel GEMMs read it, and the slot is
// released by recording a release event on g_stream AFTER the last consumer was enqueued. The copy
// stream waits on that release event before the next upload into the same slot, so an upload for
// layer L+1 can be issued while layer L computes on the other slot.
//
// Slot states: FREE -> ISSUED (upload enqueued) -> IN_USE (compute waited on ready) -> FREE (released).
// Every transition is host-side bookkeeping under cudaMu; refusals return nonzero and launch nothing
// except the documented case where a copy was already enqueued (then the copy is drained first).
//
// Tickets are (slot, generation). Each successful upload bumps the slot's generation and returns it;
// compute_wait, the staged GEMM and release all refuse a generation that is not the slot's current
// one. A stale ticket therefore cannot read or release a slot that has been re-uploaded for another
// layer, even though the slot index is the same.
//
// Reserve is all-or-nothing: every allocation is made into the globals, and on any failure
// fcuda_v41_stage_rollback frees whatever was allocated and leaves the ring unreserved, so a retry
// starts clean. A reserved ring is reported as reserved only when every slot and the fp16 scratch
// are present.
//
// The fp16 dequant scratch is reserved once with the slots, so the staged GEMM never calls
// fcuda_malloc/fcuda_free per projection. cudaFree synchronizes the device and would serialize the
// copy stream, which is why the per-call scratch of fcuda_v41_prefill_gemm_panel is not used here.
//
// Included after v41_prefill_dequant.cuh in the canonical TU (cuda_kernels.cu), so the dequant
// kernel, fcuda_matmul_f16_status, g_stream and fcuda_malloc/fcuda_free are already defined.
//
// Return codes: 0 success; 1 refused (not reserved, bad slot/size, stale generation, slot busy, wrong
// state); 2 allocation failure at reserve; 1000 + cudaError_t for a CUDA failure; for the staged GEMM,
// 3 + dequant launch code, or 100 + cublasStatus_t when the HGEMM failed (Y not written).

#ifndef FAK_V41_PREFILL_STAGE_CUH
#define FAK_V41_PREFILL_STAGE_CUH

#define FCUDA_V41_STAGE_SLOTS 2
#define FCUDA_V41_STAGE_FREE 0
#define FCUDA_V41_STAGE_ISSUED 1
#define FCUDA_V41_STAGE_IN_USE 2

struct fcuda_v41_stage_slot {
  unsigned char *dev = nullptr;     // device staging, cap bytes, reserved once
  unsigned char *host = nullptr;    // pinned host staging, cap bytes, reserved once
  size_t cap = 0;
  size_t used = 0;                  // bytes of the current upload
  unsigned long long gen = 0;       // generation of the current/last upload; bumped per successful upload
  int state = FCUDA_V41_STAGE_FREE;
  bool released_set = false;        // released holds a g_stream position for the previous consumer
  bool timing_pending = false;      // start/ready recorded for the current upload, not yet timed
  cudaEvent_t released = nullptr;   // g_stream position after the last consumer
  cudaEvent_t start = nullptr;      // copy stream position at issue (device timing)
  cudaEvent_t ready = nullptr;      // copy stream position after the H2D
};

static cudaStream_t g_v41_stage_copy = nullptr;   // non-null exactly when the ring is reserved
static fcuda_v41_stage_slot g_v41_stage_slots[FCUDA_V41_STAGE_SLOTS];
static unsigned char *g_v41_stage_fp16 = nullptr; // fp16 dequant scratch, reserved once
static size_t g_v41_stage_fp16_cap = 0;
static int g_v41_stage_next = 0;                  // round-robin slot cursor
static unsigned long long g_v41_stage_uploads = 0, g_v41_stage_bytes = 0;
static double g_v41_stage_device_ms = 0.0;         // summed copy-stream H2D time, flushed lazily

static int fcuda_v41_stage_status(cudaError_t e, const char *what) {
  if (e == cudaSuccess) return 0;
  cudaGetLastError();
  fprintf(stderr, "fak-cuda: v41 prefill stage %s: %s\n", what, cudaGetErrorString(e));
  return 1000 + (int)e;
}

// fcuda_v41_stage_rollback: free every resource the reserve may have created and reset the ring to
// the unreserved state. Only called from reserve, before any upload, so no copy is in flight.
static void fcuda_v41_stage_rollback(void) {
  for (int i = 0; i < FCUDA_V41_STAGE_SLOTS; i++) {
    fcuda_v41_stage_slot &s = g_v41_stage_slots[i];
    if (s.dev) fcuda_free(s.dev);
    if (s.host) cudaFreeHost(s.host);
    if (s.released) cudaEventDestroy(s.released);
    if (s.start) cudaEventDestroy(s.start);
    if (s.ready) cudaEventDestroy(s.ready);
    s = fcuda_v41_stage_slot();
  }
  if (g_v41_stage_fp16) fcuda_free(g_v41_stage_fp16);
  g_v41_stage_fp16 = nullptr;
  g_v41_stage_fp16_cap = 0;
  if (g_v41_stage_copy) cudaStreamDestroy(g_v41_stage_copy);
  g_v41_stage_copy = nullptr;
  g_v41_stage_next = 0;
}

// fcuda_v41_stage_reserve: allocate the slots (slot_bytes each, device and pinned host) and the
// fp16 scratch (fp16_bytes) once, all or nothing. A later call with a request that fits the existing
// reservation is a no-op returning 0; a request that exceeds it returns 1 and changes nothing. A
// failed reserve rolls back and returns nonzero, so a retry is a fresh attempt. Call it from the host
// with the largest layer's used-expert bytes and the largest out*in*2 projection size.
extern "C" int fcuda_v41_stage_reserve(size_t slot_bytes, size_t fp16_bytes) {
  if (slot_bytes == 0 || fp16_bytes == 0) return 1;
  if (g_v41_stage_copy) {
    for (int i = 0; i < FCUDA_V41_STAGE_SLOTS; i++) {
      const fcuda_v41_stage_slot &s = g_v41_stage_slots[i];
      if (!s.dev || !s.host || s.cap < slot_bytes) return 1;
    }
    return (g_v41_stage_fp16 && fp16_bytes <= g_v41_stage_fp16_cap) ? 0 : 1;
  }
  if (g_capture_open) return 1;
  int st = fcuda_v41_stage_status(cudaStreamCreateWithFlags(&g_v41_stage_copy, cudaStreamNonBlocking), "copy stream");
  if (st) { fcuda_v41_stage_rollback(); return st; }
  for (int i = 0; i < FCUDA_V41_STAGE_SLOTS; i++) {
    fcuda_v41_stage_slot &s = g_v41_stage_slots[i];
    s.dev = (unsigned char *)fcuda_malloc(slot_bytes);
    if (!s.dev) { fcuda_v41_stage_rollback(); return 2; }
    if (cudaHostAlloc((void **)&s.host, slot_bytes, cudaHostAllocPortable) != cudaSuccess) {
      cudaGetLastError();
      s.host = nullptr;
      fcuda_v41_stage_rollback();
      return 2;
    }
    s.cap = slot_bytes;
    st = fcuda_v41_stage_status(cudaEventCreateWithFlags(&s.released, cudaEventDisableTiming), "released event");
    if (st) { fcuda_v41_stage_rollback(); return st; }
    st = fcuda_v41_stage_status(cudaEventCreate(&s.start), "start event");
    if (st) { fcuda_v41_stage_rollback(); return st; }
    st = fcuda_v41_stage_status(cudaEventCreate(&s.ready), "ready event");
    if (st) { fcuda_v41_stage_rollback(); return st; }
  }
  g_v41_stage_fp16 = (unsigned char *)fcuda_malloc(fp16_bytes);
  if (!g_v41_stage_fp16) { fcuda_v41_stage_rollback(); return 2; }
  g_v41_stage_fp16_cap = fp16_bytes;
  return 0;
}

// fcuda_v41_stage_upload: issue an async H2D of n bytes from host into the next free slot. The
// slot index is written to *slot and the new generation to *gen; a ticket is the (slot, gen) pair.
// Returns 0 issued, 1 refused (no free slot, not reserved, n exceeds the slot, or capture open;
// nothing enqueued), else an error code.
extern "C" int fcuda_v41_stage_upload(const void *h, size_t n, int *slot, unsigned long long *gen) {
  if (!slot || !gen) return 1;
  *slot = -1;
  *gen = 0;
  if (!g_v41_stage_copy || !h || n == 0 || n > g_v41_stage_slots[0].cap || g_capture_open) return 1;
  if (g_cuda_cleanup_status != 0) return 1000 + g_cuda_cleanup_status;
  int pick = -1;
  for (int k = 0; k < FCUDA_V41_STAGE_SLOTS && pick < 0; k++) {
    const int i = (g_v41_stage_next + k) % FCUDA_V41_STAGE_SLOTS;
    if (g_v41_stage_slots[i].state == FCUDA_V41_STAGE_FREE) pick = i;
  }
  if (pick < 0) return 1;
  fcuda_v41_stage_slot &s = g_v41_stage_slots[pick];
  // The pinned staging buffer may still be read by an earlier DMA of this slot. Wait on that DMA
  // (ready) before the host overwrites it; a freshly reserved slot has nothing in flight.
  if (s.timing_pending || s.used) {
    const int w = fcuda_v41_stage_status(cudaEventSynchronize(s.ready), "host staging wait");
    if (w) return w;
  }
  memcpy(s.host, h, n);
  int st = fcuda_v41_stage_status(cudaEventRecord(s.start, g_v41_stage_copy), "start record");
  if (!st && s.released_set) {
    // The copy must not overwrite the slot before the previous consumer's kernels finished.
    st = fcuda_v41_stage_status(cudaStreamWaitEvent(g_v41_stage_copy, s.released, 0), "release wait");
  }
  bool copy_attempted = false;
  if (!st) {
    // An error from cudaMemcpyAsync does not prove that no DMA was queued, so drain on failure.
    copy_attempted = true;
    cudaError_t mc = cudaSuccess;
    FCUDA_TS("h2d_upload", dim3(0, 0), mc = cudaMemcpyAsync(s.dev, s.host, n, cudaMemcpyHostToDevice, g_v41_stage_copy));
    st = fcuda_v41_stage_status(mc, "h2d");
  }
  if (!st) st = fcuda_v41_stage_status(cudaEventRecord(s.ready, g_v41_stage_copy), "ready record");
  if (st) {
    if (copy_attempted) cudaStreamSynchronize(g_v41_stage_copy);
    return st;
  }
  s.used = n;
  s.gen++;
  s.state = FCUDA_V41_STAGE_ISSUED;
  s.timing_pending = true;
  g_v41_stage_uploads++;
  g_v41_stage_bytes += n;
  g_v41_stage_next = (pick + 1) % FCUDA_V41_STAGE_SLOTS;
  *slot = pick;
  *gen = s.gen;
  return 0;
}

// fcuda_v41_stage_current: 1 when (slot, gen) names the slot's current upload and the slot is not
// FREE, else 0. Every entry point below refuses a ticket for which this is 0.
static int fcuda_v41_stage_current(int slot, unsigned long long gen) {
  if (slot < 0 || slot >= FCUDA_V41_STAGE_SLOTS) return 0;
  const fcuda_v41_stage_slot &s = g_v41_stage_slots[slot];
  return s.gen == gen && s.state != FCUDA_V41_STAGE_FREE;
}

// fcuda_v41_stage_compute_wait: make g_stream wait on the ticket's ready event. Idempotent for a
// ticket already IN_USE. Refused (1) for a stale generation, a FREE slot, or an unknown slot.
extern "C" int fcuda_v41_stage_compute_wait(int slot, unsigned long long gen) {
  if (!fcuda_v41_stage_current(slot, gen)) return 1;
  fcuda_v41_stage_slot &s = g_v41_stage_slots[slot];
  if (s.state == FCUDA_V41_STAGE_IN_USE) return 0;
  if (s.state != FCUDA_V41_STAGE_ISSUED) return 1;
  const int st = fcuda_v41_stage_status(cudaStreamWaitEvent(g_stream, s.ready, 0), "compute wait");
  if (st) return st;
  s.state = FCUDA_V41_STAGE_IN_USE;
  return 0;
}

// fcuda_v41_stage_release: record the g_stream position after the ticket's consumers so the copy
// stream may reuse the slot. Call once all GEMMs reading the slot have been enqueued on g_stream.
// A stale generation or a slot that is not IN_USE is refused and changes nothing.
extern "C" int fcuda_v41_stage_release(int slot, unsigned long long gen) {
  if (!fcuda_v41_stage_current(slot, gen)) return 1;
  fcuda_v41_stage_slot &s = g_v41_stage_slots[slot];
  if (s.state != FCUDA_V41_STAGE_IN_USE) return 1;
  const int st = fcuda_v41_stage_status(cudaEventRecord(s.released, g_stream), "release record");
  if (st) return st;
  s.released_set = true;
  s.state = FCUDA_V41_STAGE_FREE;
  return 0;
}

// fcuda_v41_stage_dev: device base pointer of a reserved slot, or NULL.
extern "C" void *fcuda_v41_stage_dev(int slot) {
  if (slot < 0 || slot >= FCUDA_V41_STAGE_SLOTS || !g_v41_stage_copy) return nullptr;
  return g_v41_stage_slots[slot].dev;
}

// fcuda_v41_stage_flush_timing: fold the device H2D time of every upload whose ready event has
// completed into the running total. Never blocks: an upload still in flight is kept pending.
extern "C" void fcuda_v41_stage_flush_timing(void) {
  for (int i = 0; i < FCUDA_V41_STAGE_SLOTS; i++) {
    fcuda_v41_stage_slot &s = g_v41_stage_slots[i];
    if (!s.timing_pending) continue;
    if (cudaEventQuery(s.ready) != cudaSuccess) continue;
    float ms = 0.f;
    if (cudaEventElapsedTime(&ms, s.start, s.ready) == cudaSuccess) g_v41_stage_device_ms += (double)ms;
    s.timing_pending = false;
  }
}

extern "C" void fcuda_v41_stage_counters(unsigned long long *uploads, unsigned long long *bytes, double *device_ms) {
  if (uploads) *uploads = g_v41_stage_uploads;
  if (bytes) *bytes = g_v41_stage_bytes;
  if (device_ms) *device_ms = g_v41_stage_device_ms;
}

// fcuda_v41_prefill_gemm_panel_staged: fcuda_v41_prefill_gemm_panel for a weight staged in the ticket's
// slot at byte offset off, using the reserved fp16 scratch. Y[P,out] = X[P,in] @ W[out,in]^T. The ticket
// must be IN_USE (compute_wait done) and current. Returns 0 success, 1 refused, 2 scratch too small,
// 3 + dequant error, 100 + cublasStatus_t when the HGEMM failed (Y not written).
extern "C" int fcuda_v41_prefill_gemm_panel_staged(int slot, unsigned long long gen, size_t off, int fmt,
                                                   const float *dX, float *dY, int out, int in, int P) {
  if (!fcuda_v41_stage_current(slot, gen) || !dX || !dY || out <= 0 || in <= 0 || P <= 0 ||
      in % 256 != 0 || fmt < 0 || fmt > 2) return 1;
  fcuda_v41_stage_slot &s = g_v41_stage_slots[slot];
  if (s.state != FCUDA_V41_STAGE_IN_USE) return 1;
  const size_t wbytes = (size_t)out * (size_t)(in / 256) * (fmt == 0 ? 66 : fmt == 1 ? 74 : 56);
  if (off > s.used || wbytes > s.used - off) return 1;
  const size_t yb = (size_t)out * (size_t)in * sizeof(__half);
  if (!g_v41_stage_fp16 || yb > g_v41_stage_fp16_cap) return 2;
  const int rc = fcuda_v41_prefill_dequant_fp16(fmt, s.dev + off, (unsigned short *)g_v41_stage_fp16, out, in);
  if (rc != 0) return 3 + rc;
  const int gs = fcuda_matmul_f16_status(g_v41_stage_fp16, dX, dY, out, in, P, 0);
  return gs == 0 ? 0 : 100 + gs;
}

#endif  // FAK_V41_PREFILL_STAGE_CUH
