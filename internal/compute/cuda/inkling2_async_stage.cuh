#ifndef FAK_CUDA_INKLING2_ASYNC_STAGE_CUH
#define FAK_CUDA_INKLING2_ASYNC_STAGE_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define INK2_STAGE_RING_SLOTS 4
#define INK2_STAGE_RING_CHUNK (4u << 20)

static cudaStream_t g_ink2_stage_stream = nullptr;
static cudaEvent_t g_ink2_stage_evts[INK2_STAGE_RING_SLOTS] = {};
static cudaEvent_t g_ink2_fence_evt = nullptr;
static void *g_ink2_stage_hosts[INK2_STAGE_RING_SLOTS] = {};
static size_t g_ink2_stage_caps[INK2_STAGE_RING_SLOTS] = {};
static int g_ink2_stage_slot = 0;
static int g_ink2_stage_ring_mode = -1;
static uint64_t g_ink2_stage_copies = 0;
static uint64_t g_ink2_stage_handoffs = 0;

static bool fcuda_ink2_stage_ring_enabled(void) {
  if (g_ink2_stage_ring_mode < 0) {
    const char *v = getenv("FAK_INKLING2_STAGE_RING");
    g_ink2_stage_ring_mode = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_stage_ring_mode == 1;
}

static int fcuda_ink2_stage_init(void) {
  if (!g_ink2_stage_stream) {
    cudaError_t e = cudaStreamCreateWithFlags(&g_ink2_stage_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return (int)e;
  }
  for (int i = 0; i < INK2_STAGE_RING_SLOTS; ++i) {
    if (!g_ink2_stage_evts[i]) {
      cudaError_t e = cudaEventCreateWithFlags(&g_ink2_stage_evts[i], cudaEventDisableTiming);
      if (e != cudaSuccess) return (int)e;
    }
  }
  if (!g_ink2_fence_evt) {
    cudaError_t e = cudaEventCreateWithFlags(&g_ink2_fence_evt, cudaEventDisableTiming);
    if (e != cudaSuccess) return (int)e;
  }
  return 0;
}

static cudaError_t fcuda_ink2_stage_fence_stream(cudaStream_t stream) {
  if (fcuda_ink2_stage_init() != 0) return cudaStreamSynchronize(stream);
  cudaError_t e = cudaEventRecord(g_ink2_fence_evt, stream);
  if (e != cudaSuccess) return e;
  return cudaEventSynchronize(g_ink2_fence_evt);
}

static int fcuda_ink2_stage_ensure_slot(int slot, size_t need) {
  if (need <= g_ink2_stage_caps[slot]) {
    if (cudaEventQuery(g_ink2_stage_evts[slot]) == cudaErrorNotReady) {
      cudaError_t we = cudaEventSynchronize(g_ink2_stage_evts[slot]);
      if (we != cudaSuccess) return (int)we;
    }
    return 0;
  }
  if (g_ink2_stage_hosts[slot]) {
    cudaError_t se = cudaEventSynchronize(g_ink2_stage_evts[slot]);
    if (se != cudaSuccess) return (int)se;
    cudaFreeHost(g_ink2_stage_hosts[slot]);
    g_ink2_stage_hosts[slot] = nullptr;
    g_ink2_stage_caps[slot] = 0;
  }
  size_t want = (need + 4095) & ~(size_t)4095;
  cudaError_t ae = cudaHostAlloc(&g_ink2_stage_hosts[slot], want, cudaHostAllocPortable);
  if (ae != cudaSuccess) return (int)ae;
  g_ink2_stage_caps[slot] = want;
  return 0;
}

extern "C" int fcuda_ink2_stage_h2d_async(void *dst, const void *src, size_t nbytes) {
  if (!dst || !src || nbytes == 0) return (int)cudaErrorInvalidValue;
  if (g_capture_open) return (int)cudaErrorStreamCaptureUnsupported;
  bool srcPinned = false;
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, src) == cudaSuccess) {
    if (attr.type == cudaMemoryTypeDevice) return (int)cudaErrorInvalidHostPointer;
    if (attr.type == cudaMemoryTypeHost) srcPinned = true;
  } else {
    (void)cudaGetLastError();
  }
  int rc = fcuda_ink2_stage_init();
  if (rc != 0) return rc;
  if (srcPinned && fcuda_ink2_stage_ring_enabled()) {
    int slot = g_ink2_stage_slot;
    g_ink2_stage_slot = (g_ink2_stage_slot + 1) % INK2_STAGE_RING_SLOTS;
    fcuda_ts_untimed_transfer();
    cudaError_t e = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, g_ink2_stage_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaEventRecord(g_ink2_stage_evts[slot], g_ink2_stage_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaStreamWaitEvent(g_stream, g_ink2_stage_evts[slot], 0);
    if (e != cudaSuccess) return (int)e;
    g_ink2_stage_copies++;
    g_ink2_stage_handoffs++;
    return 0;
  }
  if (!fcuda_ink2_stage_ring_enabled()) {
    int err = fcuda_ink2_stage_ensure_slot(0, nbytes);
    if (err != 0) return err;
    memcpy(g_ink2_stage_hosts[0], src, nbytes);
    fcuda_ts_untimed_transfer();
    cudaError_t e = cudaMemcpyAsync(dst, g_ink2_stage_hosts[0], nbytes, cudaMemcpyHostToDevice, g_ink2_stage_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaEventRecord(g_ink2_stage_evts[0], g_ink2_stage_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaStreamWaitEvent(g_stream, g_ink2_stage_evts[0], 0);
    if (e != cudaSuccess) return (int)e;
    g_ink2_stage_copies++;
    g_ink2_stage_handoffs++;
    return 0;
  }
  int lastSlot = 0;
  for (size_t off = 0; off < nbytes; off += INK2_STAGE_RING_CHUNK) {
    size_t cur = nbytes - off;
    if (cur > INK2_STAGE_RING_CHUNK) cur = INK2_STAGE_RING_CHUNK;
    int slot = g_ink2_stage_slot;
    g_ink2_stage_slot = (g_ink2_stage_slot + 1) % INK2_STAGE_RING_SLOTS;
    int err = fcuda_ink2_stage_ensure_slot(slot, cur);
    if (err != 0) return err;
    memcpy(g_ink2_stage_hosts[slot], (const uint8_t *)src + off, cur);
    fcuda_ts_untimed_transfer();
    cudaError_t e = cudaMemcpyAsync((uint8_t *)dst + off, g_ink2_stage_hosts[slot], cur, cudaMemcpyHostToDevice, g_ink2_stage_stream);
    if (e != cudaSuccess) return (int)e;
    e = cudaEventRecord(g_ink2_stage_evts[slot], g_ink2_stage_stream);
    if (e != cudaSuccess) return (int)e;
    lastSlot = slot;
  }
  cudaError_t we = cudaStreamWaitEvent(g_stream, g_ink2_stage_evts[lastSlot], 0);
  if (we != cudaSuccess) return (int)we;
  g_ink2_stage_copies++;
  g_ink2_stage_handoffs++;
  return 0;
}

extern "C" void fcuda_ink2_stage_stats(uint64_t *copies, uint64_t *handoffs) {
  if (copies) *copies = g_ink2_stage_copies;
  if (handoffs) *handoffs = g_ink2_stage_handoffs;
}

#endif
