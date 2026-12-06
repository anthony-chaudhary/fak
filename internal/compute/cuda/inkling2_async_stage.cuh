#ifndef FAK_CUDA_INKLING2_ASYNC_STAGE_CUH
#define FAK_CUDA_INKLING2_ASYNC_STAGE_CUH

#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

static cudaStream_t g_ink2_stage_stream = nullptr;
static cudaEvent_t g_ink2_stage_evt = nullptr;
static cudaEvent_t g_ink2_fence_evt = nullptr;
static void *g_ink2_stage_host = nullptr;
static size_t g_ink2_stage_cap = 0;
static uint64_t g_ink2_stage_copies = 0;
static uint64_t g_ink2_stage_handoffs = 0;

static int fcuda_ink2_stage_init(void) {
  if (!g_ink2_stage_stream) {
    cudaError_t e = cudaStreamCreateWithFlags(&g_ink2_stage_stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) return (int)e;
  }
  if (!g_ink2_stage_evt) {
    cudaError_t e = cudaEventCreateWithFlags(&g_ink2_stage_evt, cudaEventDisableTiming);
    if (e != cudaSuccess) return (int)e;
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

extern "C" int fcuda_ink2_stage_h2d_async(void *dst, const void *src, size_t nbytes) {
  if (!dst || !src || nbytes == 0) return (int)cudaErrorInvalidValue;
  if (g_capture_open) return (int)cudaErrorStreamCaptureUnsupported;
  cudaPointerAttributes attr;
  if (cudaPointerGetAttributes(&attr, src) == cudaSuccess) {
    if (attr.type == cudaMemoryTypeDevice) return (int)cudaErrorInvalidHostPointer;
  } else {
    (void)cudaGetLastError();
  }
  int rc = fcuda_ink2_stage_init();
  if (rc != 0) return rc;
  if (nbytes > g_ink2_stage_cap) {
    if (g_ink2_stage_host) {
      cudaError_t se = cudaEventSynchronize(g_ink2_stage_evt);
      if (se != cudaSuccess) return (int)se;
      cudaFreeHost(g_ink2_stage_host);
      g_ink2_stage_host = nullptr;
      g_ink2_stage_cap = 0;
    }
    size_t want = (nbytes + 4095) & ~(size_t)4095;
    cudaError_t ae = cudaHostAlloc(&g_ink2_stage_host, want, cudaHostAllocPortable);
    if (ae != cudaSuccess) return (int)ae;
    g_ink2_stage_cap = want;
  } else {
    cudaError_t qe = cudaEventQuery(g_ink2_stage_evt);
    if (qe == cudaErrorNotReady) {
      cudaError_t we = cudaEventSynchronize(g_ink2_stage_evt);
      if (we != cudaSuccess) return (int)we;
    }
  }
  memcpy(g_ink2_stage_host, src, nbytes);
  fcuda_ts_untimed_transfer();
  cudaError_t e = cudaMemcpyAsync(dst, g_ink2_stage_host, nbytes, cudaMemcpyHostToDevice, g_ink2_stage_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaEventRecord(g_ink2_stage_evt, g_ink2_stage_stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamWaitEvent(g_stream, g_ink2_stage_evt, 0);
  if (e != cudaSuccess) return (int)e;
  g_ink2_stage_copies++;
  g_ink2_stage_handoffs++;
  return 0;
}

extern "C" void fcuda_ink2_stage_stats(uint64_t *copies, uint64_t *handoffs) {
  if (copies) *copies = g_ink2_stage_copies;
  if (handoffs) *handoffs = g_ink2_stage_handoffs;
}

#endif
