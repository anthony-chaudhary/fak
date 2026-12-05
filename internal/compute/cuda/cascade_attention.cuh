#ifndef FAK_CASCADE_ATTENTION_CUH
#define FAK_CASCADE_ATTENTION_CUH

#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifndef FAK_CASCADE_BQ
#define FAK_CASCADE_BQ 16
#endif
#define FAK_CASCADE_TILE_P 16
#define FAK_CASCADE_WARPS 8
#define FAK_CASCADE_SPLITS 16
#define FAK_CASCADE_MAX_DIM 256

__device__ __forceinline__ float fak_cascade_kv_f(float v) { return v; }
__device__ __forceinline__ float fak_cascade_kv_f(__half v) { return __half2float(v); }

template <class T>
__global__ void __launch_bounds__(FAK_CASCADE_WARPS * 32)
    k_cascade_attend_split(const float *q, const float *sinks, const T *prefKC, const T *prefVC,
                           const T *sufKC, const T *sufVC, float *partOut, float *partML,
                           const int32_t *positions, int heads, int kvHeads, int keyDim, int valueDim,
                           int window, int prefLen, int sufCap, float scale, int hasSink, int C, int nSplits) {
  const int h = blockIdx.x;
  const int qBase = blockIdx.y * FAK_CASCADE_BQ;
  const int sp = blockIdx.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kvh = h / (heads / kvHeads);
  const int kRowStride = kvHeads * keyDim;
  const int vRowStride = kvHeads * valueDim;
  const int kRegDims = (keyDim + 31) >> 5;
  const int vRegDims = (valueDim + 31) >> 5;

  const int seq0 = qBase + warp;
  const int seq1 = qBase + warp + FAK_CASCADE_WARPS;
  const bool act0 = seq0 < C;
  const bool act1 = seq1 < C;

  float q0[8], q1[8], acc0[8], acc1[8];
  int pos0 = -1, pos1 = -1;
  int first0 = 0, first1 = 0;
  float sink0 = 0.f, sink1 = 0.f;

#pragma unroll
  for (int u = 0; u < 8; ++u) {
    acc0[u] = 0.f;
    acc1[u] = 0.f;
    const int d = lane + 32 * u;
    q0[u] = (act0 && d < keyDim) ? q[((size_t)seq0 * heads + h) * keyDim + d] : 0.f;
    q1[u] = (act1 && d < keyDim) ? q[((size_t)seq1 * heads + h) * keyDim + d] : 0.f;
  }

  if (act0) {
    pos0 = positions[seq0];
    first0 = (window > 0 && pos0 + 1 > window) ? (pos0 + 1 - window) : 0;
    if (hasSink) sink0 = sinks[(size_t)seq0 * heads + h];
  }
  if (act1) {
    pos1 = positions[seq1];
    first1 = (window > 0 && pos1 + 1 > window) ? (pos1 + 1 - window) : 0;
    if (hasSink) sink1 = sinks[(size_t)seq1 * heads + h];
  }

  float m0 = (sp == 0 && hasSink) ? 0.f : -INFINITY;
  float l0 = (sp == 0 && hasSink) ? 1.f : 0.f;
  float m1 = (sp == 0 && hasSink) ? 0.f : -INFINITY;
  float l1 = (sp == 0 && hasSink) ? 1.f : 0.f;

  __shared__ float sK[FAK_CASCADE_TILE_P][FAK_CASCADE_MAX_DIM];
  __shared__ float sV[FAK_CASCADE_TILE_P][FAK_CASCADE_MAX_DIM];

  const int pStart = (prefLen * sp) / nSplits;
  const int pEnd = (prefLen * (sp + 1)) / nSplits;

  for (int pTile = pStart; pTile < pEnd; pTile += FAK_CASCADE_TILE_P) {
    const int tileN = min(FAK_CASCADE_TILE_P, pEnd - pTile);
    for (int idx = threadIdx.x; idx < tileN * keyDim; idx += blockDim.x) {
      const int tp = idx / keyDim;
      const int d = idx % keyDim;
      const int p = pTile + tp;
      sK[tp][d] = fak_cascade_kv_f(prefKC[(size_t)p * kRowStride + (size_t)kvh * keyDim + d]);
    }
    for (int idx = threadIdx.x; idx < tileN * valueDim; idx += blockDim.x) {
      const int tp = idx / valueDim;
      const int d = idx % valueDim;
      const int p = pTile + tp;
      sV[tp][d] = fak_cascade_kv_f(prefVC[(size_t)p * vRowStride + (size_t)kvh * valueDim + d]);
    }
    __syncthreads();

    for (int tp = 0; tp < tileN; ++tp) {
      const int p = pTile + tp;
      if (act0 && p >= first0 && p <= pos0) {
        float d0 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < kRegDims && d < keyDim) d0 = fmaf(q0[u], sK[tp][d], d0);
        }
        for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffff, d0, o);
        const float bias0 = hasSink ? -sink0 : 0.f;
        const float s0 = __fadd_rn(__fmul_rn(d0, scale), bias0);
        const float mn0 = fmaxf(m0, s0);
        const float a0 = __expf(m0 - mn0);
        const float b0 = __expf(s0 - mn0);
        l0 = l0 * a0 + b0;
        m0 = mn0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc0[u] = fmaf(b0, sV[tp][d], acc0[u] * a0);
        }
      }
      if (act1 && p >= first1 && p <= pos1) {
        float d1 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < kRegDims && d < keyDim) d1 = fmaf(q1[u], sK[tp][d], d1);
        }
        for (int o = 16; o > 0; o >>= 1) d1 += __shfl_xor_sync(0xffffffff, d1, o);
        const float bias1 = hasSink ? -sink1 : 0.f;
        const float s1 = __fadd_rn(__fmul_rn(d1, scale), bias1);
        const float mn1 = fmaxf(m1, s1);
        const float a1 = __expf(m1 - mn1);
        const float b1 = __expf(s1 - mn1);
        l1 = l1 * a1 + b1;
        m1 = mn1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc1[u] = fmaf(b1, sV[tp][d], acc1[u] * a1);
        }
      }
    }
    __syncthreads();
  }

  if (sp == nSplits - 1) {
    if (act0 && pos0 >= prefLen) {
      const T *sk0 = sufKC + (size_t)seq0 * sufCap * kRowStride;
      const T *sv0 = sufVC + (size_t)seq0 * sufCap * vRowStride;
      const int sStart0 = max(prefLen, first0);
      for (int p = sStart0; p <= pos0; ++p) {
        const size_t slotIdx = (size_t)((p - prefLen) % sufCap);
        const T *kr = sk0 + slotIdx * kRowStride + (size_t)kvh * keyDim;
        const T *vr = sv0 + slotIdx * vRowStride + (size_t)kvh * valueDim;
        float d0 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < kRegDims && d < keyDim) d0 = fmaf(q0[u], fak_cascade_kv_f(kr[d]), d0);
        }
        for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffff, d0, o);
        const float bias0 = hasSink ? -sink0 : 0.f;
        const float s0 = __fadd_rn(__fmul_rn(d0, scale), bias0);
        const float mn0 = fmaxf(m0, s0);
        const float a0 = __expf(m0 - mn0);
        const float b0 = __expf(s0 - mn0);
        l0 = l0 * a0 + b0;
        m0 = mn0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc0[u] = fmaf(b0, fak_cascade_kv_f(vr[d]), acc0[u] * a0);
        }
      }
    }
    if (act1 && pos1 >= prefLen) {
      const T *sk1 = sufKC + (size_t)seq1 * sufCap * kRowStride;
      const T *sv1 = sufVC + (size_t)seq1 * sufCap * vRowStride;
      const int sStart1 = max(prefLen, first1);
      for (int p = sStart1; p <= pos1; ++p) {
        const size_t slotIdx = (size_t)((p - prefLen) % sufCap);
        const T *kr = sk1 + slotIdx * kRowStride + (size_t)kvh * keyDim;
        const T *vr = sv1 + slotIdx * vRowStride + (size_t)kvh * valueDim;
        float d1 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < kRegDims && d < keyDim) d1 = fmaf(q1[u], fak_cascade_kv_f(kr[d]), d1);
        }
        for (int o = 16; o > 0; o >>= 1) d1 += __shfl_xor_sync(0xffffffff, d1, o);
        const float bias1 = hasSink ? -sink1 : 0.f;
        const float s1 = __fadd_rn(__fmul_rn(d1, scale), bias1);
        const float mn1 = fmaxf(m1, s1);
        const float a1 = __expf(m1 - mn1);
        const float b1 = __expf(s1 - mn1);
        l1 = l1 * a1 + b1;
        m1 = mn1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc1[u] = fmaf(b1, fak_cascade_kv_f(vr[d]), acc1[u] * a1);
        }
      }
    }
  }

  if (act0) {
    const size_t base0 = ((size_t)seq0 * heads + h) * nSplits + sp;
    float *po0 = partOut + base0 * valueDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < vRegDims && d < valueDim) po0[d] = acc0[u];
    }
    if (lane == 0) {
      partML[base0 * 2 + 0] = m0;
      partML[base0 * 2 + 1] = l0;
    }
  }
  if (act1) {
    const size_t base1 = ((size_t)seq1 * heads + h) * nSplits + sp;
    float *po1 = partOut + base1 * valueDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < vRegDims && d < valueDim) po1[d] = acc1[u];
    }
    if (lane == 0) {
      partML[base1 * 2 + 0] = m1;
      partML[base1 * 2 + 1] = l1;
    }
  }
}

__global__ void k_cascade_attend_reduce(const float *partOut, const float *partML, float *out, int heads,
                                        int valueDim, int nSplits, int C) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int d = threadIdx.x;
  if (seq >= C || d >= valueDim) return;
  const size_t base = ((size_t)seq * heads + h) * nSplits;
  float m = -INFINITY;
  for (int sp = 0; sp < nSplits; ++sp) {
    const float l = partML[(base + sp) * 2 + 1];
    if (l > 0.f) m = fmaxf(m, partML[(base + sp) * 2 + 0]);
  }
  float lsum = 0.f;
  float acc = 0.f;
  for (int sp = 0; sp < nSplits; ++sp) {
    const float l = partML[(base + sp) * 2 + 1];
    if (l > 0.f) {
      const float ms = partML[(base + sp) * 2 + 0];
      const float w = __expf(ms - m);
      lsum += l * w;
      acc = fmaf(w, partOut[(base + sp) * valueDim + d], acc);
    }
  }
  float *o = out + ((size_t)seq * heads + h) * valueDim;
  o[d] = lsum > 0.f ? (acc / lsum) : 0.f;
}

template <class T>
static int launch_cascade_attend(const float *q, const float *sinks, const T *prefKC, const T *prefVC,
                                 const T *sufKC, const T *sufVC, float *partOut, float *partML,
                                 float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
                                 int valueDim, int window, int prefLen, int sufCap, float scale,
                                 int hasSink, int C, cudaStream_t stream) {
  if (C <= 0) return 0;
  const int nSplits = FAK_CASCADE_SPLITS;
  const int qBlocks = (C + FAK_CASCADE_BQ - 1) / FAK_CASCADE_BQ;
  dim3 gridSplit(heads, qBlocks, nSplits);
  dim3 blockSplit(FAK_CASCADE_WARPS * 32);
  FCUDA_TS("k_cascade_attend_split", gridSplit, k_cascade_attend_split<T><<<gridSplit, blockSplit, 0, stream>>>(
      q, sinks, prefKC, prefVC, sufKC, sufVC, partOut, partML, positions, heads, kvHeads, keyDim,
      valueDim, window, prefLen, sufCap, scale, hasSink, C, nSplits));
  dim3 gridReduce(heads, C);
  dim3 blockReduce(valueDim);
  FCUDA_TS("k_cascade_attend_reduce", gridReduce, k_cascade_attend_reduce<<<gridReduce, blockReduce, 0, stream>>>(partOut, partML, out, heads, valueDim, nSplits, C));
  return (int)cudaGetLastError();
}

extern "C" int fcuda_cascade_attend_f32(const float *q, const float *sinks, const float *prefKC, const float *prefVC,
                                        const float *sufKC, const float *sufVC, float *partOut, float *partML,
                                        float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
                                        int valueDim, int window, int prefLen, int sufCap, float scale,
                                        int hasSink, int C) {
  return launch_cascade_attend<float>(q, sinks, prefKC, prefVC, sufKC, sufVC, partOut, partML, out, positions,
                                      heads, kvHeads, keyDim, valueDim, window, prefLen, sufCap, scale, hasSink, C, 0);
}

extern "C" int fcuda_cascade_attend_f16(const float *q, const float *sinks, const __half *prefKC, const __half *prefVC,
                                        const __half *sufKC, const __half *sufVC, float *partOut, float *partML,
                                        float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
                                        int valueDim, int window, int prefLen, int sufCap, float scale,
                                        int hasSink, int C) {
  return launch_cascade_attend<__half>(q, sinks, prefKC, prefVC, sufKC, sufVC, partOut, partML, out, positions,
                                       heads, kvHeads, keyDim, valueDim, window, prefLen, sufCap, scale, hasSink, C, 0);
}

__global__ void __launch_bounds__(FAK_CASCADE_WARPS * 32)
    k_cascade_stage1_mma_split(const float *q, const float *sinks, const __half *prefKC, const __half *prefVC,
                               const __half *sufKC, const __half *sufVC, float *partOut, float *partML,
                               const int32_t *positions, int heads, int kvHeads, int keyDim, int valueDim,
                               int window, int prefLen, int sufCap, float scale, int hasSink, int C, int nSplits) {
  using namespace nvcuda;
  const int h = blockIdx.x;
  const int qBase = blockIdx.y * 16;
  const int sp = blockIdx.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kvh = h / (heads / kvHeads);
  const int kRowStride = kvHeads * keyDim;
  const int vRowStride = kvHeads * valueDim;
  const int vRegDims = (valueDim + 31) >> 5;

  __shared__ __half sQ16[16][FAK_CASCADE_MAX_DIM];
  __shared__ __half sK16[16][FAK_CASCADE_MAX_DIM];
  __shared__ __half sV16[16][FAK_CASCADE_MAX_DIM];
  __shared__ float sScores[16][16];

  for (int idx = threadIdx.x; idx < 16 * keyDim; idx += blockDim.x) {
    const int qi = idx / keyDim;
    const int d = idx % keyDim;
    const int seq = qBase + qi;
    sQ16[qi][d] = (seq < C) ? __float2half(q[((size_t)seq * heads + h) * keyDim + d]) : __float2half(0.f);
  }
  __syncthreads();

  const int seq0 = qBase + warp;
  const int seq1 = qBase + warp + 8;
  const bool act0 = seq0 < C;
  const bool act1 = seq1 < C;
  int pos0 = act0 ? positions[seq0] : -1;
  int pos1 = act1 ? positions[seq1] : -1;
  int first0 = (act0 && window > 0 && pos0 + 1 > window) ? (pos0 + 1 - window) : 0;
  int first1 = (act1 && window > 0 && pos1 + 1 > window) ? (pos1 + 1 - window) : 0;
  float sink0 = (act0 && hasSink) ? sinks[(size_t)seq0 * heads + h] : 0.f;
  float sink1 = (act1 && hasSink) ? sinks[(size_t)seq1 * heads + h] : 0.f;

  float m0 = (sp == 0 && hasSink) ? 0.f : -INFINITY;
  float l0 = (sp == 0 && hasSink) ? 1.f : 0.f;
  float m1 = (sp == 0 && hasSink) ? 0.f : -INFINITY;
  float l1 = (sp == 0 && hasSink) ? 1.f : 0.f;
  float acc0[8], acc1[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    acc0[u] = 0.f;
    acc1[u] = 0.f;
  }

  const int pStart = (prefLen * sp) / nSplits;
  const int pEnd = (prefLen * (sp + 1)) / nSplits;

  for (int pTile = pStart; pTile < pEnd; pTile += 16) {
    const int tileN = min(16, pEnd - pTile);
    for (int idx = threadIdx.x; idx < 16 * keyDim; idx += blockDim.x) {
      const int tp = idx / keyDim;
      const int d = idx % keyDim;
      sK16[tp][d] = (tp < tileN) ? prefKC[(size_t)(pTile + tp) * kRowStride + (size_t)kvh * keyDim + d] : __float2half(0.f);
    }
    for (int idx = threadIdx.x; idx < tileN * valueDim; idx += blockDim.x) {
      const int tp = idx / valueDim;
      const int d = idx % valueDim;
      sV16[tp][d] = prefVC[(size_t)(pTile + tp) * vRowStride + (size_t)kvh * valueDim + d];
    }
    __syncthreads();

    if (warp == 0) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aFrag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bFrag;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> cFrag;
      wmma::fill_fragment(cFrag, 0.f);
      for (int dk = 0; dk < keyDim; dk += 16) {
        wmma::load_matrix_sync(aFrag, &sQ16[0][dk], FAK_CASCADE_MAX_DIM);
        wmma::load_matrix_sync(bFrag, &sK16[0][dk], FAK_CASCADE_MAX_DIM);
        wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
      }
      wmma::store_matrix_sync(&sScores[0][0], cFrag, 16, wmma::mem_row_major);
    }
    __syncthreads();

    for (int tp = 0; tp < tileN; ++tp) {
      const int p = pTile + tp;
      if (act0 && p >= first0 && p <= pos0) {
        const float bias0 = hasSink ? -sink0 : 0.f;
        const float s0 = __fadd_rn(__fmul_rn(sScores[warp][tp], scale), bias0);
        const float mn0 = fmaxf(m0, s0);
        const float a0 = __expf(m0 - mn0);
        const float b0 = __expf(s0 - mn0);
        l0 = l0 * a0 + b0;
        m0 = mn0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc0[u] = fmaf(b0, __half2float(sV16[tp][d]), acc0[u] * a0);
        }
      }
      if (act1 && p >= first1 && p <= pos1) {
        const float bias1 = hasSink ? -sink1 : 0.f;
        const float s1 = __fadd_rn(__fmul_rn(sScores[warp + 8][tp], scale), bias1);
        const float mn1 = fmaxf(m1, s1);
        const float a1 = __expf(m1 - mn1);
        const float b1 = __expf(s1 - mn1);
        l1 = l1 * a1 + b1;
        m1 = mn1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc1[u] = fmaf(b1, __half2float(sV16[tp][d]), acc1[u] * a1);
        }
      }
    }
    __syncthreads();
  }

  if (sp == nSplits - 1) {
    if (act0 && pos0 >= prefLen) {
      const __half *sk0 = sufKC + (size_t)seq0 * sufCap * kRowStride;
      const __half *sv0 = sufVC + (size_t)seq0 * sufCap * vRowStride;
      const int sStart0 = max(prefLen, first0);
      for (int p = sStart0; p <= pos0; ++p) {
        const size_t slotIdx = (size_t)((p - prefLen) % sufCap);
        const __half *kr = sk0 + slotIdx * kRowStride + (size_t)kvh * keyDim;
        const __half *vr = sv0 + slotIdx * vRowStride + (size_t)kvh * valueDim;
        float d0 = 0.f;
        for (int d = lane; d < keyDim; d += 32) {
          d0 = fmaf(__half2float(sQ16[warp][d]), __half2float(kr[d]), d0);
        }
        for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffff, d0, o);
        const float bias0 = hasSink ? -sink0 : 0.f;
        const float s0 = __fadd_rn(__fmul_rn(d0, scale), bias0);
        const float mn0 = fmaxf(m0, s0);
        const float a0 = __expf(m0 - mn0);
        const float b0 = __expf(s0 - mn0);
        l0 = l0 * a0 + b0;
        m0 = mn0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc0[u] = fmaf(b0, __half2float(vr[d]), acc0[u] * a0);
        }
      }
    }
    if (act1 && pos1 >= prefLen) {
      const __half *sk1 = sufKC + (size_t)seq1 * sufCap * kRowStride;
      const __half *sv1 = sufVC + (size_t)seq1 * sufCap * vRowStride;
      const int sStart1 = max(prefLen, first1);
      for (int p = sStart1; p <= pos1; ++p) {
        const size_t slotIdx = (size_t)((p - prefLen) % sufCap);
        const __half *kr = sk1 + slotIdx * kRowStride + (size_t)kvh * keyDim;
        const __half *vr = sv1 + slotIdx * vRowStride + (size_t)kvh * valueDim;
        float d1 = 0.f;
        for (int d = lane; d < keyDim; d += 32) {
          d1 = fmaf(__half2float(sQ16[warp + 8][d]), __half2float(kr[d]), d1);
        }
        for (int o = 16; o > 0; o >>= 1) d1 += __shfl_xor_sync(0xffffffff, d1, o);
        const float bias1 = hasSink ? -sink1 : 0.f;
        const float s1 = __fadd_rn(__fmul_rn(d1, scale), bias1);
        const float mn1 = fmaxf(m1, s1);
        const float a1 = __expf(m1 - mn1);
        const float b1 = __expf(s1 - mn1);
        l1 = l1 * a1 + b1;
        m1 = mn1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < vRegDims && d < valueDim) acc1[u] = fmaf(b1, __half2float(vr[d]), acc1[u] * a1);
        }
      }
    }
  }

  if (act0) {
    const size_t base0 = ((size_t)seq0 * heads + h) * nSplits + sp;
    float *po0 = partOut + base0 * valueDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < vRegDims && d < valueDim) po0[d] = acc0[u];
    }
    if (lane == 0) {
      partML[base0 * 2 + 0] = m0;
      partML[base0 * 2 + 1] = l0;
    }
  }
  if (act1) {
    const size_t base1 = ((size_t)seq1 * heads + h) * nSplits + sp;
    float *po1 = partOut + base1 * valueDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < vRegDims && d < valueDim) po1[d] = acc1[u];
    }
    if (lane == 0) {
      partML[base1 * 2 + 0] = m1;
      partML[base1 * 2 + 1] = l1;
    }
  }
}

extern "C" int fcuda_cascade_attend_mma_f16(const float *q, const float *sinks, const __half *prefKC, const __half *prefVC,
                                            const __half *sufKC, const __half *sufVC, float *partOut, float *partML,
                                            float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
                                            int valueDim, int window, int prefLen, int sufCap, float scale,
                                            int hasSink, int C) {
  if (C <= 0) return 0;
  if (keyDim <= 0 || keyDim > FAK_CASCADE_MAX_DIM || (keyDim % 16) != 0) return -1;
  const int nSplits = FAK_CASCADE_SPLITS;
  const int qBlocks = (C + 15) / 16;
  dim3 gridSplit(heads, qBlocks, nSplits);
  dim3 blockSplit(FAK_CASCADE_WARPS * 32);
  FCUDA_TS("k_cascade_stage1_mma_split", gridSplit, k_cascade_stage1_mma_split<<<gridSplit, blockSplit, 0, 0>>>(
      q, sinks, prefKC, prefVC, sufKC, sufVC, partOut, partML, positions, heads, kvHeads, keyDim,
      valueDim, window, prefLen, sufCap, scale, hasSink, C, nSplits));
  dim3 gridReduce(heads, C);
  dim3 blockReduce(valueDim);
  FCUDA_TS("k_cascade_attend_reduce", gridReduce, k_cascade_attend_reduce<<<gridReduce, blockReduce, 0, 0>>>(partOut, partML, out, heads, valueDim, nSplits, C));
  return (int)cudaGetLastError();
}

#endif
