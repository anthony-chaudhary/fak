#ifndef FAK_CASCADE_2D_TILE_CUH
#define FAK_CASCADE_2D_TILE_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifndef CASCADE_2D_TILE_P
#define CASCADE_2D_TILE_P 16
#endif
#ifndef CASCADE_2D_WARPS
#define CASCADE_2D_WARPS 8
#endif
#define CASCADE_2D_Q8_0_BLK 32
#define CASCADE_2D_Q8_0_BYTES 34

enum Cascade2DSuffixFmt {
  CASCADE_2D_FMT_FP8_E4M3 = 0,
  CASCADE_2D_FMT_Q8_0 = 1,
};

static __device__ __forceinline__ float cascade2d_e4m3fn_decode(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  const uint16_t packed = (uint16_t)b;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
  return __low2float(*reinterpret_cast<const __half2 *>(&h2));
#else
  const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
  const uint32_t e = (b >> 3) & 0xFu;
  const uint32_t m = b & 0x7u;
  if (e == 0u) {
    const float v = (float)m * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  return __uint_as_float(sign | ((e + 120u) << 23) | (m << 20));
#endif
}

static __device__ __forceinline__ float cascade2d_q8_0_decode(const uint8_t *blkRow, int d) {
  const int bIdx = d >> 5;
  const int i = d & 31;
  const uint8_t *bp = blkRow + (size_t)bIdx * CASCADE_2D_Q8_0_BYTES;
  const uint16_t hbits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
  const float sc = __half2float(*reinterpret_cast<const __half *>(&hbits));
  const int8_t q = (int8_t)bp[2 + i];
  return sc * (float)q;
}

template <int BM, int SufFmt>
__global__ void __launch_bounds__(CASCADE_2D_WARPS * 32)
    k_cascade_2d_attend_split(const float *q, const float *prefK, const float *prefV,
                              const uint8_t *sufK, const uint8_t *sufV,
                              const float *sufScaleK, const float *sufScaleV,
                              float *partOut, float *partML,
                              int C, int P, int S, int heads, int kvHeads, int headDim,
                              float scale, int nSplits) {
  static_assert(BM >= 16 && BM <= 32, "BM must be in [16, 32]");
  const int h = blockIdx.x;
  const int qBase = blockIdx.y * BM;
  const int sp = blockIdx.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kvh = h / (heads / kvHeads);
  const int kvStride = kvHeads * headDim;
  const int regDims = (headDim + 31) >> 5;
  constexpr int kQueriesPerWarp = (BM + CASCADE_2D_WARPS - 1) / CASCADE_2D_WARPS;

  int seq[kQueriesPerWarp];
  bool act[kQueriesPerWarp];
  float qReg[kQueriesPerWarp][8];
  float acc[kQueriesPerWarp][8];
  double m[kQueriesPerWarp];
  double l[kQueriesPerWarp];

#pragma unroll
  for (int qi = 0; qi < kQueriesPerWarp; ++qi) {
    const int qOff = warp + qi * CASCADE_2D_WARPS;
    seq[qi] = qBase + qOff;
    act[qi] = (qOff < BM) && (seq[qi] < C);
    m[qi] = -1e30;
    l[qi] = 0.0;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      acc[qi][u] = 0.f;
      const int d = lane + 32 * u;
      qReg[qi][u] = (act[qi] && d < headDim) ? q[((size_t)seq[qi] * heads + h) * headDim + d] : 0.f;
    }
  }

  __shared__ float sK[CASCADE_2D_TILE_P][256];
  __shared__ float sV[CASCADE_2D_TILE_P][256];

  const int perSplit = ((P + nSplits - 1) / nSplits + CASCADE_2D_TILE_P - 1) / CASCADE_2D_TILE_P * CASCADE_2D_TILE_P;
  const int spStart = sp * perSplit;
  const int spEnd = min(P, spStart + perSplit);

  for (int p0 = spStart; p0 < spEnd; p0 += CASCADE_2D_TILE_P) {
    const int nTile = min(CASCADE_2D_TILE_P, spEnd - p0);
    for (int idx = threadIdx.x; idx < nTile * headDim; idx += blockDim.x) {
      const int tk = idx / headDim;
      const int td = idx % headDim;
      const size_t off = (size_t)(p0 + tk) * kvStride + (size_t)kvh * headDim + td;
      sK[tk][td] = prefK[off];
      sV[tk][td] = prefV[off];
    }
    __syncthreads();

    for (int k = 0; k < nTile; ++k) {
      float kv[8];
      float vv[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u < regDims) {
          kv[u] = sK[k][lane + 32 * u];
          vv[u] = sV[k][lane + 32 * u];
        }
      }
#pragma unroll
      for (int qi = 0; qi < kQueriesPerWarp; ++qi) {
        float dot = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (u < regDims) dot = fmaf(qReg[qi][u], kv[u], dot);
        }
        for (int o = 16; o > 0; o >>= 1) {
          dot += __shfl_xor_sync(0xffffffff, dot, o);
        }
        if (act[qi]) {
          const double s = (double)(dot * scale);
          const double mn = fmax(m[qi], s);
          const float a = (float)exp(m[qi] - mn);
          const float b = (float)exp(s - mn);
          l[qi] = l[qi] * (double)a + (double)b;
          m[qi] = mn;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            if (u < regDims) acc[qi][u] = fmaf(b, vv[u], acc[qi][u] * a);
          }
        }
      }
    }
    __syncthreads();
  }

  if (sp == nSplits - 1 && S > 0) {
    const int q8RowBytes = (headDim / CASCADE_2D_Q8_0_BLK) * CASCADE_2D_Q8_0_BYTES;
#pragma unroll
    for (int qi = 0; qi < kQueriesPerWarp; ++qi) {
      if (!act[qi]) continue;
      for (int sIdx = 0; sIdx < S; ++sIdx) {
        const size_t rIdx = ((size_t)seq[qi] * S + sIdx) * kvHeads + kvh;
        float dot = 0.f;
        float vv[8];
        if constexpr (SufFmt == CASCADE_2D_FMT_FP8_E4M3) {
          const float scK = sufScaleK[rIdx];
          const float scV = sufScaleV[rIdx];
          const uint8_t *kr = sufK + rIdx * headDim;
          const uint8_t *vr = sufV + rIdx * headDim;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int d = lane + 32 * u;
            if (u < regDims && d < headDim) {
              dot = fmaf(qReg[qi][u], cascade2d_e4m3fn_decode(kr[d]) * scK, dot);
              vv[u] = cascade2d_e4m3fn_decode(vr[d]) * scV;
            }
          }
        } else {
          const uint8_t *kr = sufK + rIdx * q8RowBytes;
          const uint8_t *vr = sufV + rIdx * q8RowBytes;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int d = lane + 32 * u;
            if (u < regDims && d < headDim) {
              dot = fmaf(qReg[qi][u], cascade2d_q8_0_decode(kr, d), dot);
              vv[u] = cascade2d_q8_0_decode(vr, d);
            }
          }
        }
        for (int o = 16; o > 0; o >>= 1) {
          dot += __shfl_xor_sync(0xffffffff, dot, o);
        }
        const double sc = (double)(dot * scale);
        const double mn = fmax(m[qi], sc);
        const float a = (float)exp(m[qi] - mn);
        const float b = (float)exp(sc - mn);
        l[qi] = l[qi] * (double)a + (double)b;
        m[qi] = mn;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (u < regDims) acc[qi][u] = fmaf(b, vv[u], acc[qi][u] * a);
        }
      }
    }
  }

#pragma unroll
  for (int qi = 0; qi < kQueriesPerWarp; ++qi) {
    if (!act[qi]) continue;
    const size_t base = ((size_t)seq[qi] * heads + h) * nSplits + sp;
    float *po = partOut + base * headDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < regDims && d < headDim) po[d] = acc[qi][u];
    }
    if (lane == 0) {
      partML[base * 2 + 0] = (float)m[qi];
      partML[base * 2 + 1] = (float)l[qi];
    }
  }
}

__global__ void k_cascade_2d_reduce(const float *partOut, const float *partML, float *out,
                                    int heads, int headDim, int nSplits, int C) {
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int d = threadIdx.x;
  if (seq >= C || d >= headDim) return;
  const size_t base = ((size_t)seq * heads + h) * nSplits;
  float m = -1e30f;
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
      acc = fmaf(w, partOut[(base + sp) * headDim + d], acc);
    }
  }
  out[((size_t)seq * heads + h) * headDim + d] = lsum > 0.f ? (acc / lsum) : 0.f;
}

extern "C" int fcuda_cascade_2d_attend_fp8(
    const float *q, const float *prefK, const float *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    const float *sufScaleK, const float *sufScaleV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, cudaStream_t stream) {
  if (C <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 || nSplits <= 0) return -1;
  const int qTiles = (C + bm - 1) / bm;
  dim3 grid(heads, qTiles, nSplits);
  if (bm >= 32) {
    k_cascade_2d_attend_split<32, CASCADE_2D_FMT_FP8_E4M3><<<grid, CASCADE_2D_WARPS * 32, 0, stream>>>(
        q, prefK, prefV, sufK, sufV, sufScaleK, sufScaleV, partOut, partML,
        C, P, S, heads, kvHeads, headDim, scale, nSplits);
  } else {
    k_cascade_2d_attend_split<16, CASCADE_2D_FMT_FP8_E4M3><<<grid, CASCADE_2D_WARPS * 32, 0, stream>>>(
        q, prefK, prefV, sufK, sufV, sufScaleK, sufScaleV, partOut, partML,
        C, P, S, heads, kvHeads, headDim, scale, nSplits);
  }
  dim3 rgrid(heads, C, 1);
  k_cascade_2d_reduce<<<rgrid, headDim, 0, stream>>>(partOut, partML, out, heads, headDim, nSplits, C);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_cascade_2d_attend_q8_0(
    const float *q, const float *prefK, const float *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, cudaStream_t stream) {
  if (C <= 0 || heads <= 0 || kvHeads <= 0 || headDim <= 0 || nSplits <= 0) return -1;
  const int qTiles = (C + bm - 1) / bm;
  dim3 grid(heads, qTiles, nSplits);
  if (bm >= 32) {
    k_cascade_2d_attend_split<32, CASCADE_2D_FMT_Q8_0><<<grid, CASCADE_2D_WARPS * 32, 0, stream>>>(
        q, prefK, prefV, sufK, sufV, nullptr, nullptr, partOut, partML,
        C, P, S, heads, kvHeads, headDim, scale, nSplits);
  } else {
    k_cascade_2d_attend_split<16, CASCADE_2D_FMT_Q8_0><<<grid, CASCADE_2D_WARPS * 32, 0, stream>>>(
        q, prefK, prefV, sufK, sufV, nullptr, nullptr, partOut, partML,
        C, P, S, heads, kvHeads, headDim, scale, nSplits);
  }
  dim3 rgrid(heads, C, 1);
  k_cascade_2d_reduce<<<rgrid, headDim, 0, stream>>>(partOut, partML, out, heads, headDim, nSplits, C);
  return (int)cudaGetLastError();
}

#endif
