// v41_fp4_dense_gemm.cuh: DS4.1 dense NVFP4 W4A4 GEMM on native sm_120a/sm_120f.
//
// Computes Y[M][N] = X[M][K] * W[N][K]^T. W is pre-quantized NVFP4 (packed E2M1
// nibbles, UE4M3 block-16 scales, FP32 tensor scale); X is quantized on device,
// per row, to the same block-16 layout with a per-row FP32 scale. The operand
// layout is defined once in internal/compute/v41_fp4_quant.go.
//
// Tile: BM = 64 output rows (4 warps x 16), BN = 16 token rows (2 x n8),
// BK = 64 (one m16n8k64 MMA per warp and n8 tile per K step).
//
// The block-scaled MMA exists only in sm_120a/sm_120f images. Other images
// compile the device bodies empty; fcuda_v41_fp4_native_probe then returns 0 and
// fcuda_v41_fp4_gemm refuses to launch. Nothing computes garbage silently.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) &&                                                    \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200))
#define V41_FP4_NATIVE 1
#else
#define V41_FP4_NATIVE 0
#endif

namespace v41_fp4 {

constexpr int kBM = 64;
constexpr int kBN = 16;
constexpr int kBK = 64;
constexpr int kQuantThreads = 128;
constexpr int kGemmThreads = 128;

// Incremented once per GEMM launch by block (0,0) thread 0. Host reads it with
// fcuda_v41_fp4_launch_count; it is the device-side witness that the block-scaled
// MMA kernel ran.
__device__ unsigned long long g_v41_fp4_launches = 0ull;
__device__ int g_v41_fp4_native = 0;

#if V41_FP4_NATIVE
// Two floats to one byte of E2M1 codes; the first source lands in the high nibble.
static __device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint16_t r;
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

// Round-to-nearest-even UE4M3 (E4M3FN magnitude) encode, saturating at 448.
static __device__ __forceinline__ uint32_t e4m3_code(float x) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
  return r & 0xffu;
}

// Exact UE4M3 decode: code = eeee mmm, bias 7, subnormal at e == 0.
static __device__ __forceinline__ float ue4m3_value(uint32_t c) {
  const uint32_t e = (c >> 3) & 15u, m = c & 7u;
  if (e == 0u) return (float)m * 0.001953125f;  // m * 2^-9
  return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

static __device__ __forceinline__ float e2m1_magnitude(uint32_t c) {
  const uint32_t e = (c >> 1) & 3u, m = c & 1u;
  return __uint_as_float(e ? (((e + 126u) << 23) | (m << 22)) : (m ? 0x3f000000u : 0u));
}

// Squared reconstruction error of one 16-value block (already divided by the row
// scale) under block scale sc. Same order and rounding as the host quantizer.
static __device__ __forceinline__ float block16_err(const float (&v)[16], float sc) {
  const float inv = sc > 0.f ? __frcp_rn(sc) : 0.f;
  float err = 0.f;
#pragma unroll
  for (int k = 0; k < 16; k += 2) {
    const uint32_t q = e2m1x2(__fmul_rn(v[k], inv), __fmul_rn(v[k + 1], inv));
    const float e0 = __fsub_rn(fabsf(v[k]), __fmul_rn(e2m1_magnitude(q & 0xfu), sc));
    const float e1 = __fsub_rn(fabsf(v[k + 1]), __fmul_rn(e2m1_magnitude(q >> 4), sc));
    err = fmaf(e0, e0, err);
    err = fmaf(e1, e1, err);
  }
  return err;
}

// mma.sync m16n8k64, E2M1 x E2M1, UE4M3 block scales (4X: one scale byte per
// 16 K values, four bytes per 32-bit scale register). The {0, 0} byte-id and
// thread-id selectors take all four scale bytes; scale_A comes from quad lanes
// t == 0 (row g) and t == 1 (row g + 8), scale_B from lane t == 0 (column g).
static __device__ __forceinline__ void mma_m16n8k64_mxf4nvf4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                            uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                                            uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

__global__ void k_v41_fp4_probe() {
#if V41_FP4_NATIVE
  if (threadIdx.x == 0) g_v41_fp4_native = 1;
#else
  if (threadIdx.x == 0) g_v41_fp4_native = 0;
#endif
}

// Per-row activation quantizer. X is [M][K] row-major fp32; Q is [M][kPad/2],
// QS is [M][kPad/16], RS is [M]. Columns [K, kPad) are written as zero codes so
// the GEMM can read full 64-wide K tiles. One block per row.
__global__ void __launch_bounds__(kQuantThreads) k_v41_fp4_quant(const float *__restrict__ X,
                                                                 uint8_t *__restrict__ Q,
                                                                 uint8_t *__restrict__ QS,
                                                                 float *__restrict__ RS, int M, int K, int kPad) {
#if V41_FP4_NATIVE
  __shared__ float wmax[kQuantThreads / 32];
  const int r = blockIdx.x;
  if (r >= M) return;
  const float *x = X + (size_t)r * K;
  float amax = 0.f;
  for (int i = threadIdx.x; i < K; i += kQuantThreads) amax = fmaxf(amax, fabsf(x[i]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = wmax[0];
#pragma unroll
  for (int w = 1; w < kQuantThreads / 32; ++w) amax = fmaxf(amax, wmax[w]);
  __syncthreads();

  float rs = __fdiv_rn(amax, 6.f * 448.f);
  if (!isfinite(rs)) rs = 0.f;
  if (threadIdx.x == 0) RS[r] = rs;
  const float ic = rs > 0.f ? __frcp_rn(rs) : 0.f;

  const int nb = K / 16;
  const int nbPad = kPad / 16;
  for (int b = threadIdx.x; b < nbPad; b += kQuantThreads) {
    if (b >= nb) {
      *reinterpret_cast<uint2 *>(Q + (size_t)r * (kPad / 2) + b * 8) = make_uint2(0u, 0u);
      QS[(size_t)r * nbPad + b] = 0u;
      continue;
    }
    float vals[16], v[16], amax16 = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      vals[k] = x[b * 16 + k];
      v[k] = __fmul_rn(vals[k], ic);
      amax16 = fmaxf(amax16, fabsf(v[k]));
    }
    // Start from the rounded amax/6, then try the four neighbouring UE4M3 codes
    // and keep the one with the least block reconstruction error.
    const float a6 = __fdiv_rn(amax16, 6.f);
    const int first = a6 > 0.f ? (int)e4m3_code(a6) : 0;
    int code = first;
    float sc = ue4m3_value((uint32_t)first);
    float best = block16_err(v, sc);
#pragma unroll
    for (int i = 1; i < 5; ++i) {
      const int tc = first + ((i & 1) ? -((i + 1) >> 1) : (i >> 1));  // -1, +1, -2, +2
      if (tc < 0 || tc > 0x7e) continue;
      const float tsc = ue4m3_value((uint32_t)tc);
      const float cur = block16_err(v, tsc);
      if (cur < best) {
        best = cur;
        code = tc;
        sc = tsc;
      }
    }
    const float s = __fmul_rn(ic, sc > 0.f ? __frcp_rn(sc) : 0.f);
    uint32_t q0 = 0, q1 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q0 |= e2m1x2(__fmul_rn(vals[2 * i], s), __fmul_rn(vals[2 * i + 1], s)) << (8 * i);
      q1 |= e2m1x2(__fmul_rn(vals[8 + 2 * i], s), __fmul_rn(vals[9 + 2 * i], s)) << (8 * i);
    }
    *reinterpret_cast<uint2 *>(Q + (size_t)r * (kPad / 2) + b * 8) = make_uint2(q0, q1);
    QS[(size_t)r * nbPad + b] = (uint8_t)code;
  }
#endif
}

// Y[M][N] = X * W^T. W is [N][kPad/2] packed plus [N][kPad/16] scales; Q/QS/RS are the
// activation operands from k_v41_fp4_quant. Output is row-major [M][N].
__global__ void __launch_bounds__(kGemmThreads) k_v41_fp4_gemm(const uint8_t *__restrict__ W,
                                                               const uint8_t *__restrict__ WS, float wGlobal,
                                                               const uint8_t *__restrict__ Q,
                                                               const uint8_t *__restrict__ QS,
                                                               const float *__restrict__ RS, float *__restrict__ Y,
                                                               int M, int N, int kPad) {
#if V41_FP4_NATIVE
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) atomicAdd(&g_v41_fp4_launches, 1ull);
  constexpr int KB = kBK / 16;  // scale bytes per K tile per row
  // 32 packed bytes per row per K tile: nibble K 0..63 of one row.
  __shared__ __align__(16) uint8_t smem_w[kBM * (kBK / 2)];
  __shared__ __align__(16) uint8_t smem_ws[kBM * KB];
  __shared__ __align__(16) uint8_t smem_x[kBN * (kBK / 2)];
  __shared__ __align__(16) uint8_t smem_xs[kBN * KB];

  const int rb = blockIdx.x * kBM;
  const int cb = blockIdx.y * kBN;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wRowBytes = kPad / 2, wNb = kPad / 16;
  const int nk = kPad / kBK;

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  for (int kc = 0; kc < nk; ++kc) {
    const int k0 = kc * kBK;
    // Weight tile: 2 chunks of 16 bytes per row. Rows past N are zero.
    for (int i = tid; i < kBM * 2; i += kGemmThreads) {
      const int r = i >> 1, c = i & 1;
      const int gr = rb + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < N) v = *reinterpret_cast<const uint4 *>(W + (size_t)gr * wRowBytes + k0 / 2 + c * 16);
      *reinterpret_cast<uint4 *>(smem_w + r * 32 + c * 16) = v;
    }
    for (int i = tid; i < kBM; i += kGemmThreads) {
      const int gr = rb + i;
      uint32_t sc = 0u;
      if (gr < N) sc = *reinterpret_cast<const uint32_t *>(WS + (size_t)gr * wNb + k0 / 16);
      *reinterpret_cast<uint32_t *>(smem_ws + i * KB) = sc;
    }
    // Activation tile: 2 chunks per token row. Tokens past M are zero.
    for (int i = tid; i < kBN * 2; i += kGemmThreads) {
      const int r = i >> 1, c = i & 1;
      const int gm = cb + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) v = *reinterpret_cast<const uint4 *>(Q + (size_t)gm * wRowBytes + k0 / 2 + c * 16);
      *reinterpret_cast<uint4 *>(smem_x + r * 32 + c * 16) = v;
    }
    for (int i = tid; i < kBN; i += kGemmThreads) {
      const int gm = cb + i;
      uint32_t sc = 0u;
      if (gm < M) sc = *reinterpret_cast<const uint32_t *>(QS + (size_t)gm * wNb + k0 / 16);
      *reinterpret_cast<uint32_t *>(smem_xs + i * KB) = sc;
    }
    __syncthreads();

    const int r0 = warp * 16 + g;
    // A fragment (16 x 64): rows g and g+8, K halves 0..31 and 32..63.
    const uint32_t a0 = *reinterpret_cast<const uint32_t *>(smem_w + r0 * 32 + 4 * t);
    const uint32_t a1 = *reinterpret_cast<const uint32_t *>(smem_w + (r0 + 8) * 32 + 4 * t);
    const uint32_t a2 = *reinterpret_cast<const uint32_t *>(smem_w + r0 * 32 + 16 + 4 * t);
    const uint32_t a3 = *reinterpret_cast<const uint32_t *>(smem_w + (r0 + 8) * 32 + 16 + 4 * t);
    const uint32_t sfa = *reinterpret_cast<const uint32_t *>(smem_ws + (r0 + 8 * (t & 1)) * KB);

#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int c = n * 8 + g;
      const uint32_t b0 = *reinterpret_cast<const uint32_t *>(smem_x + c * 32 + 4 * t);
      const uint32_t b1 = *reinterpret_cast<const uint32_t *>(smem_x + c * 32 + 16 + 4 * t);
      const uint32_t sfb = *reinterpret_cast<const uint32_t *>(smem_xs + c * KB);
      mma_m16n8k64_mxf4nvf4(acc[n], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    __syncthreads();
  }

#pragma unroll
  for (int n = 0; n < 2; ++n) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = rb + warp * 16 + g + (c >= 2 ? 8 : 0);
      const int col = cb + n * 8 + 2 * t + (c & 1);
      if (row < N && col < M) Y[(size_t)col * N + row] = acc[n][c] * RS[col] * wGlobal;
    }
  }
#endif
}

}  // namespace v41_fp4

// 1 when the loaded image has native block-scaled FP4 MMA, 0 otherwise. Cached
// after the first successful probe.
extern "C" int fcuda_v41_fp4_native_probe(void) {
  static int avail = -1;
  if (avail >= 0) return avail;
  int flag = 0;
  FCUDA_TS("k_v41_fp4_probe", 1, v41_fp4::k_v41_fp4_probe<<<1, 32, 0, g_stream>>>());
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) e = cudaMemcpyFromSymbolAsync(&flag, v41_fp4::g_v41_fp4_native, sizeof(flag), 0,
                                                       cudaMemcpyDeviceToHost, g_stream);
  if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  avail = flag == 1 ? 1 : 0;
  return avail;
}

// Uploads packed weights and scales. Returns 0 on success, nonzero on copy failure.
extern "C" int fcuda_v41_fp4_upload_weight(void *dW, const void *hW, size_t nW, void *dS, const void *hS,
                                           size_t nS) {
  int st = fcuda_h2d_checked(dW, hW, nW);
  if (st != 0) return st;
  return fcuda_h2d_checked(dS, hS, nS);
}

// Launches quantize + GEMM on g_stream (asynchronous). Returns:
//   0 enqueued, 1 image lacks native FP4 MMA (fail loud), 2 bad arguments, 3 launch error.
extern "C" int fcuda_v41_fp4_gemm(const uint8_t *dW, const uint8_t *dWS, float wGlobal, const float *dX, float *dY,
                                  uint8_t *dQ, uint8_t *dQS, float *dRS, int M, int N, int K) {
  if (fcuda_v41_fp4_native_probe() != 1) return 1;
  if (!dW || !dWS || !dX || !dY || !dQ || !dQS || !dRS || M <= 0 || N <= 0 || K <= 0 || (K % 16) != 0) return 2;
  const int kPad = (K + v41_fp4::kBK - 1) / v41_fp4::kBK * v41_fp4::kBK;
  FCUDA_TS("k_v41_fp4_quant", M,
           v41_fp4::k_v41_fp4_quant<<<M, v41_fp4::kQuantThreads, 0, g_stream>>>(dX, dQ, dQS, dRS, M, K, kPad));
  if (cudaGetLastError() != cudaSuccess) return 3;
  dim3 grid((N + v41_fp4::kBM - 1) / v41_fp4::kBM, (M + v41_fp4::kBN - 1) / v41_fp4::kBN);
  FCUDA_TS("k_v41_fp4_gemm", grid,
           v41_fp4::k_v41_fp4_gemm<<<grid, v41_fp4::kGemmThreads, 0, g_stream>>>(dW, dWS, wGlobal, dQ, dQS, dRS, dY,
                                                                                M, N, kPad));
  if (cudaGetLastError() != cudaSuccess) return 3;
  return 0;
}

// Reads the device launch counter after draining g_stream. Returns 0 on success.
extern "C" int fcuda_v41_fp4_launch_count(unsigned long long *out) {
  if (!out) return 2;
  cudaError_t e = cudaStreamSynchronize(g_stream);
  if (e == cudaSuccess) e = cudaMemcpyFromSymbol(out, v41_fp4::g_v41_fp4_launches, sizeof(*out));
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 3;
  }
  return 0;
}

// Zeroes the device launch counter after draining g_stream. Returns 0 on success.
extern "C" int fcuda_v41_fp4_reset_count(void) {
  const unsigned long long zero = 0ull;
  cudaError_t e = cudaStreamSynchronize(g_stream);
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(v41_fp4::g_v41_fp4_launches, &zero, sizeof(zero));
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return 3;
  }
  return 0;
}
