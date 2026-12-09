// y[P,out] = x[P,in] @ W[out,in]^T, all row-major. Column-major cuBLAS recipe:
// treat row-major W[out,in] as col-major [in,out] (op=T), row-major X[P,in] as col-major
// [in,P] (op=N); the col-major out[out,P] result IS row-major Y[P,out]. Verified by index.
extern "C" void fcuda_matmul_f32(const float *dW, const float *dX, float *dY, int out, int in, int P) {
  const float alpha = 1.0f, beta = 0.0f;
  // F32 SGEMM. The F16 HGEMM peer below checks its status; this path historically did NOT, so a
  // failed launch (e.g. a cuBLAS/launch-config change on a new arch+toolkit pair — #972 first
  // surfaced on sm_80 / CUDA 13.0) left dY stale and the device output looked structurally wrong
  // (a non-block-aligned out dim came back short) with no diagnostic. Check + name the dims so the
  // next witness run pinpoints the failure instead of reporting silent garbage.
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  FCUDA_TS("cublas_sgemm", dim3(out, P), st = cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N,
              out, P, in,
              &alpha,
              dW, in,
              dX, in,
              &beta,
              dY, out));
  if (st != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "fak-cuda: cublasSgemm(out=%d,in=%d,P=%d) failed: %d\n", out, in, P, (int)st);
    // FAIL-SAFE (#972): a failed SGEMM leaves dY untouched, and dY is a RECYCLED pool buffer,
    // so a stale (smaller) prior allocation's content reads back as a plausible-but-wrong vector
    // (the "out=257 -> got 64" ghost the issue reports). Zero the full out*P result so a failed
    // launch yields an unambiguous all-zero vector the cosine/shape gate rejects deterministically,
    // never a short/garbage read that masquerades as a real result.
    FCUDA_TS("fill", dim3(0, 0), cudaMemsetAsync(dY, 0, (size_t)out * (size_t)P * sizeof(float), g_stream));
  }
}

// ---- fp16 compute path (#484): F16 weights + tensor-core HGEMM ------------------
// The first device backend ran F32 SGEMM only. fp16/tensor-cores is the precision axis toward
// llama.cpp throughput (bench_llamacpp.py measures F16). Weights are narrowed to __half at H2D
// (Caps.UploadDtype); the GEMM runs on tensor cores via cublasGemmEx with F32 accumulation, so
// the output stays f32 and the rest of the op chain is untouched. It is an Approx peer of the
// cpuref Reference (looser cosine gate than the Q8 lane — see cudaFP16CosineMin in cuda.go),
// NOT bit-identity.

// k_f32_to_f16 narrows a staged f32 buffer to F16, element-for-element (row-major upload).
__global__ void k_f32_to_f16(const float *src, __half *dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}
// Contiguous vec4 loads/stores adapted from llama.cpp, change
// reproduced in THIRD_PARTY_NOTICES.md ("llama.cpp").
// Fak specializes the conversion to F32 -> F16 and keeps the existing intrinsic,
// stream and profiler label. The transpose and compensated hi/lo paths are separate.
#include <stdint.h>
template <typename T> struct alignas(sizeof(T)*4) fak_f16_cvt_vec4 { T v[4]; };

__global__ void k_f32_to_f16_vec4(const float *src, __half *dst, int n4) {
  const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
  if (i >= n4) return;
  const fak_f16_cvt_vec4<float> x = reinterpret_cast<const fak_f16_cvt_vec4<float> *>(src)[i];
  fak_f16_cvt_vec4<__half> y;
#pragma unroll
  for (int j = 0; j < 4; ++j) y.v[j] = __float2half(x.v[j]);
  reinterpret_cast<fak_f16_cvt_vec4<__half> *>(dst)[i] = y;
}

static void launch_f32_to_f16(const float *src, __half *dst, int n) {
  // Both consumers own separate input/output allocations. Leave irregular counts
  // or unaligned views on the original scalar path; no vector read crosses a tail.
  if (n > 0 && n % 4 == 0 &&
      reinterpret_cast<uintptr_t>(src) % alignof(fak_f16_cvt_vec4<float>) == 0 &&
      reinterpret_cast<uintptr_t>(dst) % alignof(fak_f16_cvt_vec4<__half>) == 0) {
    const int n4 = n / 4;
    FCUDA_TS("k_f32_to_f16", (n4 + 255) / 256, k_f32_to_f16_vec4<<<(n4 + 255) / 256, 256, 0, g_stream>>>(src, dst, n4));
    return;
  }
  FCUDA_TS("k_f32_to_f16", (n + 255) / 256, k_f32_to_f16<<<(n + 255) / 256, 256, 0, g_stream>>>(src, dst, n));
}

extern "C" void fcuda_f32_to_f16(void *dDstHalf, const float *dSrc, int n) {
  launch_f32_to_f16(dSrc, (__half *)dDstHalf, n);
}

// k_f32_to_f16_T narrows AND transpose-repacks a row-major f32 weight [out,in] into a
// column-major F16 weight [out,in]: dst[o + i*out] = (half)src[o*in + i]. This is the `Layout`
// repack at H2D — the ColMajor weight is laid out once at upload so the HGEMM reads it with
// op_N instead of transposing per call. Indexed by the SOURCE element s = o*in + i.
__global__ void k_f32_to_f16_T(const float *src, __half *dst, int out, int in) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= out * in) return;
  int o = s / in, i = s % in;
  dst[o + (size_t)i * out] = __float2half(src[s]);
}
extern "C" void fcuda_f32_to_f16_T(void *dDstHalf, const float *dSrc, int out, int in) {
  int total = out * in;
  FCUDA_TS("k_f32_to_f16_T", (total + 255) / 256, k_f32_to_f16_T<<<(total + 255) / 256, 256, 0, g_stream>>>(dSrc, (__half *)dDstHalf, out, in));
}

// fcuda_matmul_f16: Y[P,out] = X[P,in] @ W[out,in]^T on tensor cores. W is resident __half;
// X (f32) is converted to __half in a pooled scratch; cublasGemmEx accumulates in F32 and
// writes f32 Y. The column-major recipe mirrors fcuda_matmul_f32:
//   colMajor==0 (row-major W [out,in]):  op_T on A, lda=in  (W treated as col-major [in,out]).
//   colMajor!=0 (W repacked col-major):  op_N on A, lda=out (W IS col-major [out,in]).
// Both yield C col-major [out,P] == row-major Y[P,out] (ldc=out), B = X col-major [in,P] (ldb=in).
// fcuda_matmul_f16_status is fcuda_matmul_f16 with the cuBLAS status propagated to the caller.
// Returns 0 on success, else the cublasStatus_t of the failing call (CUBLAS_STATUS_ALLOC_FAILED
// when the X scratch allocation fails). Every path frees the scratch. Callers that must not
// publish an unwritten Y (the V4.1 prefill panel) use this variant.
extern "C" int fcuda_matmul_f16_status(const void *dWhalf, const float *dX, float *dY,
                                       int out, int in, int P, int colMajor) {
  const __half *A = (const __half *)dWhalf;
  __half *dXh = (__half *)fcuda_malloc((size_t)P * in * sizeof(__half));
  if (!dXh) return (int)CUBLAS_STATUS_ALLOC_FAILED;
  launch_f32_to_f16(dX, dXh, P * in);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st;
  if (colMajor) {
    FCUDA_TS("cublas_gemm_ex", dim3(out, P), st = cublasGemmEx(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, out, P, in,
                      &alpha, A, CUDA_R_16F, out, dXh, CUDA_R_16F, in,
                      &beta, dY, CUDA_R_32F, out,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  } else {
    FCUDA_TS("cublas_gemm_ex", dim3(out, P), st = cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, out, P, in,
                      &alpha, A, CUDA_R_16F, in, dXh, CUDA_R_16F, in,
                      &beta, dY, CUDA_R_32F, out,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  if (st != CUBLAS_STATUS_SUCCESS) fprintf(stderr, "fak-cuda: cublasGemmEx(HGEMM) failed: %d\n", (int)st);
  fcuda_free(dXh);
  return st == CUBLAS_STATUS_SUCCESS ? 0 : (int)st;
}

extern "C" void fcuda_matmul_f16(const void *dWhalf, const float *dX, float *dY,
                                 int out, int in, int P, int colMajor) {
  (void)fcuda_matmul_f16_status(dWhalf, dX, dY, out, in, P, colMajor);
}

// ---- native quantized device GEMM (#485): Q8_0 + Q4_K, no dequant-to-f32 --------
// The weight stays NARROW in VRAM (int8 codes / Q4_K super-block bytes) and the GEMM
// consumes it directly — no dequant-to-f32 round trip, so the VRAM/bandwidth win the
// quantized format buys is kept. Both are Approx peers of the cpuref Reference (per-dtype
// recorded cosine floors in cuda.go: cudaQ8CosineMin tighter than cudaQ4KCosineMin), NOT
// bit-identity. The activation arrives f32-resident; the kernels quantize (Q8_0) or
// dequant-fuse (Q4_K) on device, accumulate in F32, and write f32 Y so the rest of the op
// chain (RMSNorm/RoPE/SwiGLU/Attention) stays f32 and unchanged.

// q8round_dev reproduces cpuref q8round byte-for-byte: truncate toward zero, then round the
// fractional part half-away-from-zero, clamp to [-127,127]. The on-device activation quant
// must round the SAME way the cpuref reference does so the int8 lane stays tight to f32.
__device__ signed char q8round_dev(float x) {
  int t = (int)x; // C cast truncates toward zero, like Go int32(x)
  float f = x - (float)t;
  if (f >= 0.5f) t++;
  else if (f <= -0.5f) t--;
  if (t > 127) return 127;
  if (t < -127) return -127;
  return (signed char)t;
}

// The block-32 maximum follows the llama.cpp block-32 max reduction at
// Copyright (c) 2023-2026 The ggml authors. The full permission notice is
// retained in THIRD_PARTY_NOTICES.md ("llama.cpp").
// Only the max reduction is borrowed: Fak's float scales and q8round_dev stay.
static __device__ __forceinline__ float q8_activation_warp_max(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, 32));
  }
  return x;
}

// k_q8_quant_act quantizes the f32 activation X[P,in] to Q8_0 ON DEVICE: per block of `block`
// elements, d = amax/127 and code = q8round(x/d) — exactly cpuref quantizeVecQ8. One block per
// (row t, block b). Block-32 uses one full warp; other widths retain the shared reduction.
__global__ void k_q8_quant_act(const float *X, signed char *qX, float *xScale,
                               int P, int in, int block) {
  int b = blockIdx.x, t = blockIdx.y;
  int nblk = in / block;
  if (t >= P || b >= nblk) return;
  const float *xb = X + (size_t)t * in + (size_t)b * block;
  if (block == 32 && blockDim.x == 32) {
    // Retain the old neutral-zero input treatment, including all-NaN -> amax 0.
    // The old second warp contributed only zero; every lane here participates.
    float a = 0.f;
    a = fmaxf(a, fabsf(xb[threadIdx.x]));
    a = q8_activation_warp_max(a);
    float d = a / 127.f;
    if (threadIdx.x == 0) xScale[(size_t)t * nblk + b] = d;
    float inv = d > 0.f ? 1.f / d : 0.f;
    signed char *qb = qX + (size_t)t * in + (size_t)b * block;
    qb[threadIdx.x] = d > 0.f ? q8round_dev(xb[threadIdx.x] * inv) : (signed char)0;
    return;
  }
  __shared__ float red[64];
  float a = 0.f;
  for (int i = threadIdx.x; i < block; i += blockDim.x) a = fmaxf(a, fabsf(xb[i]));
  red[threadIdx.x] = a;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
    __syncthreads();
  }
  float d = red[0] / 127.f;
  if (threadIdx.x == 0) xScale[(size_t)t * nblk + b] = d;
  float inv = d > 0.f ? 1.f / d : 0.f;
  signed char *qb = qX + (size_t)t * in + (size_t)b * block;
  for (int i = threadIdx.x; i < block; i += blockDim.x)
    qb[i] = d > 0.f ? q8round_dev(xb[i] * inv) : (signed char)0;
}

// k_q8_gemm: Y[t,o] = Σ_b (Σ_i qW[o,b,i]·qX[t,b,i]) · dW[o,b] · dX[t,b]. One warp owns
// each output row. Its lanes distribute quant blocks, use signed DP4A for the integer dot, then
// reduce through shuffle instructions. Eight independent rows per CUDA block keep the SM occupied
// without the former per-row shared-memory reduction and its eight block-wide barriers.
__global__ void k_q8_gemm(const signed char *__restrict__ W, const float *__restrict__ Wscale,
                          const signed char *__restrict__ qX, const float *__restrict__ xScale,
                          float *__restrict__ Y, int out, int in, int P, int block) {
  int warps = blockDim.x >= 32 ? (blockDim.x >> 5) : 1;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * warps + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o >= out || t >= P || block <= 0) return;

  int nblk = in / block;
  const signed char *__restrict__ wrow = W + (size_t)o * (size_t)in;
  const float *__restrict__ wsc = Wscale + (size_t)o * (size_t)nblk;
  const signed char *__restrict__ xrow = qX + (size_t)t * (size_t)in;
  const float *__restrict__ xsc = xScale + (size_t)t * (size_t)nblk;

  float sum = 0.0f;
  if (block == 32 && ((((uintptr_t)wrow | (uintptr_t)xrow) & 15u) == 0u)) {
    int b = lane;
    for (; b + 32 < nblk; b += 64) {
      const int4 *wb0 = (const int4 *)(wrow + ((size_t)b << 5));
      const int4 *xb0 = (const int4 *)(xrow + ((size_t)b << 5));
      int4 w0a = wb0[0];
      int4 w0b = wb0[1];
      int4 x0a = xb0[0];
      int4 x0b = xb0[1];
      float ws0 = wsc[b];
      float xs0 = xsc[b];

      int b1 = b + 32;
      const int4 *wb1 = (const int4 *)(wrow + ((size_t)b1 << 5));
      const int4 *xb1 = (const int4 *)(xrow + ((size_t)b1 << 5));
      int4 w1a = wb1[0];
      int4 w1b = wb1[1];
      int4 x1a = xb1[0];
      int4 x1b = xb1[1];
      float ws1 = wsc[b1];
      float xs1 = xsc[b1];

      int acc0 = 0;
      acc0 = __dp4a(w0a.x, x0a.x, acc0);
      acc0 = __dp4a(w0a.y, x0a.y, acc0);
      acc0 = __dp4a(w0a.z, x0a.z, acc0);
      acc0 = __dp4a(w0a.w, x0a.w, acc0);
      acc0 = __dp4a(w0b.x, x0b.x, acc0);
      acc0 = __dp4a(w0b.y, x0b.y, acc0);
      acc0 = __dp4a(w0b.z, x0b.z, acc0);
      acc0 = __dp4a(w0b.w, x0b.w, acc0);
      sum += (float)acc0 * ws0 * xs0;

      int acc1 = 0;
      acc1 = __dp4a(w1a.x, x1a.x, acc1);
      acc1 = __dp4a(w1a.y, x1a.y, acc1);
      acc1 = __dp4a(w1a.z, x1a.z, acc1);
      acc1 = __dp4a(w1a.w, x1a.w, acc1);
      acc1 = __dp4a(w1b.x, x1b.x, acc1);
      acc1 = __dp4a(w1b.y, x1b.y, acc1);
      acc1 = __dp4a(w1b.z, x1b.z, acc1);
      acc1 = __dp4a(w1b.w, x1b.w, acc1);
      sum += (float)acc1 * ws1 * xs1;
    }
    for (; b < nblk; b += 32) {
      const int4 *wb = (const int4 *)(wrow + ((size_t)b << 5));
      const int4 *xb = (const int4 *)(xrow + ((size_t)b << 5));
      int4 wa = wb[0];
      int4 wbv = wb[1];
      int4 xa = xb[0];
      int4 xbv = xb[1];
      int acc = 0;
      acc = __dp4a(wa.x, xa.x, acc);
      acc = __dp4a(wa.y, xa.y, acc);
      acc = __dp4a(wa.z, xa.z, acc);
      acc = __dp4a(wa.w, xa.w, acc);
      acc = __dp4a(wbv.x, xbv.x, acc);
      acc = __dp4a(wbv.y, xbv.y, acc);
      acc = __dp4a(wbv.z, xbv.z, acc);
      acc = __dp4a(wbv.w, xbv.w, acc);
      sum += (float)acc * wsc[b] * xsc[b];
    }
  } else {
    int n4 = block >> 2;
    for (int b = lane; b < nblk; b += 32) {
      const signed char *wbc = wrow + (size_t)b * (size_t)block;
      const signed char *xbc = xrow + (size_t)b * (size_t)block;
      int acc = 0;
      if (((block & 3) == 0) && ((((uintptr_t)wbc | (uintptr_t)xbc) & 3u) == 0u)) {
        const int *wb = (const int *)wbc;
        const int *xb = (const int *)xbc;
        for (int i = 0; i < n4; ++i) {
          acc = __dp4a(wb[i], xb[i], acc);
        }
      } else {
        for (int i = 0; i < block; ++i) {
          acc += (int)wbc[i] * (int)xbc[i];
        }
      }
      sum += (float)acc * wsc[b] * xsc[b];
    }
  }

#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
  }
  if (lane == 0) Y[(size_t)t * (size_t)out + (size_t)o] = sum;
}

__global__ void k_q8_gemm_f32x(const signed char *__restrict__ W, const float *__restrict__ Wscale,
                               const float *__restrict__ X, float *__restrict__ Y,
                               int out, int in, int P, int block) {
  int warps = blockDim.x >= 32 ? (blockDim.x >> 5) : 1;
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * warps + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o >= out || t >= P || block <= 0) return;

  int nblk = in / block;
  const signed char *__restrict__ wrow = W + (size_t)o * (size_t)in;
  const float *__restrict__ wsc = Wscale + (size_t)o * (size_t)nblk;
  const float *__restrict__ xrow = X + (size_t)t * (size_t)in;

  float sum = 0.0f;
  int k = 0;
  if (block == 32 &&
      ((((uintptr_t)wrow & 3u) == 0u) && (((uintptr_t)xrow & 15u) == 0u))) {
    int in_vec = in & ~127;
    int lane_blk = lane >> 3;
    for (; k < in_vec; k += 128) {
      unsigned int u4 = ((const unsigned int *)(wrow + (size_t)k))[lane];
      float4 x4 = ((const float4 *)(xrow + (size_t)k))[lane];
      int w0 = (int)(signed char)(u4 & 0xffu);
      int w1 = (int)(signed char)((u4 >> 8) & 0xffu);
      int w2 = (int)(signed char)((u4 >> 16) & 0xffu);
      int w3 = (int)(signed char)(u4 >> 24);
      float dot = fmaf((float)w0, x4.x,
                  fmaf((float)w1, x4.y,
                  fmaf((float)w2, x4.z, (float)w3 * x4.w)));
      sum = fmaf(dot, wsc[(k >> 5) + lane_blk], sum);
    }
  }
  for (int i = k + lane; i < in; i += 32) {
    sum = fmaf((float)wrow[i] * wsc[i / block], xrow[i], sum);
  }

#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, delta);
  }
  if (lane == 0) Y[(size_t)t * (size_t)out + (size_t)o] = sum;
}

// k_q8_gemm_rowtile is the prompt-panel Q8_0 GEMM (block 32 only). Each warp owns
// kQ8TileOuts outputs and up to kQ8TileRows rows, so one weight-block load feeds every row of
// the tile. Every (t,o) keeps k_q8_gemm's arithmetic exactly: lane L takes blocks
// b = L, L+32, ...; acc is the exact integer dot; sum += (float)acc * wsc[b] * xsc[b] in that
// order. The 32 lane partials are then summed in __shfl_down's grouping (16, 8, 4, 2, 1),
// replayed in shared memory by one lane per (t,o). The output is bitwise k_q8_gemm's.
constexpr int kQ8TileRows = 8;
constexpr int kQ8TileOuts = 4;
constexpr int kQ8TileWarps = 8;
__global__ void __launch_bounds__(kQ8TileWarps * 32)
k_q8_gemm_rowtile(const signed char *__restrict__ W, const float *__restrict__ Wscale,
                  const signed char *__restrict__ qX, const float *__restrict__ xScale,
                  float *__restrict__ Y, int out, int in, int P, int rowsPerTile) {
  constexpr int R = kQ8TileRows, O = kQ8TileOuts, K = R * O;
  static_assert(K == 32, "one lane replays the reduction of one (row, output) partial");
  __shared__ float part[kQ8TileWarps][K][33];
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int t0 = blockIdx.x * rowsPerTile;
  int o0 = (blockIdx.y * kQ8TileWarps + warp) * O;
  if (o0 >= out || t0 >= P) return;
  int rows = min(rowsPerTile, P - t0);
  int nblk = in >> 5;
  const signed char *wrow[O];
  const float *wsc[O];
#pragma unroll
  for (int j = 0; j < O; ++j) {
    int o = min(o0 + j, out - 1);
    wrow[j] = W + (size_t)o * in;
    wsc[j] = Wscale + (size_t)o * nblk;
  }
  const signed char *xrows = qX + (size_t)t0 * in;
  const float *xsc = xScale + (size_t)t0 * nblk;
  float sum[O][R];
#pragma unroll
  for (int j = 0; j < O; ++j)
#pragma unroll
    for (int r = 0; r < R; ++r) sum[j][r] = 0.f;
  for (int b = lane; b < nblk; b += 32) {
    int4 wlo[O], whi[O];
    float ws[O];
#pragma unroll
    for (int j = 0; j < O; ++j) {
      const int4 *wb = (const int4 *)(wrow[j] + ((size_t)b << 5));
      wlo[j] = wb[0];
      whi[j] = wb[1];
      ws[j] = wsc[j][b];
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) {
        const int4 *xb = (const int4 *)(xrows + (size_t)r * in + ((size_t)b << 5));
        int4 xlo = xb[0], xhi = xb[1];
        float xs = xsc[(size_t)r * nblk + b];
#pragma unroll
        for (int j = 0; j < O; ++j) {
          int acc = 0;
          acc = __dp4a(wlo[j].x, xlo.x, acc);
          acc = __dp4a(wlo[j].y, xlo.y, acc);
          acc = __dp4a(wlo[j].z, xlo.z, acc);
          acc = __dp4a(wlo[j].w, xlo.w, acc);
          acc = __dp4a(whi[j].x, xhi.x, acc);
          acc = __dp4a(whi[j].y, xhi.y, acc);
          acc = __dp4a(whi[j].z, xhi.z, acc);
          acc = __dp4a(whi[j].w, xhi.w, acc);
          sum[j][r] += (float)acc * ws[j] * xs;
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < O; ++j)
#pragma unroll
    for (int r = 0; r < R; ++r) part[warp][r * O + j][lane] = sum[j][r];
  __syncwarp();
  const float *v = part[warp][lane];
  float a[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) a[i] = v[i] + v[i + 16];
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = a[i] + a[i + 8];
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = a[i] + a[i + 4];
  a[0] = a[0] + a[2];
  a[1] = a[1] + a[3];
  int r = lane / O, j = lane - r * O;
  if (r < rows && o0 + j < out) Y[(size_t)(t0 + r) * out + o0 + j] = a[0] + a[1];
}

// Persistent Q8 activation-quantization scratch (#969), grown ONCE and reused like g_attn_scratch.
// The per-call fcuda_malloc/fcuda_free pair tripped graph capture: the pooled allocator misses
// (-> cudaMalloc) the first time a given size class is requested, and Q8 GEMV is the decode hot
// path captured into the graph, so a fresh size class mid-capture crashed replay. Two static
// buffers sized to the largest (P*in)/(P*nblk) ever seen, reused across calls — safe because
// g_stream serializes calls and each quant-then-GEMM writes-then-reads its scratch within one call.
static signed char *g_q8_qX = nullptr;
static int g_q8_qX_cap = 0; // bytes
static float *g_q8_xScale = nullptr;
static int g_q8_xScale_cap = 0; // floats
// A failed retirement leaves ownership uncertain. Preserve its pointer and
// ledger entry, and refuse all later uses (including smaller shapes) until exit.
#define FCUDA_Q8_SCRATCH_RETIRE_FAILED_BASE 92000
static int g_q8_scratch_retire_status = 0;
// q8_quant_rows grows the activation scratch, then quantizes every row of X on its own. Returns 0
// or an allocation/retirement failure or immediate CUDA launch error. Callers must not
// submit a dependent GEMM when activation quantization failed to launch.
static int q8_quant_rows(const float *dX, int in, int P, int block) {
#ifdef FAK_CUDA_V41_CHECKED_STREAM
  if (v41_candidates_stream_uncertain()) return 90003;
#endif
  if (g_q8_scratch_retire_status) return g_q8_scratch_retire_status;
  int nblk = in / block;
  int needQX = P * in;          // int8 activation codes
  int needScale = P * nblk;     // per-block act scales (floats)
  if (needQX > g_q8_qX_cap) {
    if (g_q8_qX) {
      const cudaError_t retired = cudaFree(g_q8_qX);
      if (retired != cudaSuccess) {
        g_q8_scratch_retire_status = FCUDA_Q8_SCRATCH_RETIRE_FAILED_BASE + (int)retired;
        return g_q8_scratch_retire_status;
      }
      fak_alloc_untrack(g_q8_qX);
    }
    g_q8_qX = nullptr;
    g_q8_qX_cap = 0;
    if (cudaMalloc(&g_q8_qX, (size_t)needQX) != cudaSuccess || !g_q8_qX) {
      g_q8_qX = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    fak_alloc_track(g_q8_qX, FAK_ALLOC_ACTIVATIONS_SCRATCH, FAK_ALLOC_DEVICE_LOCAL,
                    FAK_ALLOC_SITE("q8-activation-codes"), (size_t)needQX);
    g_q8_qX_cap = needQX;
  }
  if (needScale > g_q8_xScale_cap) {
    if (g_q8_xScale) {
      const cudaError_t retired = cudaFree(g_q8_xScale);
      if (retired != cudaSuccess) {
        g_q8_scratch_retire_status = FCUDA_Q8_SCRATCH_RETIRE_FAILED_BASE + (int)retired;
        return g_q8_scratch_retire_status;
      }
      fak_alloc_untrack(g_q8_xScale);
    }
    g_q8_xScale = nullptr;
    g_q8_xScale_cap = 0;
    if (cudaMalloc(&g_q8_xScale, (size_t)needScale * sizeof(float)) != cudaSuccess || !g_q8_xScale) {
      g_q8_xScale = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    fak_alloc_track(g_q8_xScale, FAK_ALLOC_ACTIVATIONS_SCRATCH, FAK_ALLOC_DEVICE_LOCAL,
                    FAK_ALLOC_SITE("q8-activation-scales"), (size_t)needScale * sizeof(float));
    g_q8_xScale_cap = needScale;
  }
  const int quant_threads = block == 32 ? 32 : 64;
  FCUDA_TS("k_q8_quant_act", dim3(nblk, P), k_q8_quant_act<<<dim3(nblk, P), quant_threads, 0, g_stream>>>(dX, g_q8_qX, g_q8_xScale, P, in, block));
  return (int)cudaGetLastError();
}
// q8_rows_matmul is the per-row Q8_0 GEMM: each activation row is quantized on its own and
// each (row, output) dot runs the same k_q8_gemm warp sum whatever P is, so a row's result is
// bitwise the P=1 decode GEMV's. Propagates scratch and immediate launch errors.
static int q8_rows_matmul(const int8_t *dCodes, const float *dScales, const float *dX,
                          float *dY, int out, int in, int P, int block) {
  int rc = q8_quant_rows(dX, in, P, block);
  if (rc != 0) return rc;
  if (P == 1 && fcuda_hotreload_try_q8_0_gemv(
      (const signed char *)dCodes, dScales, g_q8_qX, g_q8_xScale, dY, out, in, P, block)) {
    return 0;
  }
  FCUDA_TS("k_q8_gemm", dim3((out + 7) / 8, P), k_q8_gemm<<<dim3((out + 7) / 8, P), 256, 0, g_stream>>>((const signed char *)dCodes, dScales, g_q8_qX, g_q8_xScale,
                                                dY, out, in, P, block));
  return (int)cudaGetLastError();
}
// fcuda_q8_matmul_rows_f32 is the BitExact prompt-panel GEMM: every row bitwise the P=1 decode
// GEMV for every P. Block-32 weights with 16-byte aligned codes run k_q8_gemm_rowtile over
// balanced tiles of at most kQ8TileRows rows; anything else runs k_q8_gemm itself. It precedes
// fcuda_q8_matmul_f32 because the latter delegates its P>=128 panels here.
extern "C" int fcuda_q8_matmul_rows_f32(const int8_t *dCodes, const float *dScales, const float *dX,
                                        float *dY, int out, int in, int P, int block) {
  if (!dCodes || !dScales || !dX || !dY || out <= 0 || in <= 0 || P <= 0 || P > 65535 ||
      block <= 0 || in % block != 0 || P > INT_MAX / in) return -1;
  int outGroups = (out + kQ8TileWarps * kQ8TileOuts - 1) / (kQ8TileWarps * kQ8TileOuts);
  if (block != 32 || ((uintptr_t)dCodes & 15) != 0 || outGroups > 65535)
    return q8_rows_matmul(dCodes, dScales, dX, dY, out, in, P, block);
  int rc = q8_quant_rows(dX, in, P, block);
  if (rc != 0) return rc;
  int tiles = (P + kQ8TileRows - 1) / kQ8TileRows;
  int rowsPerTile = (P + tiles - 1) / tiles;
  FCUDA_TS("k_q8_gemm_rowtile", dim3(tiles, outGroups), k_q8_gemm_rowtile<<<dim3(tiles, outGroups), kQ8TileWarps * 32, 0, g_stream>>>(
      (const signed char *)dCodes, dScales, g_q8_qX, g_q8_xScale, dY, out, in, P, rowsPerTile));
  return (int)cudaGetLastError();
}
extern "C" int fcuda_q8_matmul_f32(const int8_t *dCodes, const float *dScales, const float *dX,
                                   float *dY, int out, int in, int P, int block) {
  if (P > 1 && fcuda_hotreload_try_q8_0_mmq_prefill(
      (const signed char *)dCodes, dScales, dX, dY, out, in, P, block)) {
    return 0;
  }
#ifdef FAK_CUDA_Q8_MMQ_PREFILL
  // Qualification only: never touches the BitExact rows entry point.
  const char *prefill_arm = getenv("FAK_CUDA_Q8_PREFILL");
  if (prefill_arm && strcmp(prefill_arm, "mmq") == 0) {
    const int status = fcuda_q8_mmq_matmul(dCodes, dScales, dX, dY, out, in, P, block);
    if (status != FCUDA_Q8_MMQ_REFUSED) return status;
  }
#endif
  // FAK_CUDA_Q8_SMALLP=rowtile sends small batched-decode panels to the bit-identical
  // rowtile GEMM, which loads each weight block once per tile of rows instead of per row.
  static const int smallp_rowtile = [] {
    const char *v = getenv("FAK_CUDA_Q8_SMALLP");
    return v && strcmp(v, "rowtile") == 0;
  }();
  if (P > 1 && P < 128 && !(smallp_rowtile && P >= 2)) {
#ifdef FAK_CUDA_V41_CHECKED_STREAM
    if (v41_candidates_stream_uncertain()) return 90003;
#endif
    if (!dCodes || !dScales || !dX || !dY || out <= 0 || in <= 0 || block <= 0 || in % block != 0)
      return -1;
    FCUDA_TS("k_q8_gemm_f32x", dim3((out + 7) / 8, P),
             k_q8_gemm_f32x<<<dim3((out + 7) / 8, P), 256, 0, g_stream>>>(
                 (const signed char *)dCodes, dScales, dX, dY, out, in, P, block));
    return (int)cudaGetLastError();
  }
  if (P < 128 && !(smallp_rowtile && P >= 2)) return q8_rows_matmul(dCodes, dScales, dX, dY, out, in, P, block);
  if (P < 128) return fcuda_q8_matmul_rows_f32(dCodes, dScales, dX, dY, out, in, P, block);
  // no longer serves prefill panels. Every panel row now runs the per-row BitExact lane: the
  // rowtile panel GEMM when its contract holds (block 32, 16-byte aligned codes, bounded output
  // groups), the plain per-row GEMM otherwise - neither dequants the weight or allocates a
  // weight-sized f32/fp16 image. A -1 refusal means the shape left that lane's argument bounds
  // (P > 65535 or an int overflow guard); only there does the retired dequant arm remain as a
  // last-resort fallback, so ordinary GDN/attn-qk panels never reach it.
  const int rc = fcuda_q8_matmul_rows_f32(dCodes, dScales, dX, dY, out, in, P, block);
  if (rc != -1) return rc;
  return q8_dequant_sgemm(dCodes, dScales, dX, dY, out, in, P, block);
}

// getScaleMinK4_dev reproduces the GGUF loader's getScaleMinK4 (internal/ggufload) bit-for-bit:
// the 6-bit (scale,min) for the j-th 32-elem sub-block, unpacked from the 12 packed scale bytes.
__device__ void getScaleMinK4_dev(int j, const unsigned char *q, unsigned char *sc, unsigned char *mn) {
  if (j < 4) {
    *sc = q[j] & 63;
    *mn = q[j + 4] & 63;
  } else {
    *sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
    *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

__global__ void k_q4k_coeffs(const unsigned char *Q4K, float2 *coeff, int out, int in) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int nsb = in / 256;
  int total = out * nsb * 8;
  if (i >= total) return;
  int group = i & 7;
  int block = i >> 3;
  const unsigned char *blk = Q4K + (size_t)block * 144;
  unsigned char sc, mn;
  getScaleMinK4_dev(group, blk + 4, &sc, &mn);
  float d = __half2float(*(const __half *)blk);
  float dmin = __half2float(*(const __half *)(blk + 2));
  coeff[i] = make_float2(d * (float)sc, dmin * (float)mn);
}

__global__ void k_q4k_dequant_transient(const unsigned char *Q4K, float *W, int out, int in) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int total = out * in;
  if (i >= total) return;
  int o = i / in, k = i % in;
  int sb = k / 256, group = (k % 256) / 32, lane = k & 31;
  const unsigned char *blk = Q4K + ((size_t)o * (in / 256) + sb) * 144;
  float d = __half2float(*(const __half *)blk), dm = __half2float(*(const __half *)(blk + 2));
  unsigned char sc, mn; getScaleMinK4_dev(group, blk + 4, &sc, &mn);
  unsigned char packed = blk[16 + (group >> 1) * 32 + lane];
  int q = (group & 1) ? packed >> 4 : packed & 15;
  W[i] = d * (float)sc * (float)q - dm * (float)mn;
}

// Retain the original dequant expression and compiler contraction policy,
// then split its F32 result without a weight-sized F32 allocation (#14097).
// Finite half-scale * six-bit scale * four-bit code products fit in F32.
__global__ void k_q4k_dequant_split(const unsigned char *Q4K, __half *hi, __half *lo, int out, int in) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int total = out * in;
  if (i >= total) return;
  int o = i / in, k = i % in;
  int sb = k / 256, group = (k % 256) / 32, lane = k & 31;
  const unsigned char *blk = Q4K + ((size_t)o * (in / 256) + sb) * 144;
  float d = __half2float(*(const __half *)blk), dm = __half2float(*(const __half *)(blk + 2));
  unsigned char sc, mn; getScaleMinK4_dev(group, blk + 4, &sc, &mn);
  unsigned char packed = blk[16 + (group >> 1) * 32 + lane];
  int q = (group & 1) ? packed >> 4 : packed & 15;
  float value = d * (float)sc * (float)q - dm * (float)mn;
  __half h = __float2half_rn(value);
  hi[i] = h;
  lo[i] = __float2half_rn(__fsub_rn(value, __half2float(h)));
}

// k_q4k_gemm: four warps cooperate on each output row. Each warp owns a disjoint stride of
// 256-value super-blocks, preserving the exact f32-dequantized dot while exposing the short Qwen
// hidden-width K loop to the GPU. Two rows per block retain 256-thread occupancy; only the four
// warp totals cross shared memory at the final row reduction.
__global__ void k_q4k_gemm(const unsigned char *Q4K, const float2 *coeff, const float *X, float *Y, int out, int in, int P) {
  constexpr int warps_per_row = 4;
  constexpr int rows_per_block = 2;
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int row_warp = warp & (warps_per_row - 1);
  int row = warp / warps_per_row;
  int o = blockIdx.x * rows_per_block + row;
  int t = blockIdx.y;
  bool active = o < out && t < P;
  int nsb = in / 256;
  const unsigned char *wrow = active ? Q4K + (size_t)o * nsb * 144 : Q4K;
  const float *xrow = active ? X + (size_t)t * in : X;
  float sum = 0.f;
  if (active) {
    for (int sb = row_warp; sb < nsb; sb += warps_per_row) {
      const unsigned char *blk = wrow + (size_t)sb * 144;
      const unsigned char *q = blk + 16;
      const float2 *cb = coeff + ((size_t)o * nsb + sb) * 8;
      const float *xb = xrow + (size_t)sb * 256;
#pragma unroll
      for (int group = 0; group < 8; group++) {
        int qi = (group >> 1) * 32 + lane;
        unsigned char packed = q[qi];
        int code = (group & 1) ? (packed >> 4) : (packed & 0x0f);
        float2 c = cb[group];
        float xval = xb[group * 32 + lane];
        // Dequantize before accumulation: split FMAs leave rounding residue
        // even when the scale/code and minimum cancel to an exact zero weight.
        float w = c.x * (float)code - c.y;
        sum = fmaf(w, xval, sum);
      }
    }
  }
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
  __shared__ float row_sums[rows_per_block][warps_per_row];
  if (lane == 0) row_sums[row][row_warp] = sum;
  __syncthreads();
  if (active && row_warp == 0 && lane == 0) {
    float total = row_sums[row][0];
#pragma unroll
    for (int i = 1; i < warps_per_row; ++i) total += row_sums[row][i];
    Y[(size_t)t * out + o] = total;
  }
}

// k_q4k_gemm_panel reuses each dequantized Q4_K lane across a short token panel. Prefill
// otherwise rereads the same weight row once per token; keeping four token accumulators in each
// lane trades registers for a 4x reduction in weight traffic while preserving f32 dequantization.
template <int token_tile>
__global__ void k_q4k_gemm_panel(const unsigned char *Q4K, const float *X, float *Y,
                                 int out, int in, int P) {
  int lane = threadIdx.x;
  int o = blockIdx.x;
  int token0 = blockIdx.y * token_tile;
  int nsb = in / 256;
  const unsigned char *wrow = Q4K + (size_t)o * nsb * 144;
  float sums[token_tile] = {};
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 144;
    float d = __half2float(*(const __half *)(blk));
    float dmin = __half2float(*(const __half *)(blk + 2));
    const unsigned char *scales = blk + 4;
    const unsigned char *q = blk + 16;
#pragma unroll
    for (int group = 0; group < 8; ++group) {
      unsigned char sc, mn;
      getScaleMinK4_dev(group, scales, &sc, &mn);
      int qi = (group >> 1) * 32 + lane;
      unsigned char packed = q[qi];
      int code = (group & 1) ? (packed >> 4) : (packed & 0x0f);
      float w = d * (float)sc * (float)code - dmin * (float)mn;
      int k = sb * 256 + group * 32 + lane;
#pragma unroll
      for (int j = 0; j < token_tile; ++j) {
        int token = token0 + j;
        if (token < P) sums[j] = fmaf(w, X[(size_t)token * in + k], sums[j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < token_tile; ++j) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
      sums[j] += __shfl_down_sync(0xffffffff, sums[j], delta);
    if (lane == 0 && token0 + j < P) Y[(size_t)(token0 + j) * out + o] = sums[j];
  }
}

// Bounded Q4 decode coefficient cache (#raider-kv-sizing-footprint): the P<4 decode GEMV reads
// a per-tensor f32 table (d*sc, dmin*mn per 32-elem group - 0.444x the tensor's packed Q4_K
// bytes). The pre-fix cache raw-cudaMalloc'd one table per distinct weight pointer and held it
// until the pointer itself was freed: an unbounded ~6.5-7 GiB steady-state resident derivative
// on Qwen3.8-27B-class models (vs llama.cpp's in-register scales) that pushed post-load free
// VRAM under the ~653 MiB request-admission bar. This replaces it with a FIXED-SIZE RING ARENA:
// one cudaMalloc of kQ4CoeffArenaBytes, minted into FIFO from the front when the ring laps.
// Under the serve decode pattern - every resident Q4_K tensor touched exactly once per token,
// in fixed layer order - FIFO recycles exactly the LRU entry, so hot tensors keep their tables
// and only the cold tail re-mints.
//
// In-flight safety: everything runs on g_stream, so a re-mint kernel enqueued NOW executes after
// every k_q4k_gemm that read the table being overwritten - stream ordering IS the
// pointer-lifetime guard; no cudaFree/cudaMalloc ever touches the hot path (both implicitly
// serialize the device, see the g_pool comment above), which also keeps the captured decode
// graph allocation-free. Retained entries stay byte-identical: the mint kernel is unchanged and
// deterministic over the immutable packed super-blocks.
constexpr size_t kQ4CoeffArenaBytes = 2ull << 30; // 2 GiB: clears the ~653 MiB post-load-free bar
                                                  // with margin while dropping the old ~6.5-7 GiB
                                                  // steady state by >= ~4 GiB
struct q4_coeff_cache_entry {
  const uint8_t *q;   // weight pointer key
  float2 *coeff;      // table base inside the arena
  int out;            // rows
  int in;             // cols
  int device;         // owning CUDA device
  size_t len;         // absolute region length in the ring
  bool alive;         // false => weight freed; region reserved until the ring laps it
};
static constexpr int kQ4CoeffSlots = 512;
static q4_coeff_cache_entry g_q4_coeff_cache[kQ4CoeffSlots];
static int g_q4_coeff_head = 0;   // slot of the window front (oldest region)
static int g_q4_coeff_n = 0;      // regions in the live window (alive + dead)
static float2 *g_q4_coeff_arena = nullptr;
static size_t g_q4_coeff_cap = 0; // actual arena size after alloc fallback
static size_t g_q4_coeff_cursor = 0; // absolute next-mint position (monotonic)
static size_t g_q4_coeff_span = 0;   // cursor - window front; always <= cap
static inline int q4_coeff_slot(int k) { return (g_q4_coeff_head + k) % kQ4CoeffSlots; }
static void q4_coeff_pop_front() {
  int s = g_q4_coeff_head;
  g_q4_coeff_span -= g_q4_coeff_cache[s].len;
  g_q4_coeff_cache[s] = {};
  g_q4_coeff_head = (s + 1) % kQ4CoeffSlots;
  --g_q4_coeff_n;
}
// q4_coeff_cache_evict drops the LIVE entry for a freed weight pointer (fcuda_free /
// fcuda_free_on call it before releasing the source bytes). The region stays reserved until the
// ring naturally laps it - keeping the live window contiguous is what lets future mints never
// alias a live table - but lookup stops returning it immediately.
static void q4_coeff_cache_evict(const void *q) {
  int device = 0;
  CK(cudaGetDevice(&device));
  for (int k = 0; k < g_q4_coeff_n; ++k) {
    q4_coeff_cache_entry &entry = g_q4_coeff_cache[q4_coeff_slot(k)];
    if (!entry.alive || entry.q != q || entry.device != device) continue;
    entry.alive = false;
    return;
  }
}
static bool q4_coeff_arena_ready() {
  if (g_q4_coeff_arena) return true;
  if (g_capture_open) {
    fprintf(stderr, "fak-cuda: q4 coeff arena needed during graph capture\n");
    return false;
  }
  size_t want = kQ4CoeffArenaBytes;
  for (int attempt = 0; attempt < 3 && !g_q4_coeff_arena; ++attempt) {
    if (cudaMalloc((void **)&g_q4_coeff_arena, want) == cudaSuccess) {
      g_q4_coeff_cap = want;
      fak_alloc_track(g_q4_coeff_arena, FAK_ALLOC_Q4_COEFF_CACHE, FAK_ALLOC_DEVICE_LOCAL,
                      FAK_ALLOC_SITE("q4-coeff-ring-arena"), want);
      break;
    }
    g_q4_coeff_arena = nullptr;
    want >>= 1;
    if (want < (512ull << 20)) want = 512ull << 20;
  }
  if (!g_q4_coeff_arena) fprintf(stderr, "fak-cuda: q4 coeff arena alloc failed\n");
  return g_q4_coeff_arena != nullptr;
}
static float2 *q4_coeffs_for(const uint8_t *q, int out, int in) {
  int device = 0;
  CK(cudaGetDevice(&device));
  for (int k = 0; k < g_q4_coeff_n; ++k) {
    q4_coeff_cache_entry &entry = g_q4_coeff_cache[q4_coeff_slot(k)];
    if (entry.alive && entry.q == q && entry.out == out && entry.in == in && entry.device == device)
      return entry.coeff;
  }
  if (!q4_coeff_arena_ready()) return nullptr;
  size_t n = (size_t)out * (in / 256) * 8;
  size_t bytes = n * sizeof(float2);
  if (bytes > g_q4_coeff_cap) {
    fprintf(stderr, "fak-cuda: q4 coeff table exceeds arena\n");
    return nullptr;
  }
  // Recycle from the front until the new region fits. The front region is the oldest: any kernel
  // that read its table was enqueued on g_stream before this mint, so the overwrite stream-orders
  // after every in-flight reader - no live table is ever evicted mid-batch.
  // A mint is one contiguous kernel write, not a modulo-wrapped byte range.
  // Charge end padding to the preceding region so it remains reserved until
  // FIFO eviction removes that region (including a dead last region).
  const size_t offset = g_q4_coeff_cursor % g_q4_coeff_cap;
  if (bytes > g_q4_coeff_cap - offset) {
    const size_t padding = g_q4_coeff_cap - offset;
    // Keep span and each region length <= cap before adding padding. This also
    // avoids overflowing size_t in the reservation accounting.
    while (g_q4_coeff_n > 0 && g_q4_coeff_span > g_q4_coeff_cap - padding)
      q4_coeff_pop_front();
    if (g_q4_coeff_n > 0) {
      g_q4_coeff_cache[q4_coeff_slot(g_q4_coeff_n - 1)].len += padding;
      g_q4_coeff_span += padding;
    }
    // The fixed/fallback arena capacities are powers of two, so unsigned
    // cursor wrap preserves this aligned physical offset.
    g_q4_coeff_cursor += padding;
  }
  while (g_q4_coeff_n == kQ4CoeffSlots || bytes > g_q4_coeff_cap - g_q4_coeff_span)
    q4_coeff_pop_front();
  // Fail closed on any bookkeeping drift: a mint is one contiguous kernel write, so its physical
  // offset plus length must stay inside the arena. The reservation above keeps this structurally
  // true; the check turns a future accounting regression into a refused mint instead of an
  // out-of-bounds device write. A refusal launches nothing, so the same-stream overwrite ordering
  // of every already-enqueued reader is untouched.
  const size_t phys = g_q4_coeff_cursor % g_q4_coeff_cap;
  if (phys + bytes > g_q4_coeff_cap) {
    fprintf(stderr, "fak-cuda: q4 coeff ring physical bound violated: offset=%zu bytes=%zu cap=%zu\n",
            phys, bytes, g_q4_coeff_cap);
    return nullptr;
  }
  // All ring bookkeeping is in BYTES; the arena base is cudaMalloc-aligned (>= 256 B) and every
  // table length is a multiple of 64 B, so each region start stays float2-aligned.
  float2 *coeff = reinterpret_cast<float2 *>(reinterpret_cast<char *>(g_q4_coeff_arena) + phys);
  FCUDA_TS("k_q4k_coeffs", (n + 255) / 256, k_q4k_coeffs<<<(n + 255) / 256, 256, 0, g_stream>>>(q, coeff, out, in));
  int s = q4_coeff_slot(g_q4_coeff_n);
  g_q4_coeff_cache[s] = {q, coeff, out, in, device, bytes, true};
  ++g_q4_coeff_n;
  g_q4_coeff_span += bytes;
  g_q4_coeff_cursor += bytes;
  return coeff;
}

// g_q4k_prefill_arm is the P>=128 Q4_K GEMM arm the Go side resolved from FAK_CUDA_Q4K_PREFILL
// (cuda_backend.h): 0 compensated, 1 mmq, 2 experimental fp8lt. Any other arm returns
// FCUDA_Q4K_PREFILL_ARM_REFUSED. The mmq arm also serves FCUDA_Q4K_MMQ_MIN_COLS <= P < 128.
#define FCUDA_Q4K_PREFILL_ARM_REFUSED 80003
// FCUDA_Q4K_MMQ_MIN_COLS is the smallest P below 128 the mmq arm takes (cudaQ4KMMQMinCols in Go);
// smaller panels and decode keep k_q4k_gemm / k_q4k_gemm_panel.
#define FCUDA_Q4K_MMQ_MIN_COLS 8
static int g_q4k_prefill_arm = 0;
extern "C" void fcuda_set_q4k_prefill_arm(int arm) { g_q4k_prefill_arm = arm; }
// g_q4k_decode_arm is the P<4 Q4_K GEMV arm the Go side resolved from FAK_CUDA_Q4K_DECODE:
// 0 f32 (k_q4k_gemm, f32 activation), 1 mmvq (llama.cpp q8_1 DP4A, cuda/q4k_mmvq.cuh, default).
static int g_q4k_decode_arm = 1;
extern "C" void fcuda_set_q4k_decode_arm(int arm) { g_q4k_decode_arm = arm; }
extern "C" int fcuda_get_q4k_decode_arm(void) { return g_q4k_decode_arm; }
static int fcuda_q4k_fp8lt_matmul(const uint8_t *, const float *, float *, int, int, int);

extern "C" int fcuda_q4k_matmul_f32(const uint8_t *dQ4K, const float *dX, float *dY,
                                    int out, int in, int P) {
  if (P > 1 && fcuda_hotreload_try_q4k_mmq_prefill((const unsigned char *)dQ4K, dX, dY, out, in, P)) {
    return 0;
  }
  if (P >= 128) {
    if (g_q4k_prefill_arm == 1) return fcuda_q4k_mmq_matmul(dQ4K, dX, dY, out, in, P);
    if (g_q4k_prefill_arm == 2) return fcuda_q4k_fp8lt_matmul(dQ4K, dX, dY, out, in, P);
    if (g_q4k_prefill_arm != 0) return FCUDA_Q4K_PREFILL_ARM_REFUSED;
    size_t wn = (size_t)out * in, xn = (size_t)P * in;
    FP16CompensatedScratch scratch;
    const int scratch_status = fp16_compensated_scratch(wn, xn, &scratch);
    if (scratch_status != 0) return scratch_status;
    __half *wHi = scratch.ptr[0], *wLo = scratch.ptr[1], *xHi = scratch.ptr[2], *xLo = scratch.ptr[3];
    FCUDA_TS("k_q4k_dequant_split", (wn + 255) / 256, k_q4k_dequant_split<<<(wn + 255) / 256, 256, 0, g_stream>>>(
        (const unsigned char *)dQ4K, wHi, wLo, out, in));
    FCUDA_TS("k_fp16_split", (xn + 255) / 256, k_fp16_split<<<(xn + 255) / 256, 256, 0, g_stream>>>(dX, xHi, xLo, xn));
    const int gemm_status = fp16_compensated_gemm(wHi, wLo, xHi, xLo, dY, out, in, P);
    const int release_status = fp16_compensated_release(&scratch);
    return gemm_status != 0 ? gemm_status : release_status;
  }
  // Small panels may use the panel kernel only after a certified pre-attempt decline.
  // Preserve attempted CUDA and scratch failures; never overwrite them with panel success.
  if (g_q4k_prefill_arm == 1 && P >= FCUDA_Q4K_MMQ_MIN_COLS) {
    const int status = fcuda_q4k_mmq_matmul(dQ4K, dX, dY, out, in, P);
    if (status != FCUDA_Q4K_MMQ_REFUSED) return status;
  }
  if (P < 4) {
    if (P == 1 && fcuda_hotreload_active(FCUDA_HR_Q4K_GEMV)) {
      float2 *coeff = q4_coeffs_for(dQ4K, out, in);
      if (!coeff) return FCUDA_SCRATCH_ALLOC_FAILED;
      if (fcuda_hotreload_try_q4k_gemv((const unsigned char *)dQ4K, coeff, dX, dY, out, in, P)) {
        return 0;
      }
    }
    if (g_q4k_decode_arm == 1) return fcuda_q4k_mmvq_matmul(dQ4K, dX, dY, out, in, P);
    float2 *coeff = q4_coeffs_for(dQ4K, out, in);
    if (!coeff) return FCUDA_SCRATCH_ALLOC_FAILED;
    FCUDA_TS("k_q4k_gemm", dim3((out + 1) / 2, P), k_q4k_gemm<<<dim3((out + 1) / 2, P), 256, 0, g_stream>>>(
        (const unsigned char *)dQ4K, coeff, dX, dY, out, in, P));
    return 0;
  }
  constexpr int token_tile = 4;
  FCUDA_TS("k_q4k_gemm_panel", dim3(out, (P + token_tile - 1) / token_tile), k_q4k_gemm_panel<token_tile><<<dim3(out, (P + token_tile - 1) / token_tile), 32, 0, g_stream>>>(
      (const unsigned char *)dQ4K, dX, dY, out, in, P));
  return 0;
}

// k_q2_0_gemm: Y[t,o] = Σ_b (Σ_{i in block} tern(o,b,i)·X[t,b·block+i]) · Wscale[o,b], where
// each weight is a PACKED TERNARY code — 2 bits, 4 per byte, LSB-first, decoding u∈{0,1,2}
// to t=u-1∈{-1,0,+1} (the packed-ternary Q2_0 format, issue #4872). The weight is NEVER
// expanded to f32/f16 in VRAM: the kernel reads one code byte, unpacks the signed indicator,
// and accumulates X directly (a select/add, not a multiply), folding one f32 block scale at
// block end — the same per-block scheme as cpuref q2RowDot (only the reduction order differs,
// which is what makes the device lane Approx, not Reference). One block per (o,t); threads
// stride the ternary blocks; a shared-memory tree reduces the partials. in must divide block.
__global__ void k_q2_0_gemm(const unsigned char *Codes, const float *Wscale,
                            const float *X, float *Y, int out, int in, int P, int block) {
  int o = blockIdx.x, t = blockIdx.y;
  if (o >= out || t >= P) return;
  int nblk = in / block;
  int rowBytes = in / 4; // 2-bit codes, 4 per byte
  const unsigned char *crow = Codes + (size_t)o * rowBytes;
  const float *wsc = Wscale + (size_t)o * nblk;
  const float *xrow = X + (size_t)t * in;
  __shared__ float red[256];
  float local = 0.f;
  for (int b = threadIdx.x; b < nblk; b += blockDim.x) {
    int off = b * block;
    float s = 0.f;
    for (int i = 0; i < block; i++) {
      int gi = off + i;
      int code = (int)((crow[gi >> 2] >> ((gi & 3) * 2)) & 0x3) - 1; // {-1,0,+1}
      s += (float)code * xrow[gi];
    }
    local += s * wsc[b];
  }
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) Y[(size_t)t * out + o] = red[0];
}

extern "C" void fcuda_q2_0_matmul_f32(const uint8_t *dCodes, const float *dScales,
                                      const float *dX, float *dY, int out, int in, int P,
                                      int block) {
  FCUDA_TS("k_q2_0_gemm", dim3(out, P), k_q2_0_gemm<<<dim3(out, P), 256, 0, g_stream>>>(
      (const unsigned char *)dCodes, dScales, dX, dY, out, in, P, block));
}

// Reference-order NVFP4 W4A16 path. This is intentionally one thread per output:
// it preserves the CPU oracle's serial K reduction while keeping the packed E2M1
// weights and E4M3FN block scales resident. It is a correctness baseline, not a
// tensor-core performance claim. X must be finite and remain finite after BF16 RNE;
// preserving stream asynchrony means this ABI does not scan device data first.
static __device__ __forceinline__ float nv4_bf16_rne(float x) {
  uint32_t bits = __float_as_uint(x);
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return __uint_as_float(bits & 0xffff0000u);
}

static __device__ __forceinline__ float nv4_e2m1(uint32_t nib) {
  const uint32_t sign = (nib & 0x8u) << 28;
  const uint32_t e = (nib >> 1) & 0x3u;
  const uint32_t m = nib & 0x1u;
  const uint32_t mag = e ? (((e + 126u) << 23) | (m << 22))
                         : (m ? 0x3f000000u : 0u);
  return __uint_as_float(sign | mag);
}

static __device__ __forceinline__ float nv4_e4m3fn(uint32_t b) {
  const uint32_t sign = (b & 0x80u) << 24;
  const uint32_t e = (b >> 3) & 0x0fu;
  const uint32_t m = b & 0x07u;
  uint32_t mag;
  if (e != 0u) {
    mag = ((e + 120u) << 23) | (m << 20);
  } else {
    mag = __float_as_uint(__fmul_rn((float)m, 0.001953125f));
  }
  return __uint_as_float(sign | mag);
}

__global__ void k_nvfp4_w4a16_f32(const uint8_t *Packed, const uint8_t *Scales,
                                  const float *X, float *Y, int out, int in,
                                  int P, float globalScale) {
  const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t outputs = (size_t)P * (size_t)out;
  if (index >= outputs) return;

  const int o = (int)(index % (size_t)out);
  const int p = (int)(index / (size_t)out);
  const uint8_t *wrow = Packed + (size_t)o * (size_t)in / 2u;
  const uint8_t *srow = Scales + (size_t)o * (size_t)(in / 16);
  const float *xrow = X + (size_t)p * (size_t)in;

  float sum = 0.0f;
  for (int k = 0; k < in; ++k) {
    const uint8_t pair = wrow[k >> 1];
    const uint32_t nib = (k & 1) ? (uint32_t)(pair >> 4) : (uint32_t)(pair & 0x0fu);
    const float weight = __fmul_rn(nv4_e2m1(nib), nv4_e4m3fn(srow[k >> 4]));
    const float product = __fmul_rn(weight, nv4_bf16_rne(xrow[k]));
    sum = __fadd_rn(sum, product);
  }
  Y[index] = __fmul_rn(sum, globalScale);
}

extern "C" int fcuda_nvfp4_w4a16_split_f32(const uint8_t *dPacked, const uint8_t *dScales,
                                            const float *dX, float *dY, int out, int in,
                                            int P, float globalScale) {
  if (!dPacked || !dScales || !dX || !dY || out <= 0 || in <= 0 || P <= 0 || (in & 15) != 0 ||
      globalScale < 0.0f || !isfinite(globalScale))
    return (int)cudaErrorInvalidValue;
  const size_t outputs = (size_t)P * (size_t)out;
  const size_t blocks = (outputs + 255u) / 256u;
  if (blocks > (size_t)UINT_MAX) return (int)cudaErrorInvalidConfiguration;
  FCUDA_TS("k_nvfp4_w4a16_f32", (unsigned int)blocks, k_nvfp4_w4a16_f32<<<(unsigned int)blocks, 256, 0, g_stream>>>(
      dPacked, dScales, dX, dY, out, in, P, globalScale));
  return (int)cudaGetLastError();
}

extern "C" int fcuda_nvfp4_w4a16_f32(const uint8_t *dPayload, const float *dX,
                                      float *dY, int out, int in, int P,
                                      float globalScale) {
  if (!dPayload || out <= 0 || in <= 0) return (int)cudaErrorInvalidValue;
  return fcuda_nvfp4_w4a16_split_f32(dPayload, dPayload + (size_t)out * (size_t)in / 2u,
                                     dX, dY, out, in, P, globalScale);
}

// Q5_K/Q6_K resident dequant-fused GEMV/panel. One warp computes one output row
// for each token in the tile, reusing the packed weight loads across four tokens
// during prefill. Each accumulator keeps the original GEMV expression, K order
// and warp shuffle reduction; no activation quantization or wide weight scratch.
// token_tile=1 keeps the decode/small-batch route. The tail predicate is uniform
// within each warp, including partial output blocks, so full-mask shuffles are safe.
template <int token_tile>
__global__ void k_q5k_gemm(const unsigned char *W, const float *X, float *Y,
                           int out, int in, int P) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int token0 = blockIdx.y * token_tile;
  if (o >= out || token0 >= P) return;

  int nsb = in / 256;
  float sums[token_tile] = {};
  const unsigned char *wr = W + (size_t)o * nsb * 176;
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *b = wr + (size_t)sb * 176;
    float d = __half2float(*(const __half *)b);
    float dm = __half2float(*(const __half *)(b + 2));
    const unsigned char *sc = b + 4;
    const unsigned char *qh = b + 16;
    const unsigned char *ql = b + 48;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      unsigned char scale, mn;
      getScaleMinK4_dev(g, sc, &scale, &mn);
      int pair = g >> 1;
      int q = (g & 1) ? (ql[pair * 32 + lane] >> 4)
                      : (ql[pair * 32 + lane] & 15);
      if (qh[lane] & (1u << g)) q += 16;
#pragma unroll
      for (int j = 0; j < token_tile; ++j) {
        if (token0 + j >= P) continue;
        const float *xb = X + (size_t)(token0 + j) * in + (size_t)sb * 256;
        sums[j] += (d * (float)scale * (float)q - dm * (float)mn) * xb[g * 32 + lane];
      }
    }
  }
#pragma unroll
  for (int j = 0; j < token_tile; ++j) {
#pragma unroll
    for (int z = 16; z; z >>= 1)
      sums[j] += __shfl_down_sync(0xffffffff, sums[j], z);
    if (lane == 0 && token0 + j < P) Y[(size_t)(token0 + j) * out + o] = sums[j];
  }
}

struct q6k_sb_regs {
  unsigned char ql0, ql1, ql2, ql3;
  unsigned char qh0, qh1;
  signed char sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
  unsigned short d_bits;
};

static __device__ __forceinline__ unsigned short q6k_load_u16_safe(const unsigned char *p, bool aligned2) {
  if (aligned2) return *(const unsigned short *)p;
  return (unsigned short)((unsigned int)p[0] | ((unsigned int)p[1] << 8));
}

static __device__ __forceinline__ q6k_sb_regs q6k_load_sb(
    const unsigned char *__restrict__ blk, int lane, int is, bool aligned2) {
  q6k_sb_regs r;
  r.ql0 = blk[lane];
  r.ql1 = blk[32 + lane];
  r.ql2 = blk[64 + lane];
  r.ql3 = blk[96 + lane];
  r.qh0 = blk[128 + lane];
  r.qh1 = blk[160 + lane];
  const signed char *sc = (const signed char *)(blk + 192) + is;
  r.sc0 = sc[0];
  r.sc1 = sc[2];
  r.sc2 = sc[4];
  r.sc3 = sc[6];
  r.sc4 = sc[8];
  r.sc5 = sc[10];
  r.sc6 = sc[12];
  r.sc7 = sc[14];
  r.d_bits = q6k_load_u16_safe(blk + 208, aligned2);
  return r;
}

static __device__ __forceinline__ float q6k_accum_sb(q6k_sb_regs r, const float *sx, float sum) {
  float d = __half2float(__ushort_as_half(r.d_bits));
  int q0 = ((int)(r.ql0 & 15u) | (((int)(r.qh0 & 3u)) << 4)) - 32;
  int q1 = ((int)(r.ql1 & 15u) | (((int)((r.qh0 >> 2) & 3u)) << 4)) - 32;
  int q2 = ((int)(r.ql0 >> 4) | (((int)((r.qh0 >> 4) & 3u)) << 4)) - 32;
  int q3 = ((int)(r.ql1 >> 4) | (((int)((r.qh0 >> 6) & 3u)) << 4)) - 32;
  int q4 = ((int)(r.ql2 & 15u) | (((int)(r.qh1 & 3u)) << 4)) - 32;
  int q5 = ((int)(r.ql3 & 15u) | (((int)((r.qh1 >> 2) & 3u)) << 4)) - 32;
  int q6 = ((int)(r.ql2 >> 4) | (((int)((r.qh1 >> 4) & 3u)) << 4)) - 32;
  int q7 = ((int)(r.ql3 >> 4) | (((int)((r.qh1 >> 6) & 3u)) << 4)) - 32;
  sum = fmaf((d * (float)r.sc0) * (float)q0, sx[0], sum);
  sum = fmaf((d * (float)r.sc1) * (float)q1, sx[32], sum);
  sum = fmaf((d * (float)r.sc2) * (float)q2, sx[64], sum);
  sum = fmaf((d * (float)r.sc3) * (float)q3, sx[96], sum);
  sum = fmaf((d * (float)r.sc4) * (float)q4, sx[128], sum);
  sum = fmaf((d * (float)r.sc5) * (float)q5, sx[160], sum);
  sum = fmaf((d * (float)r.sc6) * (float)q6, sx[192], sum);
  sum = fmaf((d * (float)r.sc7) * (float)q7, sx[224], sum);
  return sum;
}

template <int token_tile>
__global__ void k_q6k_gemm(const unsigned char *W, const float *X, float *Y,
                           int out, int in, int P) {
  if constexpr (token_tile == 1) {
    if (out <= 0 || in <= 0 || P <= 0) return;
    int t = (int)blockIdx.y;
    if (t >= P) return;

    int bdim = (int)blockDim.x;
    int warps = bdim >= 32 ? (bdim >> 5) : 1;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int is = lane >> 4;
    int o = (int)blockIdx.x * warps + warp;
    int nsb = in / 256;
    bool active = (o < out) && (warp < warps);

    const unsigned char *__restrict__ wr = active ? (W + (size_t)o * (size_t)nsb * 210u) : W;
    const float *__restrict__ xrow = X + (size_t)t * (size_t)in;
    bool aligned2 = (((uintptr_t)W & 1u) == 0u);
    bool fast_x = (bdim >= 64) && (((uintptr_t)xrow & 15u) == 0u);

    __shared__ float4 sX4[2][64];
    float sum = 0.0f;

    if (nsb > 0) {
      if (fast_x) {
        const float4 *x4 = (const float4 *)xrow;
        if (tid < 64) sX4[0][tid] = x4[tid];
        q6k_sb_regs cur_r;
        if (active) cur_r = q6k_load_sb(wr, lane, is, aligned2);
        __syncthreads();

        int cur = 0;
        for (int sb = 0; sb < nsb; ++sb) {
          bool has_next = (sb + 1 < nsb);
          float4 nxt_x;
          q6k_sb_regs nxt_r;
          if (has_next) {
            if (tid < 64) nxt_x = x4[(size_t)(sb + 1) * 64u + (size_t)tid];
            if (active) nxt_r = q6k_load_sb(wr + (size_t)(sb + 1) * 210u, lane, is, aligned2);
          }

          if (active) {
            sum = q6k_accum_sb(cur_r, (const float *)sX4[cur] + lane, sum);
          }

          if (has_next) {
            cur ^= 1;
            if (tid < 64) sX4[cur][tid] = nxt_x;
            if (active) cur_r = nxt_r;
            __syncthreads();
          }
        }
      } else {
        int cur = 0;
        for (int sb = 0; sb < nsb; ++sb) {
          float *sxf = (float *)sX4[cur];
          const float *xb = xrow + (size_t)sb * 256u;
          for (int i = tid; i < 256; i += bdim) sxf[i] = xb[i];
          __syncthreads();

          if (active) {
            q6k_sb_regs r = q6k_load_sb(wr + (size_t)sb * 210u, lane, is, aligned2);
            sum = q6k_accum_sb(r, sxf + lane, sum);
          }
          cur ^= 1;
        }
      }
    }

    if (active) {
#pragma unroll
      for (int z = 16; z > 0; z >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, z);
      }
      if (lane == 0) Y[(size_t)t * (size_t)out + (size_t)o] = sum;
    }
    return;
  }

  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int token0 = blockIdx.y * token_tile;
  if (o >= out || token0 >= P) return;

  int nsb = in / 256;
  float sums[token_tile] = {};
  const unsigned char *wr = W + (size_t)o * nsb * 210;
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *b = wr + (size_t)sb * 210;
    const unsigned char *ql = b;
    const unsigned char *qh = b + 128;
    const signed char *sc = (const signed char *)(b + 192);
    float d = __half2float(*(const __half *)(b + 208));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int qo = h * 64;
      int ho = h * 32;
      int so = h * 8;
      int base = h * 128;
      int is = lane >> 4;
      int q1 = (ql[qo + lane] & 15) | (((qh[ho + lane] >> 0) & 3) << 4);
      int q2 = (ql[qo + lane + 32] & 15) | (((qh[ho + lane] >> 2) & 3) << 4);
      int q3 = (ql[qo + lane] >> 4) | (((qh[ho + lane] >> 4) & 3) << 4);
      int q4 = (ql[qo + lane + 32] >> 4) | (((qh[ho + lane] >> 6) & 3) << 4);
#pragma unroll
      for (int j = 0; j < token_tile; ++j) {
        if (token0 + j >= P) continue;
        const float *xb = X + (size_t)(token0 + j) * in + (size_t)sb * 256;
        sums[j] += d * (float)sc[so + is] * (q1 - 32) * xb[base + lane];
        sums[j] += d * (float)sc[so + is + 2] * (q2 - 32) * xb[base + lane + 32];
        sums[j] += d * (float)sc[so + is + 4] * (q3 - 32) * xb[base + lane + 64];
        sums[j] += d * (float)sc[so + is + 6] * (q4 - 32) * xb[base + lane + 96];
      }
    }
  }
#pragma unroll
  for (int j = 0; j < token_tile; ++j) {
#pragma unroll
    for (int z = 16; z; z >>= 1)
      sums[j] += __shfl_down_sync(0xffffffff, sums[j], z);
    if (lane == 0 && token0 + j < P) Y[(size_t)(token0 + j) * out + o] = sums[j];
  }
}

extern "C" void fcuda_q5k_matmul_f32(const uint8_t *w, const float *x, float *y,
                                      int o, int i, int p) {
  if (p >= 4) {
    // Division-first ceil avoids overflowing p near the C ABI's int limit.
    int tiles = p / 4 + (p % 4 != 0);
    FCUDA_TS("k_q5k_gemm_panel", dim3((o + 7) / 8, tiles), k_q5k_gemm<4><<<dim3((o + 7) / 8, tiles), 256, 0, g_stream>>>(w, x, y, o, i, p));
    return;
  }
  FCUDA_TS("k_q5k_gemm", dim3((o + 7) / 8, p), k_q5k_gemm<1><<<dim3((o + 7) / 8, p), 256, 0, g_stream>>>(w, x, y, o, i, p));
}
extern "C" void fcuda_q6k_matmul_f32(const uint8_t *w, const float *x, float *y,
                                      int o, int i, int p) {
  if (p == 1 && fcuda_hotreload_try_q6k_lm_head((const unsigned char *)w, x, y, o, i, p)) {
    return;
  }
  if (p >= 4) {
    // Division-first ceil avoids overflowing p near the C ABI's int limit.
    int tiles = p / 4 + (p % 4 != 0);
    FCUDA_TS("k_q6k_gemm_panel", dim3((o + 7) / 8, tiles), k_q6k_gemm<4><<<dim3((o + 7) / 8, tiles), 256, 0, g_stream>>>(w, x, y, o, i, p));
    return;
  }
  FCUDA_TS("k_q6k_gemm", dim3((o + 7) / 8, p), k_q6k_gemm<1><<<dim3((o + 7) / 8, p), 256, 0, g_stream>>>(w, x, y, o, i, p));
}

// Host access is serialized by cudaMu, including the test-only count read.
static unsigned long long g_v41_q5k_shared_head_launches = 0;
extern "C" unsigned long long fcuda_v41_q5k_shared_head_launch_count(void) {
  return g_v41_q5k_shared_head_launches;
}
extern "C" int fcuda_v41_q5k_shared_head_f32(const uint8_t *w, const float *x, float *y,
                                               int o, int i, int p) {
  if (!w || !x || !y || o != 129280 || i != 5120 || p < 1 || p > 4)
    return (int)cudaErrorInvalidValue;
  if (p == 1) {
    FCUDA_TS("k_q5k_gemm", dim3((o + 7) / 8, 1),
             k_q5k_gemm<1><<<dim3((o + 7) / 8, 1), 256, 0, g_stream>>>(w, x, y, o, i, p));
  } else {
    FCUDA_TS("k_q5k_gemm_panel", dim3((o + 7) / 8, 1),
             k_q5k_gemm<4><<<dim3((o + 7) / 8, 1), 256, 0, g_stream>>>(w, x, y, o, i, p));
  }
  int rc = (int)cudaGetLastError();
  if (rc == 0) ++g_v41_q5k_shared_head_launches;
  return rc;
}


// Checked Q5/Q6 qualification adapter. The old void functions above remain the
// exact default/P>=4 ABI. One shared owner serves both new formats and never
// borrows the independent Q4 split-scratch loan.
static unsigned long long g_q56k_mmvq_launches[2] = {};
extern "C" int fcuda_q56k_mmvq_enabled(void) {
#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION
    return 1;
#else
    return 0;
#endif
}
extern "C" unsigned long long fcuda_q56k_mmvq_launch_count(int kind) {
    return kind == 5 || kind == 6 ? g_q56k_mmvq_launches[kind-5] : 0;
}
extern "C" int fcuda_q56k_mmvq_terminal(void) { return v41_candidates_stream_uncertain() ? 1 : 0; }
#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION
static fak_q4k_mmvq::block_q8_1 *g_q56k_mmvq_y = nullptr;
static void *g_q56k_mmvq_retained = nullptr; // terminal failed growth; never reused/reset
static size_t g_q56k_mmvq_capacity = 0;
static int q56k_mmvq_drain(int first) {
    const cudaError_t e = cudaStreamSynchronize(g_stream);
    if (e != cudaSuccess && !g_cuda_cleanup_status) g_cuda_cleanup_status = (int)e;
    return first != 0 ? first : (int)e;
}
static int q56k_mmvq_state(void) {
    if (!g_stream || v41_candidates_stream_uncertain()) return -75604;
    if (g_capture_open || g_q4k_qkv_async_pending != 0) return -75602;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cudaError_t e = cudaStreamIsCapturing(g_stream, &capture);
    if (e != cudaSuccess) return (int)e;
    if (capture != cudaStreamCaptureStatusNone) return -75602;
    int device = -1;
    e = cudaGetDevice(&device);
    if (e != cudaSuccess) return (int)e;
    if (device != 0) return -75605;
    cudaDeviceProp prop{};
    e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return (int)e;
    if (prop.major < 8) return -75605;
    return (int)cudaPeekAtLastError(); // preserve, never consume another launch's error
}
static int q56k_mmvq_extent(const void *p, size_t n, size_t align) {
    if (!p || (uintptr_t)p % align || n > UINTPTR_MAX-(uintptr_t)p || v41c_pending_contains(p)) return -75603;
    auto it = g_live.find((void *)p);
    auto panel = g_panel_live.find((void *)p);
    if ((it == g_live.end() || it->second < n) && (panel == g_panel_live.end() || panel->second < n)) return -75603;
    cudaPointerAttributes a{};
    cudaError_t e = cudaPointerGetAttributes(&a, p);
    if (e != cudaSuccess) return (int)e;
    return a.type == cudaMemoryTypeDevice && a.device == 0 ? 0 : -75603;
}
static bool q56k_mmvq_overlap(const void *a, size_t an, const void *b, size_t bn) {
    return (uintptr_t)a < (uintptr_t)b+bn && (uintptr_t)b < (uintptr_t)a+an;
}
#endif
// x==nullptr admits a weight/native state before a whole operation's future
// activations exist. Per-projection admission later supplies x and repeats it.
extern "C" int fcuda_q56k_mmvq_preflight(const uint8_t *w, const float *x, int out, int in, int p, int kind) {
#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION
    if (p >= 4) return 0;
    if (p < 1 || out <= 0 || in <= 0 || in % 256 || (kind != 5 && kind != 6) ||
        (int64_t)out*in > INT_MAX || (int64_t)p*in > INT_MAX || (int64_t)p*out > INT_MAX) return -75601;
    int rc = q56k_mmvq_state(); if (rc) return rc;
    const size_t wb = (size_t)out*(in/256)*(kind == 5 ? 176 : 210);
    rc = q56k_mmvq_extent(w, wb, kind == 5 ? 4 : 2); if (rc || !x) return rc;
    const size_t xb = (size_t)p*in*sizeof(float);
    rc = q56k_mmvq_extent(x, xb, alignof(float)); if (rc) return rc;
    return q56k_mmvq_overlap(w, wb, x, xb) ? -75603 : 0;
#else
    (void)w; (void)x; (void)out; (void)in; (void)p; (void)kind;
    return 0;
#endif
}
#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION
template <typename Dot>
static int q56k_mmvq_run(const uint8_t *w, const float *x, float *y, int out, int in, int p, int kind) {
    // The weight-only preflight API permits null future activations; execution
    // never does, even when called directly rather than through the Go gate.
    if (!x) return -75603;
    int rc = fcuda_q56k_mmvq_preflight(w, x, out, in, p, kind); if (rc) return rc;
    const size_t yb = (size_t)p*out*sizeof(float), xb = (size_t)p*in*sizeof(float);
    const size_t wb = (size_t)out*(in/256)*(kind == 5 ? 176 : 210);
    rc = q56k_mmvq_extent(y, yb, alignof(float)); if (rc) return rc;
    if (q56k_mmvq_overlap(y, yb, x, xb) || q56k_mmvq_overlap(y, yb, w, wb)) return -75603;
    const size_t need = (size_t)p*(in/32)*sizeof(fak_q4k_mmvq::block_q8_1);
    if (need > g_q56k_mmvq_capacity) {
        void *next = nullptr;
        const cudaError_t allocated = fcuda_alloc_status(cudaMalloc(&next, need));
        if (allocated != cudaSuccess || !next) {
            if (next) { g_q56k_mmvq_retained = next; if (!g_cuda_cleanup_status) g_cuda_cleanup_status = (int)allocated ? (int)allocated : (int)cudaErrorUnknown; }
            return allocated == cudaErrorMemoryAllocation || allocated == cudaSuccess ? FCUDA_SCRATCH_ALLOC_FAILED : (int)allocated;
        }
        fak_alloc_track(next, FAK_ALLOC_ACTIVATIONS_SCRATCH, FAK_ALLOC_DEVICE_LOCAL, FAK_ALLOC_SITE("q56k-mmvq-q8_1-activations"), need);
        if (g_q56k_mmvq_y) {
            const cudaError_t drained = cudaStreamSynchronize(g_stream);
            if (drained != cudaSuccess) {
                if (!g_cuda_cleanup_status) g_cuda_cleanup_status = (int)drained;
                g_q56k_mmvq_retained = next; return (int)drained;
            }
            const cudaError_t freed = cudaFree(g_q56k_mmvq_y);
            if (freed != cudaSuccess) {
                if (!g_cuda_cleanup_status) g_cuda_cleanup_status = (int)freed;
                g_q56k_mmvq_retained = next; return (int)freed;
            }
            fak_alloc_untrack(g_q56k_mmvq_y);
        }
        g_q56k_mmvq_y = (fak_q4k_mmvq::block_q8_1 *)next;
        g_q56k_mmvq_capacity = need;
    }
    dim3 qgrid(in/256, p);
    FCUDA_TS("quantize_q8_1", qgrid, {
        fak_q4k_mmvq::quantize_q8_1<<<qgrid,256,0,g_stream>>>(x,g_q56k_mmvq_y,in);
        rc = (int)cudaGetLastError();
    });
    if (rc) return q56k_mmvq_drain(rc);
    dim3 block(32,4), grid(out);
    switch (p) {
    case 1:
        FCUDA_TS("k_q56k_mmvq_gemv", grid, {
            fak_q4k_mmvq::mul_mat_vec_q<1,Dot><<<grid,block,0,g_stream>>>(w,g_q56k_mmvq_y,y,in,out);
            rc = (int)cudaGetLastError();
        }); break;
    case 2:
        grid.x = out/2 + out%2;
        FCUDA_TS("k_q56k_mmvq_gemv", grid, {
            fak_q4k_mmvq::mul_mat_vec_q<2,Dot><<<grid,block,0,g_stream>>>(w,g_q56k_mmvq_y,y,in,out);
            rc = (int)cudaGetLastError();
        }); break;
    default:
        grid.x = out/2 + out%2;
        FCUDA_TS("k_q56k_mmvq_gemv", grid, {
            fak_q4k_mmvq::mul_mat_vec_q<3,Dot><<<grid,block,0,g_stream>>>(w,g_q56k_mmvq_y,y,in,out);
            rc = (int)cudaGetLastError();
        }); break;
    }
    if (rc) return q56k_mmvq_drain(rc);
    ++g_q56k_mmvq_launches[kind-5]; // submitted, not a completion/quality claim
    return 0;
}
#endif
extern "C" int fcuda_q5k_matmul_checked_f32(const uint8_t *w, const float *x, float *y, int out, int in, int p) {
#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION
    if (p < 4) return q56k_mmvq_run<fak_q4k_mmvq::dot_q5>(w,x,y,out,in,p,5);
#endif
    fcuda_q5k_matmul_f32(w,x,y,out,in,p); return 0;
}
static int g_q6k_decode_arm = 0;
extern "C" void fcuda_set_q6k_decode_arm(int arm) { g_q6k_decode_arm = arm; }

extern "C" int fcuda_q6k_matmul_checked_f32(const uint8_t *w, const float *x, float *y, int out, int in, int p) {
    if (p == 1 && fcuda_hotreload_try_q6k_lm_head((const unsigned char *)w, x, y, out, in, p)) {
        return 0;
    }
#ifdef FAK_CUDA_Q56K_MMVQ_QUALIFICATION
    if (p < 4) return q56k_mmvq_run<fak_q4k_mmvq::dot_q6>(w,x,y,out,in,p,6);
#endif
    if (p < 4 && g_q6k_decode_arm == 1) {
        const int rc = fcuda_q6k_mmvq_matmul(w, x, y, out, in, p);
        if (rc == 0) return 0;
        if (rc != FCUDA_Q4K_MMVQ_REFUSED && rc != FCUDA_SCRATCH_ALLOC_FAILED) return rc;
    }
    fcuda_q6k_matmul_f32(w,x,y,out,in,p); return 0;
}

static bool kquant_prompt_rows_valid(const uint8_t *w, const float *x, float *y,
                                     int out, int in, int rows) {
    return w && x && y && out > 0 && in > 0 && in % 256 == 0 && rows > 0 &&
           out <= INT_MAX / in && rows <= INT_MAX / in && rows <= INT_MAX / out;
}

extern "C" int fcuda_q4k_matmul_rows_f32(const uint8_t *w, const float *x, float *y,
                                        int out, int in, int rows) {
    if (!kquant_prompt_rows_valid(w,x,y,out,in,rows)) return (int)cudaErrorInvalidValue;
    for (int row = 0; row < rows; ++row) {
        const int status = fcuda_q4k_matmul_f32(w,x+(size_t)row*in,y+(size_t)row*out,out,in,1);
        if (status != 0) return status;
    }
    return 0;
}

extern "C" int fcuda_q6k_matmul_rows_f32(const uint8_t *w, const float *x, float *y,
                                        int out, int in, int rows) {
    if (!kquant_prompt_rows_valid(w,x,y,out,in,rows)) return (int)cudaErrorInvalidValue;
    for (int row = 0; row < rows; ++row) {
        const int status = fcuda_q6k_matmul_checked_f32(w,x+(size_t)row*in,y+(size_t)row*out,out,in,1);
        if (status != 0) return status;
    }
    return 0;
}

// =================================================================================
// Q2_K Resident Dequant-Fused GEMV & Panel GEMM (sm_80/sm_89/sm_90, issue #11945)
// Super-block: 256 weights, 84 bytes (16 scales, 64 quants, 2 d, 2 dmin)
// =================================================================================

// k_q2k_dequant_transient: unpacks resident Q2_K weights to transient FP32 for Tensor Core GEMM (P >= 128).
__global__ void k_q2k_dequant_transient(const unsigned char *Q2K, float *W, int out, int in) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int total = out * in;
  if (i >= total) return;

  int o = i / in;
  int k = i % in;
  int sb = k / 256;
  int elem = k % 256;

  const unsigned char *blk = Q2K + ((size_t)o * (in / 256) + sb) * 84;
  float d = __half2float(*(const __half *)(blk + 80));
  float min = __half2float(*(const __half *)(blk + 82));

  int h = elem / 128;
  int rem = elem % 128;
  int j = rem / 32;
  int lane = rem % 32;
  int lane_half = lane >> 4;
  int is = h * 8 + 2 * j + lane_half;
  unsigned char sc = blk[is];
  float dl = d * (float)(sc & 0x0f);
  float ml = min * (float)(sc >> 4);

  unsigned char qb = blk[16 + h * 32 + lane];
  int code = (qb >> (2 * j)) & 3;

  W[i] = dl * (float)code - ml;
}

// Preserve the 84-byte Q2_K decode and contraction policy, but materialize
// only compensated half weights instead of an extra F32 image (#14097).
__global__ void k_q2k_dequant_split(const unsigned char *Q2K, __half *hi, __half *lo, int out, int in) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int total = out * in;
  if (i >= total) return;

  int o = i / in;
  int k = i % in;
  int sb = k / 256;
  int elem = k % 256;

  const unsigned char *blk = Q2K + ((size_t)o * (in / 256) + sb) * 84;
  float d = __half2float(*(const __half *)(blk + 80));
  float min = __half2float(*(const __half *)(blk + 82));

  int h = elem / 128;
  int rem = elem % 128;
  int j = rem / 32;
  int lane = rem % 32;
  int lane_half = lane >> 4;
  int is = h * 8 + 2 * j + lane_half;
  unsigned char sc = blk[is];
  float dl = d * (float)(sc & 0x0f);
  float ml = min * (float)(sc >> 4);

  unsigned char qb = blk[16 + h * 32 + lane];
  int code = (qb >> (2 * j)) & 3;

  float value = dl * (float)code - ml;
  __half hval = __float2half_rn(value);
  hi[i] = hval;
  lo[i] = __float2half_rn(__fsub_rn(value, __half2float(hval)));
}

// k_q2k_gemv: 1 warp (32 threads) per output row.
// 256 threads per block = 8 rows per block. Zero shared memory, warp shuffle reduction.
// sm_80/sm_89/sm_90 native execution eliminating CPU decode offload.
__global__ void k_q2k_gemv(const unsigned char *W, const float *X, float *Y,
                           int out, int in, int P) {
  int lane = threadIdx.x & 31;
  int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  int t = blockIdx.y;
  if (o >= out || t >= P) return;

  int nsb = in / 256;
  float sum = 0.f;
  const unsigned char *wrow = W + (size_t)o * nsb * 84;
  const float *xrow = X + (size_t)t * in;
  int lane_half = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31

  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 84;
    const unsigned char *scales = blk;
    const unsigned char *q = blk + 16;
    float d = __half2float(*(const __half *)(blk + 80));
    float min = __half2float(*(const __half *)(blk + 82));
    const float *xb = xrow + (size_t)sb * 256;

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      unsigned char qb = q[h * 32 + lane];
      int so = h * 8;
      int base = h * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        unsigned char sc = scales[so + 2 * j + lane_half];
        float dl = d * (float)(sc & 0x0f);
        float ml = min * (float)(sc >> 4);
        int code = (qb >> (2 * j)) & 3;
        float w = dl * (float)code - ml;
        sum = fmaf(w, xb[base + j * 32 + lane], sum);
      }
    }
  }

#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, delta);
  }
  if (lane == 0) {
    Y[(size_t)t * out + o] = sum;
  }
}

// k_q2k_gemm_panel: reuses resident Q2_K weights across token_tile tokens to amortize DRAM traffic.
template <int token_tile>
__global__ void k_q2k_gemm_panel(const unsigned char *W, const float *X, float *Y,
                                 int out, int in, int P) {
  int lane = threadIdx.x;
  int o = blockIdx.x;
  int token0 = blockIdx.y * token_tile;
  if (o >= out) return;

  int nsb = in / 256;
  const unsigned char *wrow = W + (size_t)o * nsb * 84;
  float sums[token_tile] = {0.f};
  int lane_half = lane >> 4;

  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 84;
    const unsigned char *scales = blk;
    const unsigned char *q = blk + 16;
    float d = __half2float(*(const __half *)(blk + 80));
    float min = __half2float(*(const __half *)(blk + 82));

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      unsigned char qb = q[h * 32 + lane];
      int so = h * 8;
      int base = sb * 256 + h * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        unsigned char sc = scales[so + 2 * j + lane_half];
        float dl = d * (float)(sc & 0x0f);
        float ml = min * (float)(sc >> 4);
        int code = (qb >> (2 * j)) & 3;
        float w = dl * (float)code - ml;
        int k = base + j * 32 + lane;
#pragma unroll
        for (int m = 0; m < token_tile; ++m) {
          int token = token0 + m;
          if (token < P) {
            sums[m] = fmaf(w, X[(size_t)token * in + k], sums[m]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < token_tile; ++m) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      sums[m] += __shfl_down_sync(0xffffffff, sums[m], delta);
    }
    if (lane == 0 && token0 + m < P) {
      Y[(size_t)(token0 + m) * out + o] = sums[m];
    }
  }
}

extern "C" void fcuda_q2k_gemv(const uint8_t *dQ2K, const float *dX, float *dY,
                               int out, int in, int P) {
  FCUDA_TS("k_q2k_gemv", dim3((out + 7) / 8, P), k_q2k_gemv<<<dim3((out + 7) / 8, P), 256, 0, g_stream>>>(
      (const unsigned char *)dQ2K, dX, dY, out, in, P));
}

extern "C" void fcuda_q2k_gemm_panel(const uint8_t *dQ2K, const float *dX, float *dY,
                                     int out, int in, int P) {
  constexpr int token_tile = 4;
  FCUDA_TS("k_q2k_gemm_panel", dim3(out, (P + token_tile - 1) / token_tile), k_q2k_gemm_panel<token_tile><<<dim3(out, (P + token_tile - 1) / token_tile), 32, 0, g_stream>>>(
      (const unsigned char *)dQ2K, dX, dY, out, in, P));
}

extern "C" int fcuda_q2k_matmul_f32(const uint8_t *dQ2K, const float *dX, float *dY,
                                    int out, int in, int P) {
#ifdef FAK_CUDA_Q2K_MMQ_PREFILL
  // Qualification-only opt-in; only pre-enqueue admission refusal can fall back.
  const char *prefill_arm = getenv("FAK_CUDA_Q2K_PREFILL");
  if (P >= 128 && prefill_arm && strcmp(prefill_arm, "mmq") == 0) {
    const int status = fcuda_q2k_mmq_matmul(dQ2K, dX, dY, out, in, P);
    if (status != FCUDA_Q2K_MMQ_REFUSED) return status;
  }
#endif
  if (P >= 128) {
    size_t wn = (size_t)out * in, xn = (size_t)P * in;
    FP16CompensatedScratch scratch;
    const int scratch_status = fp16_compensated_scratch(wn, xn, &scratch);
    if (scratch_status != 0) return scratch_status;
    __half *wHi = scratch.ptr[0], *wLo = scratch.ptr[1], *xHi = scratch.ptr[2], *xLo = scratch.ptr[3];
    FCUDA_TS("k_q2k_dequant_split", (wn + 255) / 256, k_q2k_dequant_split<<<(wn + 255) / 256, 256, 0, g_stream>>>(
        (const unsigned char *)dQ2K, wHi, wLo, out, in));
    FCUDA_TS("k_fp16_split", (xn + 255) / 256, k_fp16_split<<<(xn + 255) / 256, 256, 0, g_stream>>>(dX, xHi, xLo, xn));
    const int gemm_status = fp16_compensated_gemm(wHi, wLo, xHi, xLo, dY, out, in, P);
    const int release_status = fp16_compensated_release(&scratch);
    return gemm_status != 0 ? gemm_status : release_status;
  }
  if (P < 4) {
    fcuda_q2k_gemv(dQ2K, dX, dY, out, in, P);
    return 0;
  }
  fcuda_q2k_gemm_panel(dQ2K, dX, dY, out, in, P);
  return 0;
}
