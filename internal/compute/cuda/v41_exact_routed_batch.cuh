// SPDX-License-Identifier: Apache-2.0
// Batched bit-exact V4.1 routed SwiGLU + gather (ds41-g4-device-moe-sync-batch-20261130).
// Line-for-line port of internal/compute/v41_exact_routed_batch.go
// (V41ExactRoutedLane, V41ExactMulF32Bits). Every arithmetic step is integer,
// so --ftz/--use_fast_math/--fmad on this translation unit cannot change a bit.
// The SiLU is a host-built lookup (V41ExactSiLULUT) indexed by the BF16 gate.

#define FAK_V41X_MAX_PICKS 8
#define FAK_V41X_LUT_LIMIT 65536

struct fak_v41x_swiglu_args {
  const float *g[FAK_V41X_MAX_PICKS];
  const float *u[FAK_V41X_MAX_PICKS];
  float *o[FAK_V41X_MAX_PICKS];
  unsigned w[FAK_V41X_MAX_PICKS];
};

struct fak_v41x_gather_args {
  const float *r[FAK_V41X_MAX_PICKS];
};

__device__ static __forceinline__ unsigned v41x_bf16(unsigned b) {
  return (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
}
__device__ static __forceinline__ bool v41x_nonfinite(unsigned b) {
  return (b & 0x7f800000u) == 0x7f800000u;
}
__device__ static __forceinline__ long long v41x_ordered(unsigned b) {
  return (b & 0x80000000u) ? -(long long)(b & 0x7fffffffu) : (long long)b;
}
__device__ static __forceinline__ unsigned long long v41x_shift_rne(unsigned long long p, int s) {
  if (s <= 0) return p << (unsigned)(-s);
  if (s > 60) return 0ull;
  unsigned long long q = p >> (unsigned)s;
  unsigned long long rem = p & ((1ull << (unsigned)s) - 1ull);
  unsigned long long half = 1ull << (unsigned)(s - 1);
  if (rem > half || (rem == half && (q & 1ull))) ++q;
  return q;
}
__device__ static unsigned v41x_mul(unsigned a, unsigned b) {
  unsigned sign = (a ^ b) & 0x80000000u;
  int ea = (int)((a >> 23) & 0xffu), eb = (int)((b >> 23) & 0xffu);
  unsigned long long ma = a & 0x7fffffu, mb = b & 0x7fffffu;
  if (ea == 0) ea = 1; else ma |= 1ull << 23;
  if (eb == 0) eb = 1; else mb |= 1ull << 23;
  if (ma == 0ull || mb == 0ull) return sign;
  unsigned long long p = ma * mb;
  int e = ea + eb - 300;
  int n = 63 - __clzll((long long)p);
  int biased = n + e + 127;
  if (biased >= 1) {
    unsigned long long m = v41x_shift_rne(p, n - 23);
    if (m >= (1ull << 24)) { m >>= 1; ++biased; }
    if (biased >= 255) return sign | 0x7f800000u;
    return sign | ((unsigned)biased << 23) | ((unsigned)m & 0x7fffffu);
  }
  return sign | (unsigned)v41x_shift_rne(p, -(e + 149));
}

__global__ void k_v41x_routed_swiglu(fak_v41x_swiglu_args a, const unsigned *__restrict__ lut,
                                     unsigned *status, int k, int n, unsigned limit) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)k * n;
  bool clamp = !(limit & 0x80000000u) && (limit & 0x7fffffffu) != 0u; /* limit > 0 */
  long long lo = v41x_ordered(limit), nlo = v41x_ordered(limit | 0x80000000u);
  for (; idx < total; idx += (long long)gridDim.x * blockDim.x) {
    int p = (int)(idx / n), i = (int)(idx - (long long)p * n);
    unsigned gb = __float_as_uint(a.g[p][i]), ub = __float_as_uint(a.u[p][i]);
    unsigned fault = 0u, out = 0u;
    if (v41x_nonfinite(gb) || v41x_nonfinite(ub)) fault |= 1u;
    unsigned gr = v41x_bf16(gb), ur = v41x_bf16(ub);
    if (v41x_nonfinite(gr) || v41x_nonfinite(ur)) fault |= 2u;
    if (!fault) {
      unsigned s = lut[gr >> 16];
      if (clamp) {
        if (v41x_ordered(gr) > lo) s = lut[FAK_V41X_LUT_LIMIT];
        if (v41x_ordered(ur) > lo) ur = limit;
        else if (v41x_ordered(ur) < nlo) ur = limit | 0x80000000u;
      }
      unsigned f = v41x_mul(s, ur);
      if (v41x_nonfinite(f)) {
        fault = 4u;
      } else {
        unsigned w = v41x_mul(f, a.w[p]);
        if (v41x_nonfinite(w)) {
          fault = 8u;
        } else {
          out = v41x_bf16(w);
          if (v41x_nonfinite(out)) { fault = 16u; out = 0u; }
        }
      }
    }
    a.o[p][i] = __uint_as_float(out);
    if (fault) atomicOr(status, fault);
  }
}

__global__ void k_v41x_gather(fak_v41x_gather_args a, const unsigned *__restrict__ status,
                              float *out, int k, int h) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long rows = (long long)k * h;
  for (; idx < rows + 4; idx += (long long)gridDim.x * blockDim.x) {
    if (idx < rows) {
      int p = (int)(idx / h);
      out[idx] = a.r[p][idx - (long long)p * h];
    } else {
      out[idx] = __uint_as_float(status[idx - rows]);
    }
  }
}

static unsigned v41x_blocks(long long total) {
  long long b = (total + 255) / 256;
  if (b < 1) b = 1;
  if (b > 65535) b = 65535;
  return (unsigned)b;
}

/* Async on g_stream, ordered after the producing GEMVs; no host wait. */
extern "C" int fak_v41x_swiglu_launch(const uint64_t *g, const uint64_t *u, const uint64_t *o,
                                      const uint32_t *w, int k, int n, uint32_t limit,
                                      const float *lut, unsigned *status) {
  if (k <= 0 || k > FAK_V41X_MAX_PICKS || n <= 0 || !lut || !status) return -1;
  fak_v41x_swiglu_args a;
  memset(&a, 0, sizeof(a));
  for (int p = 0; p < k; ++p) {
    if (!g[p] || !u[p] || !o[p]) return -1;
    a.g[p] = (const float *)(uintptr_t)g[p];
    a.u[p] = (const float *)(uintptr_t)u[p];
    a.o[p] = (float *)(uintptr_t)o[p];
    a.w[p] = w[p];
  }
  cudaError_t e;
  FCUDA_TS("fill", dim3(0, 0), e = cudaMemsetAsync(status, 0, 16, g_stream));
  if (e != cudaSuccess) return 20000 + (int)e;
  unsigned blocks = v41x_blocks((long long)k * n);
  FCUDA_TS("k_v41x_routed_swiglu", blocks,
           k_v41x_routed_swiglu<<<blocks, 256, 0, g_stream>>>(a, (const unsigned *)lut, status, k, n, limit));
  e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 30000 + (int)e;
}

extern "C" int fak_v41x_gather_launch(const uint64_t *r, int k, int h, const unsigned *status, float *out) {
  if (k <= 0 || k > FAK_V41X_MAX_PICKS || h <= 0 || !status || !out) return -1;
  fak_v41x_gather_args a;
  memset(&a, 0, sizeof(a));
  for (int p = 0; p < k; ++p) {
    if (!r[p]) return -1;
    a.r[p] = (const float *)(uintptr_t)r[p];
  }
  unsigned blocks = v41x_blocks((long long)k * h + 4);
  FCUDA_TS("k_v41x_gather", blocks, k_v41x_gather<<<blocks, 256, 0, g_stream>>>(a, status, out, k, h));
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 30000 + (int)e;
}
