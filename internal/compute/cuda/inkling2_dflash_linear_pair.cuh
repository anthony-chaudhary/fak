#include <limits.h>
#include <stddef.h>
#include <stdint.h>

template <bool Full>
__global__ static void k_ink2df_linear_pair(const float *xa, const float *xb, const uint16_t *weights,
    float *ya, float *yb, int rows, int cols, int na, int nb) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint16_t *weight = weights + (size_t)row * cols;
  float a[8] = {}, b[8] = {};
  for (int i = lane; i < cols; i += 32) {
    const float w = __uint_as_float(uint32_t(weight[i]) << 16);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (Full || t < na) a[t] = __fmaf_rn(xa[(size_t)t * cols + i], w, a[t]);
      if (Full || t < nb) b[t] = __fmaf_rn(xb[(size_t)t * cols + i], w, b[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (Full || t < na) {
      float v = a[t];
#pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, shift));
      if (lane == 0) ya[(size_t)t * rows + row] = v;
    }
    if (Full || t < nb) {
      float v = b[t];
#pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, shift));
      if (lane == 0) yb[(size_t)t * rows + row] = v;
    }
  }
}

extern "C" int fcuda_ink2df_linear_pair(const float *xa, const float *xb, const uint16_t *weights,
    float *ya, float *yb, int rows, int cols, int na, int nb) {
  if (!xa || !xb || !weights || !ya || !yb || na < 1 || na > 8 || nb < 1 || nb > 8 ||
      rows < 1 || rows > INT_MAX / 8 || cols < 1 || cols > INT_MAX / 8 || rows > INT_MAX / cols)
    return int(cudaErrorInvalidValue);
  const int grid = (rows + 3) / 4;
  if (na == 8 && nb == 8) {
    FCUDA_TS("k_ink2df_linear_pair", grid, k_ink2df_linear_pair<true><<<grid, 128, 0, g_stream>>>(xa, xb, weights, ya, yb, rows, cols, na, nb));
  } else {
    FCUDA_TS("k_ink2df_linear_pair", grid, k_ink2df_linear_pair<false><<<grid, 128, 0, g_stream>>>(xa, xb, weights, ya, yb, rows, cols, na, nb));
  }
  return int(cudaGetLastError());
}
