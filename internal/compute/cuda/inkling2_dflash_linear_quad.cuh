// Four full DFlash2 blocks share one BF16 traversal per output row.
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

__global__ static void k_ink2df_linear_quad(const float *x0, const float *x1,
    const float *x2, const float *x3, const uint16_t *weights,
    float *y0, float *y1, float *y2, float *y3, int rows, int cols) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint16_t *weight = weights + (size_t)row * cols;
  float a[8] = {}, b[8] = {}, c[8] = {}, d[8] = {};

  for (int i = lane; i < cols; i += 32) {
    const float w = __uint_as_float(uint32_t(weight[i]) << 16);
#pragma unroll
    for (int token = 0; token < 8; ++token) {
      const size_t at = (size_t)token * cols + i;
      a[token] = __fmaf_rn(x0[at], w, a[token]);
      b[token] = __fmaf_rn(x1[at], w, b[token]);
      c[token] = __fmaf_rn(x2[at], w, c[token]);
      d[token] = __fmaf_rn(x3[at], w, d[token]);
    }
  }
#pragma unroll
  for (int token = 0; token < 8; ++token) {
    float r0 = a[token], r1 = b[token], r2 = c[token], r3 = d[token];
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
      r0 = __fadd_rn(r0, __shfl_down_sync(0xffffffff, r0, shift));
      r1 = __fadd_rn(r1, __shfl_down_sync(0xffffffff, r1, shift));
      r2 = __fadd_rn(r2, __shfl_down_sync(0xffffffff, r2, shift));
      r3 = __fadd_rn(r3, __shfl_down_sync(0xffffffff, r3, shift));
    }
    if (lane == 0) {
      const size_t at = (size_t)token * rows + row;
      y0[at] = r0;
      y1[at] = r1;
      y2[at] = r2;
      y3[at] = r3;
    }
  }
}

extern "C" int fcuda_ink2df_linear_quad(const float *x0, const float *x1,
    const float *x2, const float *x3, const uint16_t *weights,
    float *y0, float *y1, float *y2, float *y3, int rows, int cols) {
  if (!x0 || !x1 || !x2 || !x3 || !weights || !y0 || !y1 || !y2 || !y3 ||
      rows < 1 || rows > INT_MAX / 8 || cols < 1 || cols > INT_MAX / 8 || rows > INT_MAX / cols) {
    return int(cudaErrorInvalidValue);
  }
  const int grid = (rows + 3) / 4;
  FCUDA_TS("k_ink2df_linear_quad", grid,
      k_ink2df_linear_quad<<<grid, 128, 0, g_stream>>>(x0, x1, x2, x3, weights, y0, y1, y2, y3, rows, cols));
  return int(cudaGetLastError());
}

