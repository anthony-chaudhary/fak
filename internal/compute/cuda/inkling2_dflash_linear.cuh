#include <limits.h>
#include <stdint.h>

template <int Segments>
__global__ static void k_ink2df_linear_rows(const float *x0, const float *x1, const float *x2, const float *x3,
    const uint16_t *weights, float *out, int rows, int n, int span, int cols) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= rows) return;
  const float *input[4] = {x0, x1, x2, x3};
  float acc[8] = {};
  const uint16_t *weight = weights + row * cols;
#pragma unroll
  for (int segment = 0; segment < Segments; ++segment) {
    for (int i = lane; i < span; i += 32) {
      const float w = __uint_as_float(uint32_t(weight[segment * span + i]) << 16);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < n) acc[t] = __fmaf_rn(input[segment][t * span + i], w, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < n) {
      float v = acc[t];
#pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, shift));
      if (lane == 0) out[t * rows + row] = v;
    }
  }
}

extern "C" int fcuda_ink2df_linear_rows(const float *x0, const float *x1, const float *x2, const float *x3,
    const uint16_t *weights, float *out, int rows, int cols, int n, int segments) {
  if (!x0 || !weights || !out || segments < 1 || segments > 4 ||
      (segments >= 2 && !x1) || (segments >= 3 && !x2) || (segments == 4 && !x3) ||
      rows < 1 || rows > INT_MAX / 8 || cols < 1 || cols > INT_MAX / 8 || rows > INT_MAX / cols ||
      n < 1 || n > 8 || cols % segments != 0) return int(cudaErrorInvalidValue);
  const int grid = (rows + 3) / 4;
  const int span = cols / segments;
#define INK2DF_LINEAR_LAUNCH(S) FCUDA_TS("k_ink2df_linear_rows", grid, \
    k_ink2df_linear_rows<S><<<grid, 128, 0, g_stream>>>(x0, x1, x2, x3, weights, out, rows, n, span, cols))
  switch (segments) {
    case 1: INK2DF_LINEAR_LAUNCH(1); break;
    case 2: INK2DF_LINEAR_LAUNCH(2); break;
    case 3: INK2DF_LINEAR_LAUNCH(3); break;
    case 4: INK2DF_LINEAR_LAUNCH(4); break;
  }
#undef INK2DF_LINEAR_LAUNCH
  return int(cudaGetLastError());
}

