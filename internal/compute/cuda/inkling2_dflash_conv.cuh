#include <limits.h>
#include <stdint.h>

__global__ static void k_ink2df_conv_two(const float *x, const float *dyn, const uint16_t *base,
    const float *resid, float *out, int n, int hidden, int group, int side) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n) return;
  int row = index / hidden;
  int ch = index % hidden;
  int groups = hidden / group;
  int mask_offset = (row * 4 + side * 2) * groups + ch / group;
  int base_offset = side * 2 * hidden + ch;
  float first = __uint_as_float(uint32_t(base[base_offset]) << 16);
  float sum = __fmul_rn(x[index], __fadd_rn(first, dyn[mask_offset]));
  if (row > 0) {
    float previous = __uint_as_float(uint32_t(base[base_offset + hidden]) << 16);
    sum = __fadd_rn(sum, __fmul_rn(x[index - hidden], __fadd_rn(previous, dyn[mask_offset + groups])));
  }
  out[index] = resid ? __fadd_rn(sum, resid[index]) : sum;
}

extern "C" int fcuda_ink2df_conv_two(const float *x, const float *dyn, const uint16_t *base,
    const float *resid, float *out, int rows, int hidden, int group, int side) {
  if (!x || !dyn || !base || !out || x == out || rows < 1 || rows > 8 ||
      hidden < 1 || hidden > INT_MAX / 32 || group < 1 || hidden % group ||
      side < 0 || side > 1) return int(cudaErrorInvalidValue);
  int n = rows * hidden;
  int grid = (n + 255) / 256;
  FCUDA_TS("k_ink2df_conv_two", grid,
      k_ink2df_conv_two<<<grid, 256, 0, g_stream>>>(x, dyn, base, resid, out, n, hidden, group, side));
  return int(cudaGetLastError());
}
