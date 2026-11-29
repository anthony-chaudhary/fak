// Include after inkling2_verify_rows.cuh in cuda_kernels.cu.
#include <limits.h>
#include <stdint.h>

template <int Tile>
static int ink2v_kquant_packed_launch(const uint8_t *w, const float *x, float *y, int out, int in,
                                      int rows, int kind) {
  const dim3 grid(1 + (out - 1) / 8, 1 + (rows - 1) / Tile);
  if (kind == 5) {
    FCUDA_TS("k_q5k_gemm_packed", grid, k_q5k_gemm<Tile><<<grid, 256, 0, g_stream>>>(w, x, y, out, in, rows));
  } else {
    FCUDA_TS("k_q6k_gemm_packed", grid, k_q6k_gemm<Tile><<<grid, 256, 0, g_stream>>>(w, x, y, out, in, rows));
  }
  return ink2_last_error();
}

extern "C" int fcuda_ink2v_kquant_packed(const uint8_t *w, const float *x, float *y, int out, int in,
                                         int rows, int kind, int wide) {
  if (!w || !x || !y || rows < 10 || rows > 56 || out < 1 || out > INT_MAX / rows || in < 256 ||
      in % 256 != 0 || in > INT_MAX / rows || (kind != 5 && kind != 6))
    return -1;
  if (wide && rows > 14) return ink2v_kquant_packed_launch<28>(w, x, y, out, in, rows, kind);
  return ink2v_kquant_packed_launch<14>(w, x, y, out, in, rows, kind);
}
