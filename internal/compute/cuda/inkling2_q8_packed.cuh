// Include after inkling2_verify_rows.cuh in cuda_kernels.cu.
#include <limits.h>
#include <stdint.h>

template <int MAXB>
__global__ void __launch_bounds__(INK2_Q8_WARPS * 32)
    k_ink2v_q8_packed(const signed char *__restrict__ W, const float *__restrict__ Wscale,
                     const signed char *__restrict__ qX, const float *__restrict__ xScale,
                     float *__restrict__ Y, int out, int in, int rows) {
  ink2_pdl_enter();
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * INK2_Q8_WARPS + (threadIdx.x >> 5);
  if (o >= out) return;
  const int nblk = in >> 5;
  const int4 *wrow = (const int4 *)(W + (size_t)o * in);
  const float *wsc = Wscale + (size_t)o * nblk;
  int4 w0[MAXB], w1[MAXB];
  float ws[MAXB];
#pragma unroll
  for (int j = 0; j < MAXB; ++j) {
    const int b = lane + 32 * j;
    if (b < nblk) {
      w0[j] = __ldcs(wrow + 2 * b);
      w1[j] = __ldcs(wrow + 2 * b + 1);
      ws[j] = __ldcs(wsc + b);
    }
  }
#pragma unroll 1
  for (int t = 0; t < rows; ++t) {
    const int4 *xrow = (const int4 *)(qX + (size_t)t * in);
    const float *xsc = xScale + (size_t)t * nblk;
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < MAXB; ++j) {
      const int b = lane + 32 * j;
      if (b < nblk) {
        const int4 x0 = __ldg(xrow + 2 * b), x1 = __ldg(xrow + 2 * b + 1);
        int acc = __dp4a(w0[j].x, x0.x, 0);
        acc = __dp4a(w0[j].y, x0.y, acc);
        acc = __dp4a(w0[j].z, x0.z, acc);
        acc = __dp4a(w0[j].w, x0.w, acc);
        acc = __dp4a(w1[j].x, x1.x, acc);
        acc = __dp4a(w1[j].y, x1.y, acc);
        acc = __dp4a(w1[j].z, x1.z, acc);
        acc = __dp4a(w1[j].w, x1.w, acc);
        sum += (float)acc * ws[j] * __ldg(xsc + b);
      }
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (lane == 0) Y[(size_t)t * out + o] = sum;
  }
}

extern "C" int fcuda_ink2v_q8_packed(const int8_t *W, const float *Wscale, const float *X, void *q,
                                   int quantize, float *Y, int out, int in, int rows, int block) {
  if (!W || !Wscale || !q || !Y || (quantize && !X) || block != 32 || in < 32 || in > 9216 || in % 32 != 0 ||
      rows < 10 || rows > 56 || out < 1 || out > INT_MAX / rows || (((uintptr_t)W | (uintptr_t)q) & 15) != 0)
    return -1;
  const int nblk = in >> 5;
  signed char *codes = (signed char *)q;
  float *scales = (float *)(codes + (size_t)rows * in);
  if (quantize) {
    FCUDA_TS("k_q8_quant_act", dim3(nblk, rows),
             k_q8_quant_act<<<dim3(nblk, rows), 32, 0, g_stream>>>(X, codes, scales, rows, in, 32));
    const int status = ink2_last_error();
    if (status) return status;
  }
  const int grid = 1 + (out - 1) / INK2_Q8_WARPS;
#define INK2V_PACKED_Q8(M) FCUDA_TS("k_ink2v_q8_packed", grid, \
    k_ink2v_q8_packed<M><<<grid, INK2_Q8_WARPS * 32, 0, g_stream>>>(W, Wscale, codes, scales, Y, out, in, rows))
  if (nblk <= 96) {
    INK2V_PACKED_Q8(3);
  } else if (nblk <= 128) {
    INK2V_PACKED_Q8(4);
  } else {
    INK2V_PACKED_Q8(9);
  }
#undef INK2V_PACKED_Q8
  return ink2_last_error();
}
