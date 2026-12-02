// quant_matmul_multirow.cuh — P-row resident Q2_K GEMV for routed-expert batches (V4.1 grouped union).
// Included from cuda_kernels.cu after quant_matmul.cuh (needs k_q2k_gemv's layout contract only).
//
// Same contract as iq_gemv_multirow.cuh: one launch computes Y[t,o] for t < P, each row bit-identical
// to k_q2k_gemv at P=1. Per-row op sequence and the shfl_down tree are unchanged; the per-block
// weight decode (scales, dl, ml, code, w) is independent of t, so it is computed once and applied to
// every row. Do not reuse mul_mat_vec_q (q8_1 activations) for this path.

template <int P>
__global__ void k_q2k_gemv_multi(const unsigned char *W, const float *X, float *Y, int out, int in) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;

  const int nsb = in / 256;
  float sum[P];
#pragma unroll
  for (int t = 0; t < P; ++t) sum[t] = 0.f;
  const unsigned char *wrow = W + (size_t)o * nsb * 84;
  const int lane_half = lane >> 4;

  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 84;
    const unsigned char *scales = blk;
    const unsigned char *q = blk + 16;
    const float d = __half2float(*(const __half *)(blk + 80));
    const float min = __half2float(*(const __half *)(blk + 82));

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned char qb = q[h * 32 + lane];
      const int so = h * 8;
      const int base = h * 128;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned char sc = scales[so + 2 * j + lane_half];
        const float dl = d * (float)(sc & 0x0f);
        const float ml = min * (float)(sc >> 4);
        const int code = (qb >> (2 * j)) & 3;
        const float w = dl * (float)code - ml;
#pragma unroll
        for (int t = 0; t < P; ++t) {
          const float *xb = X + (size_t)t * in + (size_t)sb * 256;
          sum[t] = fmaf(w, xb[base + j * 32 + lane], sum[t]);
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < P; ++t) {
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) sum[t] += __shfl_down_sync(0xffffffff, sum[t], delta);
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < P; ++t) Y[(size_t)t * out + o] = sum[t];
  }
}

template <int P>
static void fcuda_q2k_gemv_multi_launch(const unsigned char *W, const float *X, float *Y, int out, int in) {
  FCUDA_TS("k_q2k_gemv_multi", dim3((out + 7) / 8), k_q2k_gemv_multi<P><<<dim3((out + 7) / 8), 256, 0, g_stream>>>(
      W, X, Y, out, in));
}

// fcuda_q2k_gemv_multi: Y[P,out] = X[P,in] @ W[out,in]^T over resident Q2_K (84 B / 256). Each row is
// bit-identical to fcuda_q2k_gemv(P=1). Returns 0, or 1 for refused geometry (nothing launched).
extern "C" int fcuda_q2k_gemv_multi(const uint8_t *dQ2K, const float *dX, float *dY, int out, int in, int P) {
  if (P <= 0 || out <= 0 || in <= 0 || in % 256 != 0) return 1;
  const unsigned char *w = (const unsigned char *)dQ2K;
  for (int t0 = 0; t0 < P; t0 += 8) {
    const int n = (P - t0) < 8 ? (P - t0) : 8;
    const float *x = dX + (size_t)t0 * in;
    float *y = dY + (size_t)t0 * out;
    switch (n) {
      case 1: fcuda_q2k_gemv_multi_launch<1>(w, x, y, out, in); break;
      case 2: fcuda_q2k_gemv_multi_launch<2>(w, x, y, out, in); break;
      case 3: fcuda_q2k_gemv_multi_launch<3>(w, x, y, out, in); break;
      case 4: fcuda_q2k_gemv_multi_launch<4>(w, x, y, out, in); break;
      case 5: fcuda_q2k_gemv_multi_launch<5>(w, x, y, out, in); break;
      case 6: fcuda_q2k_gemv_multi_launch<6>(w, x, y, out, in); break;
      case 7: fcuda_q2k_gemv_multi_launch<7>(w, x, y, out, in); break;
      default: fcuda_q2k_gemv_multi_launch<8>(w, x, y, out, in); break;
    }
  }
  return 0;
}
