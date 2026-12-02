// iq_gemv_multirow.cuh — P-row resident IQ2_XXS GEMV for routed-expert batches (V4.1 grouped union).
// Included from cuda_kernels.cu after iq_gemv.cuh (needs fcuda_iq_dot8, fcuda_iq2xxs_grid and
// fcuda_ksigns_iq2xs).
//
// One launch computes Y[t,o] for every t < P. Each row t runs the same op sequence as
// k_iq2xxs_gemv at P=1: identical db, identical fmaf chain over sb, identical shfl_down tree.
// The super-block bytes and grid/sign lookups are read once and reused for all P rows.
// Bit identity with the rows=1 launch is the G4 witness (cuda_iq_gemv_multirow_test.go); the
// CPU reference in iq2xxs_reduction_ref_test.go checks order only.
//
// P is a template parameter capped at 8 (register pressure). fcuda_iq2xxs_gemv_multi chunks
// larger P into 8-row launches; chunks are independent, so each row's bits are unchanged.

template <int P>
__global__ void k_iq2xxs_gemv_multi(const unsigned char *W, const float *X, float *Y, int out, int in) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int ib32 = lane >> 2, l = lane & 3;
  const int nsb = in / 256;
  const unsigned char *wrow = W + (size_t)o * nsb * 66;
  float sum[P];
#pragma unroll
  for (int t = 0; t < P; ++t) sum[t] = 0.f;
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 66;
    const unsigned short *qs = (const unsigned short *)(blk + 2);
    const float d = __half2float(*(const __half *)blk);
    const unsigned char gidx = blk[2 + 8 * ib32 + l];
    const unsigned int aux1 = (unsigned int)qs[4 * ib32 + 2] | ((unsigned int)qs[4 * ib32 + 3] << 16);
    const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    const unsigned char signs = fcuda_ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
    const unsigned long long grid = fcuda_iq2xxs_grid[gidx];
#pragma unroll
    for (int t = 0; t < P; ++t) {
      const float *xrow = X + (size_t)t * in + lane * 8;
      sum[t] = fmaf(db, fcuda_iq_dot8(grid, signs, xrow + (size_t)sb * 256), sum[t]);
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
static void fcuda_iq2xxs_gemv_multi_launch(const unsigned char *W, const float *X, float *Y, int out, int in) {
  FCUDA_TS("k_iq2xxs_gemv_multi", dim3((out + 7) / 8), k_iq2xxs_gemv_multi<P><<<dim3((out + 7) / 8), 256, 0, g_stream>>>(
      W, X, Y, out, in));
}

// fcuda_iq2xxs_gemv_multi: Y[P,out] = X[P,in] @ W[out,in]^T, bit-identical per row to
// fcuda_iq2xxs_gemv(P=1) on that row. Returns 0, or 1 for refused geometry (nothing launched).
extern "C" int fcuda_iq2xxs_gemv_multi(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P) {
  if (P <= 0 || out <= 0 || in <= 0 || in % 256 != 0) return 1;
  const unsigned char *w = (const unsigned char *)dW;
  for (int t0 = 0; t0 < P; t0 += 8) {
    const int n = (P - t0) < 8 ? (P - t0) : 8;
    const float *x = dX + (size_t)t0 * in;
    float *y = dY + (size_t)t0 * out;
    switch (n) {
      case 1: fcuda_iq2xxs_gemv_multi_launch<1>(w, x, y, out, in); break;
      case 2: fcuda_iq2xxs_gemv_multi_launch<2>(w, x, y, out, in); break;
      case 3: fcuda_iq2xxs_gemv_multi_launch<3>(w, x, y, out, in); break;
      case 4: fcuda_iq2xxs_gemv_multi_launch<4>(w, x, y, out, in); break;
      case 5: fcuda_iq2xxs_gemv_multi_launch<5>(w, x, y, out, in); break;
      case 6: fcuda_iq2xxs_gemv_multi_launch<6>(w, x, y, out, in); break;
      case 7: fcuda_iq2xxs_gemv_multi_launch<7>(w, x, y, out, in); break;
      default: fcuda_iq2xxs_gemv_multi_launch<8>(w, x, y, out, in); break;
    }
  }
  return 0;
}

// ---- IQ2_XS / IQ1_M multi-row --------------------------------------------------------------
// Same contract as k_iq2xxs_gemv_multi: each row replays the rows=1 op sequence of its legacy
// kernel (k_iq2xs_gemv, k_iq1m_gemv in iq_gemv.cuh) with the identical fmaf chain and the
// shfl_down 16->1 tree. Everything that reads only W is hoisted once per super-block; per row
// only the X loads and the fmaf chain run. P=1 is bit-identical to the legacy launch.

template <int P>
__global__ void k_iq2xs_gemv_multi(const unsigned char *W, const float *X, float *Y, int out, int in) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int ib32 = lane >> 2, l = lane & 3;
  const int nsb = in / 256;
  const unsigned char *wrow = W + (size_t)o * nsb * 74;
  float sum[P];
#pragma unroll
  for (int t = 0; t < P; ++t) sum[t] = 0.f;
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 74;
    const float d = __half2float(*(const __half *)blk);
    const unsigned short q = ((const unsigned short *)(blk + 2))[4 * ib32 + l];
    const unsigned char sc = blk[66 + ib32];
    const float db = d * (0.5f + (float)(l < 2 ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
    const unsigned long long grid = fcuda_iq2xs_grid[q & 511];
    const unsigned char signs = fcuda_ksigns_iq2xs[q >> 9];
#pragma unroll
    for (int t = 0; t < P; ++t) {
      const float *xrow = X + (size_t)t * in + lane * 8;
      sum[t] = fmaf(db, fcuda_iq_dot8(grid, signs, xrow + (size_t)sb * 256), sum[t]);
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
static void fcuda_iq2xs_gemv_multi_launch(const unsigned char *W, const float *X, float *Y, int out, int in) {
  FCUDA_TS("k_iq2xs_gemv_multi", dim3((out + 7) / 8), k_iq2xs_gemv_multi<P><<<dim3((out + 7) / 8), 256, 0, g_stream>>>(
      W, X, Y, out, in));
}

// fcuda_iq2xs_gemv_multi: Y[P,out] = X[P,in] @ W[out,in]^T over 74 B / 256 IQ2_XS weights, bit-identical
// per row to fcuda_iq2xs_gemv(P=1). Returns 0, or 1 for refused geometry (nothing launched).
extern "C" int fcuda_iq2xs_gemv_multi(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P) {
  if (P <= 0 || out <= 0 || in <= 0 || in % 256 != 0) return 1;
  const unsigned char *w = (const unsigned char *)dW;
  for (int t0 = 0; t0 < P; t0 += 8) {
    const int n = (P - t0) < 8 ? (P - t0) : 8;
    const float *x = dX + (size_t)t0 * in;
    float *y = dY + (size_t)t0 * out;
    switch (n) {
      case 1: fcuda_iq2xs_gemv_multi_launch<1>(w, x, y, out, in); break;
      case 2: fcuda_iq2xs_gemv_multi_launch<2>(w, x, y, out, in); break;
      case 3: fcuda_iq2xs_gemv_multi_launch<3>(w, x, y, out, in); break;
      case 4: fcuda_iq2xs_gemv_multi_launch<4>(w, x, y, out, in); break;
      case 5: fcuda_iq2xs_gemv_multi_launch<5>(w, x, y, out, in); break;
      case 6: fcuda_iq2xs_gemv_multi_launch<6>(w, x, y, out, in); break;
      case 7: fcuda_iq2xs_gemv_multi_launch<7>(w, x, y, out, in); break;
      default: fcuda_iq2xs_gemv_multi_launch<8>(w, x, y, out, in); break;
    }
  }
  return 0;
}

template <int P>
__global__ void k_iq1m_gemv_multi(const unsigned char *W, const float *X, float *Y, int out, int in) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int ib = lane >> 2, il = lane & 3;
  const int nsb = in / 256;
  const unsigned char *wrow = W + (size_t)o * nsb * 56;
  float sum[P];
#pragma unroll
  for (int t = 0; t < P; ++t) sum[t] = 0.f;
  for (int sb = 0; sb < nsb; ++sb) {
    const unsigned char *blk = wrow + (size_t)sb * 56;
    const unsigned char *qs = blk, *qh = blk + 32;
    const unsigned short *sc = (const unsigned short *)(blk + 48);
    const unsigned short scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int ib16 = 2 * ib + il / 2;
    const float d = __half2float(__ushort_as_half(scale)) * (float)(2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1.f - FCUDA_IQ1M_DELTA : -1.f + FCUDA_IQ1M_DELTA;
    unsigned int grid32[2];
    grid32[0] = fcuda_iq1s_grid_gpu[qs[4 * ib + il] | (((qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    const signed char *q = (const signed char *)grid32;
#pragma unroll
    for (int t = 0; t < P; ++t) {
      const float *xs = X + (size_t)t * in + lane * 8 + (size_t)sb * 256;
      const float4 a = *(const float4 *)xs;
      const float4 b = *(const float4 *)(xs + 4);
      const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      float part = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) part = fmaf((float)q[j] + delta, xv[j], part);
      sum[t] = fmaf(d, part, sum[t]);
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
static void fcuda_iq1m_gemv_multi_launch(const unsigned char *W, const float *X, float *Y, int out, int in) {
  FCUDA_TS("k_iq1m_gemv_multi", dim3((out + 7) / 8), k_iq1m_gemv_multi<P><<<dim3((out + 7) / 8), 256, 0, g_stream>>>(
      W, X, Y, out, in));
}

// fcuda_iq1m_gemv_multi: Y[P,out] = X[P,in] @ W[out,in]^T over 56 B / 256 IQ1_M weights, bit-identical
// per row to fcuda_iq1m_gemv(P=1). Returns 0, or 1 for refused geometry (nothing launched).
extern "C" int fcuda_iq1m_gemv_multi(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P) {
  if (P <= 0 || out <= 0 || in <= 0 || in % 256 != 0) return 1;
  const unsigned char *w = (const unsigned char *)dW;
  for (int t0 = 0; t0 < P; t0 += 8) {
    const int n = (P - t0) < 8 ? (P - t0) : 8;
    const float *x = dX + (size_t)t0 * in;
    float *y = dY + (size_t)t0 * out;
    switch (n) {
      case 1: fcuda_iq1m_gemv_multi_launch<1>(w, x, y, out, in); break;
      case 2: fcuda_iq1m_gemv_multi_launch<2>(w, x, y, out, in); break;
      case 3: fcuda_iq1m_gemv_multi_launch<3>(w, x, y, out, in); break;
      case 4: fcuda_iq1m_gemv_multi_launch<4>(w, x, y, out, in); break;
      case 5: fcuda_iq1m_gemv_multi_launch<5>(w, x, y, out, in); break;
      case 6: fcuda_iq1m_gemv_multi_launch<6>(w, x, y, out, in); break;
      case 7: fcuda_iq1m_gemv_multi_launch<7>(w, x, y, out, in); break;
      default: fcuda_iq1m_gemv_multi_launch<8>(w, x, y, out, in); break;
    }
  }
  return 0;
}
