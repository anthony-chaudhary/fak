#include <limits.h>

// Include after inkling2_prefill_misc.cuh.
template <int KN>
__global__ void __launch_bounds__(256) k_ink2m_conv_log_batch(
    const float *x, const float *w, const float *dyn, float *hist, float *journal,
    float *out, const float *resid, int n, int heads, float norm, int T,
    size_t hist_stride, size_t log_stride) {
  const size_t lane = blockIdx.z;
  const size_t row_base = lane * T * n;
  __shared__ float xs[INK2M_CV_TOK + INK2P_MAX_KN][INK2M_CV_CH];
  ink2m_conv_body<KN, true>(
      x + row_base, w, dyn ? dyn + lane * T * heads * KN : nullptr,
      hist + lane * hist_stride, out + row_base, resid ? resid + row_base : nullptr,
      n, heads, norm, T, xs, journal + lane * log_stride);
}

extern "C" int fcuda_ink2p_conv_fast_log_batch(
    const float *x, const float *w, const float *dyn, float *hist, float *journal,
    float *out, const float *resid, int n, int heads, int kn, float norm, int T, int C,
    size_t hist_stride, size_t log_stride) {
  if (!x || !w || !hist || !journal || !out || n < 1 || n > (INT_MAX - INK2M_CV_CH)
      || heads < 0 || heads > INT_MAX / INK2P_MAX_KN || kn < 2 || kn > INK2P_MAX_KN
      || T < 1 || T > INK2M_CV_TOK || C < 2 || C > 8
      || (dyn && (heads == 0 || n % heads != 0))
      || hist_stride < static_cast<size_t>(n) * (kn - 1)
      || log_stride < static_cast<size_t>(n) * (kn - 1 + T)) return -1;

  const dim3 grid((n + INK2M_CV_CH - 1) / INK2M_CV_CH, 1, C);
  switch (kn) {
#define INK2M_BATCH_CASE(K)                                                     \
  case K:                                                                      \
    FCUDA_TS("k_ink2m_conv_log_batch", grid,                                    \
        k_ink2m_conv_log_batch<K><<<grid, 256, 0, g_stream>>>(                   \
            x, w, dyn, hist, journal, out, resid, n, heads, norm, T,              \
            hist_stride, log_stride));                                         \
    break;
    INK2M_BATCH_CASE(2)
    INK2M_BATCH_CASE(3)
    INK2M_BATCH_CASE(4)
    INK2M_BATCH_CASE(5)
    INK2M_BATCH_CASE(6)
    INK2M_BATCH_CASE(7)
    INK2M_BATCH_CASE(8)
#undef INK2M_BATCH_CASE
  }
  return ink2_last_error();
}
