// Include after inkling2_verify_rows.cuh in the diagnostic build.
static constexpr int ink2_cert_rescore_warps = 8;
static constexpr int ink2_cert_rescore_max_candidates = 256;

// Mirrors k_ink2v_q5k_rows for one token and one selected weight row.
// Keep the native full-head implementation as an independent comparison.
static __device__ __forceinline__ float ink2_cert_q5_dot(
    const unsigned char *w, const float *x, int in, int lane) {
  float sum = 0.f;
  for (int sb = 0; sb < in / 256; ++sb) {
    const unsigned char *b = w + (size_t)sb * 176;
    const uint4 h = *reinterpret_cast<const uint4 *>(b);
    const float d = __half2float(__ushort_as_half((unsigned short)(h.x & 0xffffu)));
    const float dm = __half2float(__ushort_as_half((unsigned short)(h.x >> 16)));
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      unsigned char sc, mn;
      ink2v_k4_scale_min(h, g, &sc, &mn);
      const unsigned char code = b[48 + (g >> 1) * 32 + lane];
      int q = (g & 1) ? (code >> 4) : (code & 15);
      if (b[16 + lane] & (1u << g)) q += 16;
      const float wv = d * (float)sc * (float)q - dm * (float)mn;
      sum += wv * x[sb * 256 + g * 32 + lane];
    }
  }
  for (int z = 16; z; z >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, z);
  return sum;
}

__global__ void k_ink2_cert_q5_rescore(
    const unsigned char *w, const float *x, const int *ids, const int *counts,
    int *winners, float *raw, int in, int stride, int active_vocab, float cap) {
  ink2_pdl_enter();
  const int row = blockIdx.x;
  const int count = counts[row];
  if (count < 1 || count > stride) {
    if (threadIdx.x == 0) winners[row] = -1;
    return;
  }
  x += (size_t)row * in;
  ids += (size_t)row * stride;
  if (raw) raw += (size_t)row * stride;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long key = 0;
  bool invalid = false;
  __shared__ unsigned long long best[ink2_cert_rescore_warps];
  __shared__ int failed[ink2_cert_rescore_warps];
  for (int slot = warp; slot < count; slot += ink2_cert_rescore_warps) {
    const int id = ids[slot];
    if (id < 0 || id >= active_vocab) {
      invalid = true;
      continue;
    }
    const unsigned char *wr = w + (size_t)id * (in / 256) * 176;
    const float score = ink2_cert_q5_dot(wr, x, in, lane);
    if (lane == 0) {
      if (raw) raw[slot] = score;
      const float value = cap == 0.f ? score : __fmul_rn(cap, (float)tanh((double)__fdiv_rn(score, cap)));
      if (!isfinite(score) || !isfinite(value)) invalid = true;
      else key = max(key, ink2_argkey(value, id));
    }
  }
  if (lane == 0) {
    best[warp] = key;
    failed[warp] = invalid;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int j = 0; j < ink2_cert_rescore_warps; ++j) {
      key = max(key, best[j]);
      invalid |= failed[j] != 0;
    }
    winners[row] = invalid || key == 0 ? -1 : (int)(0xffffffffu - (unsigned int)key);
  }
}

extern "C" int fcuda_certified_q5_rescore(
    const unsigned char *w, const float *x, const int *ids, const int *counts,
    int *winners, float *raw, int in, int rows, int stride, int active_vocab, float cap) {
  if (!w || !x || !ids || !counts || !winners || ((uintptr_t)w & 15)
      || in < 256 || in % 256 || rows < 1 || rows > 56
      || stride < 1 || stride > ink2_cert_rescore_max_candidates || active_vocab < 1
      || !isfinite(cap) || cap < 0.f) return (int)cudaErrorInvalidValue;
  FCUDA_TS("k_ink2_cert_q5_rescore", rows,
      k_ink2_cert_q5_rescore<<<rows, ink2_cert_rescore_warps * 32, 0, g_stream>>>(
          w, x, ids, counts, winners, raw, in, stride, active_vocab, cap));
  return ink2_last_error();
}
