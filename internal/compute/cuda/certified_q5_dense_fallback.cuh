// Include after certified_q5_rescore.cuh.
namespace fak_cert_q5_fallback {
constexpr int tiles = 128;
constexpr int workers = 256;
constexpr int threads = 256;

__global__ void compact(const int *winner, int *plan, int rows, int active) {
  ink2_pdl_enter();
  int count = 0;
  for (int row = 0; row < rows; ++row) {
    const int id = winner[row];
    if (id < 0 || id >= active) plan[++count] = row;
  }
  plan[0] = count;
}

__global__ void dense(const unsigned char *w, const float *x, const int *plan,
                      unsigned long long *partial, float *raw,
                      int in, int vocab_stride, int active, float cap) {
  ink2_pdl_enter();
  const int end = plan[0] * tiles;
  if ((int)blockIdx.x >= end) return;
  extern __shared__ float xs[];
  __shared__ unsigned long long warp_keys[threads / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t row_bytes = (size_t)(in / 256) * 176;
  for (int task = blockIdx.x; task < end; task += gridDim.x) {
    const int row = plan[1 + task / tiles], tile = task % tiles;
    for (int i = threadIdx.x; i < in; i += blockDim.x) xs[i] = x[(size_t)row * in + i];
    __syncthreads();
    const int first = (int)((long long)tile * active / tiles);
    const int last = (int)((long long)(tile + 1) * active / tiles);
    unsigned long long key = 0;
    for (int id = first + warp; id < last; id += threads / 32) {
      const float score = ink2_cert_q5_dot(w + (size_t)id * row_bytes, xs, in, lane);
      if (lane == 0) {
        if (raw) raw[(size_t)row * vocab_stride + id] = score;
        const float value = cap == 0.f ? score : __fmul_rn(cap, (float)tanh((double)__fdiv_rn(score, cap)));
        key = max(key, ink2_argkey(value, id));
      }
    }
    if (lane == 0) warp_keys[warp] = key;
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int i = 1; i < threads / 32; ++i) key = max(key, warp_keys[i]);
      partial[row * tiles + tile] = key;
    }
    __syncthreads();
  }
}

__global__ void finalize(const int *winner, const unsigned long long *partial,
                         int *dst, int active) {
  ink2_pdl_enter();
  const int row = blockIdx.x;
  const int id = winner[row];
  if (id >= 0 && id < active) {
    if (threadIdx.x == 0) dst[4 * row] = id;
    return;
  }
  __shared__ unsigned long long warp_keys[tiles / 32];
  unsigned long long key = partial[row * tiles + threadIdx.x];
  for (int d = 16; d; d >>= 1) key = max(key, __shfl_down_sync(0xffffffffu, key, d));
  if (!(threadIdx.x & 31)) warp_keys[threadIdx.x >> 5] = key;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < tiles / 32; ++i) key = max(key, warp_keys[i]);
    dst[4 * row] = (int)(0xffffffffu - (unsigned int)key);
  }
}
} // namespace fak_cert_q5_fallback

extern "C" int fcuda_certified_q5_dense_fallback(
    const unsigned char *w, const float *x, const int *winner, int *plan,
    unsigned long long *partial, int *dst, float *raw, int in, int vocab_stride,
    int active, int rows, float cap) {
  using namespace fak_cert_q5_fallback;
  if (!w || !x || !winner || !plan || !partial || !dst || ((uintptr_t)w & 15) ||
      ((uintptr_t)partial & 7) || in < 256 || in > 4096 || in % 256 ||
      rows < 1 || rows > 56 || active < 1 || active > vocab_stride ||
      !isfinite(cap) || cap < 0.f) return (int)cudaErrorInvalidValue;
  FCUDA_TS("k_ink2_cert_fallback_compact", 1, compact<<<1, 1, 0, g_stream>>>(winner, plan, rows, active));
  int rc = ink2_last_error();
  if (rc) return rc;
  FCUDA_TS("k_ink2_cert_fallback_dense", workers, dense<<<workers, threads, in * sizeof(float), g_stream>>>(
      w, x, plan, partial, raw, in, vocab_stride, active, cap));
  rc = ink2_last_error();
  if (rc) return rc;
  FCUDA_TS("k_ink2_cert_fallback_finalize", rows, finalize<<<rows, tiles, 0, g_stream>>>(
      winner, partial, dst, active));
  return ink2_last_error();
}
