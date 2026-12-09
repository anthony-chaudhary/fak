// inkling2_attend_split.cuh: k_ink2_attend spread over more blocks.
// The reference runs one 512-thread block per head (24 blocks on an 84-SM card), so
// its key scores, double exps and value sums all sit on a quarter of the SMs. Here
// the same scores and exps run in three launches:
//   scores  (head, chunk) blocks, one warp per key with the reference dot and shuffle
//           order; each block leaves its chunk max in the head's output row, which is
//           free until the last launch writes it;
//   exp     (head, chunk) blocks take the head max from those chunk maxes (fmax is
//           exact in any order), exponentiate their chunk in place and park the max
//           in the head's rel-query row, which only the scores launch reads;
//   output  (head, 32-dim slice) blocks sum the denominator, then the value groups
//           per dim, combined in group order (exact mode: the reference's serial
//           key-order denominator and 4 key groups, bit for bit).
// FAK_INKLING2_ATTEND_SPLIT=0 keeps the reference kernel.
//
// The serial denominator costs about 40 ns per key of dependent DADD latency, which
// dominates decode at depth. FAK_INKLING2_ATTEND_TREE=1 sums it as a fixed-shape tree
// instead and runs 16 key groups per dim: deterministic, but not bit-identical to the
// reference (the order of the double adds and of the float value sums changes), so it
// stays opt-in until a logit-KL receipt clears it against the batch-size noise floor.
// The default keeps the bit-identical serial output launch.

#ifndef INK2_ATS_CHUNKS
#define INK2_ATS_CHUNKS 32
#endif
#define INK2_ATS_TREE_GROUPS 16
#define INK2_ATS_WARPS 8
#ifndef INK2_ATS_UNROLL
#define INK2_ATS_UNROLL 8
#endif

static __device__ __forceinline__ int ink2_ats_keys(const float *meta, int window, int cap, int *first) {
  const int pos = ink2_pos(meta);
  int n = pos + 1;
  if (window > 0 && n > window) n = window;
  if (n > cap) n = cap;
  *first = pos + 1 - n;
  return n;
}

template <class T, bool NVFP4 = false, bool AsymK8V4 = false, bool Packed = false>
__global__ void __launch_bounds__(INK2_ATS_WARPS * 32)
    k_ink2_attend_scores(const float *q, const float *r, const float *sinks, const float *relBias,
                         const T *kcache, double *scores, float *out, const float *meta, int heads, int kvHeads,
                         int headDim, int relLen, int extent, int window, int cap, float scale, Ink2Seq sq,
                         const void *kscale = nullptr) {
  ink2_pdl_enter();
  const int h = blockIdx.x, c = blockIdx.y, seq = blockIdx.z;
  q = ink2_row(q, sq.q, seq);
  r = ink2_row(r, sq.r, seq);
  sinks = ink2_row(sinks, sq.sinks, seq);
  scores = ink2_row(scores, sq.scores, seq);
  out = ink2_row(out, sq.out, seq);
  meta = ink2_row(meta, sq.meta, seq);
  const int cache_lane = ink2_attend_cache_lane<Packed>(meta, seq);
  kcache = ink2_row(kcache, sq.kc, cache_lane);
  kscale = ink2_scale_row_const<T, NVFP4, AsymK8V4>(kscale, cap, kvHeads, headDim, cache_lane);
  const int kvh = h / (heads / kvHeads);
  const int kvDim = kvHeads * headDim;
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const int pos = first + n - 1;
  const int per = (n + gridDim.y - 1) / gridDim.y;
  const int j0 = c * per, j1 = min(n, j0 + per);
  const float *qh = q + (size_t)h * headDim;
  const float *rh = r + (size_t)h * relLen;
  double *sc = scores + (size_t)h * cap;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  double mx = -INFINITY;
  for (int j = j0 + warp; j < j1; j += INK2_ATS_WARPS) {
    const int p = first + j;
    const int dist = pos - p;
    const size_t slotIdx = (size_t)(p % cap);
    float d = 0.f;
    if constexpr (AsymK8V4) {
      const int hBlks = headDim >> 4;
      const uint8_t *kr = (const uint8_t *)kcache + slotIdx * kvDim + (size_t)kvh * headDim;
      const uint8_t *ks = (const uint8_t *)kscale + slotIdx * (size_t)(kvHeads * hBlks) + (size_t)kvh * hBlks;
      for (int i = lane; i < headDim; i += 32) {
        const float kv = (float)(int8_t)kr[i];
        const float bsc = __fmul_rn(ink2_e4m3fn_decode(ks[i >> 4]), 1.0f / 127.0f);
        d = fmaf(qh[i], __fmul_rn(kv, bsc), d);
      }
    } else if constexpr (NVFP4) {
      const int hBytes = headDim >> 1, hBlks = headDim >> 4;
      const uint8_t *kr = (const uint8_t *)kcache + slotIdx * (size_t)(kvHeads * hBytes) + (size_t)kvh * hBytes;
      const uint8_t *ks = (const uint8_t *)kscale + slotIdx * (size_t)(kvHeads * hBlks) + (size_t)kvh * hBlks;
      for (int bi = lane; bi < hBytes; bi += 32) {
        const float2 kv = ink2_e2m1x2_decode_f2(kr[bi]);
        const float bsc = ink2_e4m3fn_decode(ks[bi >> 3]);
        const int d0 = bi << 1;
        d = fmaf(qh[d0], __fmul_rn(kv.x, bsc), d);
        d = fmaf(qh[d0 + 1], __fmul_rn(kv.y, bsc), d);
      }
    } else {
      const T *kr = kcache + slotIdx * kvDim + (size_t)kvh * headDim;
      for (int i = lane; i < headDim; i += 32) d = fmaf(qh[i], ink2_kv_f(kr[i]), d);
    }
    float rd = 0.f;
    if (dist < extent) {
      const float *rb = relBias + (size_t)dist * relLen;
      for (int i = lane; i < relLen; i += 32) rd = fmaf(rb[i], rh[i], rd);
    }
    for (int o = 16; o > 0; o >>= 1) {
      d += __shfl_xor_sync(0xffffffff, d, o);
      rd += __shfl_xor_sync(0xffffffff, rd, o);
    }
    if constexpr (!NVFP4 && !AsymK8V4 && sizeof(T) == 1)
      d = __fmul_rn(d, ((const float *)kscale)[slotIdx * (size_t)kvHeads + (size_t)kvh]);
    float bias = -sinks[h];
    if (dist < extent) bias = __fadd_rn(bias, rd);
    const double s = (double)__fadd_rn(__fmul_rn(d, scale), bias);
    if (lane == 0) sc[j] = s;
    mx = fmax(mx, s);
  }
  __shared__ double wmax[INK2_ATS_WARPS];
  if (lane == 0) wmax[warp] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    double m = -INFINITY;
    for (int w = 0; w < INK2_ATS_WARPS; ++w) m = fmax(m, wmax[w]);
    ((double *)(out + (size_t)h * headDim))[c] = m;
  }
}

__global__ void __launch_bounds__(256)
    k_ink2_attend_exp(double *scores, const float *out, float *r, const float *meta, int headDim, int relLen,
                      int window, int cap, int chunks, Ink2Seq sq) {
  ink2_pdl_enter();
  const int h = blockIdx.x, c = blockIdx.y, seq = blockIdx.z;
  scores = ink2_row(scores, sq.scores, seq);
  out = ink2_row(out, sq.out, seq);
  r = ink2_row(r, sq.r, seq);
  meta = ink2_row(meta, sq.meta, seq);
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const double *cm = (const double *)(out + (size_t)h * headDim);
  double m = -INFINITY;
  for (int i = 0; i < chunks; ++i) m = fmax(m, cm[i]);
  if (m < 0) m = 0;
  if (c == 0 && threadIdx.x == 0) *(double *)(r + (size_t)h * relLen) = m;
  const int per = (n + gridDim.y - 1) / gridDim.y;
  const int j0 = c * per, j1 = min(n, j0 + per);
  double *sc = scores + (size_t)h * cap;
  for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) sc[j] = exp(sc[j] - m);
}

// Block: 32 dims x INK2_ATT_THREADS / headDim key groups (the reference's grouping).
// STAGED keeps the exps and weights in shared memory; past the opt-in limit the
// unstaged form reads them from global and divides in place, giving the same bits.
template <class T, bool NVFP4>
static __device__ __forceinline__ float ink2_ats_vval(const T *vcache, const void *vscale, size_t slotIdx, int kvHeads,
                                                      int headDim, int kvh, int dd) {
  if constexpr (NVFP4) {
    const int hBytes = headDim >> 1, hBlks = headDim >> 4;
    const uint8_t packed = ((const uint8_t *)vcache)[slotIdx * (size_t)(kvHeads * hBytes) + (size_t)kvh * hBytes + (dd >> 1)];
    const uint8_t scb = ((const uint8_t *)vscale)[slotIdx * (size_t)(kvHeads * hBlks) + (size_t)kvh * hBlks + (dd >> 4)];
    const float2 vv = ink2_e2m1x2_decode_f2(packed);
    return __fmul_rn((dd & 1) ? vv.y : vv.x, ink2_e4m3fn_decode(scb));
  } else {
    const T *vbase = vcache + (size_t)kvh * headDim + dd;
    return ink2_kv_val(vbase[slotIdx * (size_t)(kvHeads * headDim)], (const float *)vscale, slotIdx, kvHeads, kvh);
  }
}

template <bool STAGED, class T, bool NVFP4 = false, bool AsymK8V4 = false, bool Packed = false>
__global__ void __launch_bounds__(INK2_ATT_THREADS)
    k_ink2_attend_out(const double *scores, const T *vcache, const float *r, float *out, const float *meta,
                      int heads, int kvHeads, int headDim, int relLen, int window, int cap, Ink2Seq sq,
                      const void *vscale = nullptr) {
  ink2_pdl_enter();
  const int h = blockIdx.x, seq = blockIdx.z;
  scores = ink2_row(scores, sq.scores, seq);
  r = ink2_row(r, sq.r, seq);
  out = ink2_row(out, sq.out, seq);
  meta = ink2_row(meta, sq.meta, seq);
  const int cache_lane = ink2_attend_cache_lane<Packed>(meta, seq);
  vcache = ink2_row(vcache, sq.vc, cache_lane);
  vscale = ink2_scale_row_const<T, NVFP4, AsymK8V4>(vscale, cap, kvHeads, headDim, cache_lane);
  const int kvh = h / (heads / kvHeads);
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const double *sc = scores + (size_t)h * cap;
  // the exps are staged in shared memory so the serial denominator waits on adds, not loads
  extern __shared__ double esh[];
  float *wsh = (float *)(esh + cap);
  __shared__ double wpart[INK2_ATT_THREADS / 32];
  __shared__ double sdenom;
  if (STAGED) {
    for (int j = threadIdx.x; j < n; j += blockDim.x) esh[j] = sc[j];
    __syncthreads();
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  double part = 0.0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) part += STAGED ? esh[j] : sc[j];
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffff, part, o);
  if (lane == 0) wpart[warp] = part;
  __syncthreads();
  if (threadIdx.x == 0) {
    const double m = *(const double *)(r + (size_t)h * relLen);
    double denom = exp(-m);
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) denom += wpart[w];
    sdenom = denom;
  }
  __syncthreads();
  const double denom = sdenom;
  if (STAGED) {
    for (int j = threadIdx.x; j < n; j += blockDim.x) wsh[j] = (float)(esh[j] / denom);
    __syncthreads();
  }
#define INK2_ATS_W(j) (STAGED ? wsh[(j)] : (float)(sc[(j)] / denom))
  const int groups = INK2_ATT_THREADS / headDim;
  const int dd = blockIdx.y * 32 + (threadIdx.x & 31), g = threadIdx.x >> 5;
  __shared__ float gacc[INK2_ATT_GROUPS][32];
  if (g < groups && dd < headDim) {
    // values are fetched INK2_ATS_UNROLL keys ahead of the serial fmaf chain
    float acc = 0.f;
    int j = g;
    for (; j + (INK2_ATS_UNROLL - 1) * groups < n; j += INK2_ATS_UNROLL * groups) {
      float vv[INK2_ATS_UNROLL];
#pragma unroll
      for (int u = 0; u < INK2_ATS_UNROLL; ++u) {
        const size_t slotIdx = (size_t)((first + j + u * groups) % cap);
        vv[u] = ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd);
      }
#pragma unroll
      for (int u = 0; u < INK2_ATS_UNROLL; ++u) acc = fmaf(INK2_ATS_W(j + u * groups), vv[u], acc);
    }
    for (; j < n; j += groups) {
      const size_t slotIdx = (size_t)((first + j) % cap);
      acc = fmaf(INK2_ATS_W(j), ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd), acc);
    }
    gacc[g][threadIdx.x & 31] = acc;
  }
  __syncthreads();
  if (threadIdx.x < 32 && dd < headDim) {
    float acc = 0.f;
    for (int gg = 0; gg < groups; ++gg) acc += gacc[gg][threadIdx.x];
    if constexpr (AsymK8V4) acc = ink2_fwht16_elem(acc, threadIdx.x & 31);
    out[(size_t)h * headDim + dd] = acc;
  }
#undef INK2_ATS_W
}

// The tree output launch: block of 32 dims x INK2_ATS_TREE_GROUPS key groups. Each
// thread sums a key-strided slice of the exps, warps reduce by a fixed xor pattern and
// thread 0 adds the sink term and the warp partials in warp order. STAGED keeps the
// weights in shared memory; unstaged recomputes them from global, giving the same bits.
template <bool STAGED, class T, bool NVFP4 = false, bool AsymK8V4 = false, bool Packed = false>
__global__ void __launch_bounds__(INK2_ATS_TREE_GROUPS * 32)
    k_ink2_attend_out_tree(const double *scores, const T *vcache, const float *r, float *out, const float *meta,
                           int heads, int kvHeads, int headDim, int relLen, int window, int cap, Ink2Seq sq,
                           const void *vscale = nullptr) {
  ink2_pdl_enter();
  const int h = blockIdx.x, seq = blockIdx.z;
  scores = ink2_row(scores, sq.scores, seq);
  r = ink2_row(r, sq.r, seq);
  out = ink2_row(out, sq.out, seq);
  meta = ink2_row(meta, sq.meta, seq);
  const int cache_lane = ink2_attend_cache_lane<Packed>(meta, seq);
  vcache = ink2_row(vcache, sq.vc, cache_lane);
  vscale = ink2_scale_row_const<T, NVFP4, AsymK8V4>(vscale, cap, kvHeads, headDim, cache_lane);
  const int kvh = h / (heads / kvHeads);
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const double *sc = scores + (size_t)h * cap;
  extern __shared__ float wsh[];
  __shared__ double wpart[INK2_ATS_TREE_GROUPS];
  __shared__ double sdenom;
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
  double part = 0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) part += sc[j];
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffff, part, o);
  if (lane == 0) wpart[g] = part;
  __syncthreads();
  if (threadIdx.x == 0) {
    double denom = exp(-*(const double *)(r + (size_t)h * relLen));
    for (int w = 0; w < INK2_ATS_TREE_GROUPS; ++w) denom += wpart[w];
    sdenom = denom;
  }
  __syncthreads();
  const double denom = sdenom;
  if (STAGED) {
    for (int j = threadIdx.x; j < n; j += blockDim.x) wsh[j] = (float)(sc[j] / denom);
    __syncthreads();
  }
#define INK2_ATS_TW(j) (STAGED ? wsh[(j)] : (float)(sc[(j)] / denom))
  const int dd = blockIdx.y * 32 + lane;
  __shared__ float gacc[INK2_ATS_TREE_GROUPS][32];
  float acc = 0.f;
  if (dd < headDim) {
    const int groups = INK2_ATS_TREE_GROUPS;
    int j = g;
    for (; j + (INK2_ATS_UNROLL - 1) * groups < n; j += INK2_ATS_UNROLL * groups) {
      float vv[INK2_ATS_UNROLL];
#pragma unroll
      for (int u = 0; u < INK2_ATS_UNROLL; ++u) {
        const size_t slotIdx = (size_t)((first + j + u * groups) % cap);
        vv[u] = ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd);
      }
#pragma unroll
      for (int u = 0; u < INK2_ATS_UNROLL; ++u) acc = fmaf(INK2_ATS_TW(j + u * groups), vv[u], acc);
    }
    for (; j < n; j += groups) {
      const size_t slotIdx = (size_t)((first + j) % cap);
      acc = fmaf(INK2_ATS_TW(j), ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd), acc);
    }
  }
#undef INK2_ATS_TW
  gacc[g][lane] = acc;
  __syncthreads();
  if (threadIdx.x < 32 && dd < headDim) {
    float a = 0.f;
    for (int gg = 0; gg < INK2_ATS_TREE_GROUPS; ++gg) a += gacc[gg][threadIdx.x];
    if constexpr (AsymK8V4) a = ink2_fwht16_elem(a, threadIdx.x & 31);
    out[(size_t)h * headDim + dd] = a;
  }
}

// Keys per staged weight tile: a multiple of every groups * INK2_ATS_UNROLL, so a
// thread keeps the keys congruent to its group across tiles and accumulates them in
// the same order as the staged form. Shared memory is fixed at this tile size, so the
// cost follows the live key count, not cap.
#define INK2_ATS_TILE 2048

// Past the staging limit in the exact mode: the denominator is a block-parallel sum over
// the live keys, one fp32 reciprocal per head, and the weights are staged a tile at a
// time. It matches the staged form to rounding, not bit for bit, and scales strictly
// with live key count n rather than cap.
template <class T, bool NVFP4 = false, bool AsymK8V4 = false, bool Packed = false>
__global__ void __launch_bounds__(INK2_ATT_THREADS)
    k_ink2_attend_out_tiled(const double *scores, const T *vcache, const float *r, float *out, const float *meta,
                            int heads, int kvHeads, int headDim, int relLen, int window, int cap, Ink2Seq sq,
                            const void *vscale = nullptr) {
  ink2_pdl_enter();
  const int h = blockIdx.x, seq = blockIdx.z;
  scores = ink2_row(scores, sq.scores, seq);
  r = ink2_row(r, sq.r, seq);
  out = ink2_row(out, sq.out, seq);
  meta = ink2_row(meta, sq.meta, seq);
  const int cache_lane = ink2_attend_cache_lane<Packed>(meta, seq);
  vcache = ink2_row(vcache, sq.vc, cache_lane);
  vscale = ink2_scale_row_const<T, NVFP4, AsymK8V4>(vscale, cap, kvHeads, headDim, cache_lane);
  const int kvh = h / (heads / kvHeads);
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const double *sc = scores + (size_t)h * cap;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __shared__ double wpart[INK2_ATT_THREADS / 32];
  __shared__ float sinv;
  double part = 0.0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) part += sc[j];
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffff, part, o);
  if (lane == 0) wpart[warp] = part;
  __syncthreads();
  if (threadIdx.x == 0) {
    double denom = exp(-*(const double *)(r + (size_t)h * relLen));
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) denom += wpart[w];
    sinv = (float)(1.0 / denom);
  }
  __syncthreads();
  const float inv = sinv;
  const int groups = INK2_ATT_THREADS / headDim;
  const int dd = blockIdx.y * 32 + lane, g = warp;
  const bool active = g < groups && dd < headDim;
  __shared__ float wsh[INK2_ATS_TILE];
  __shared__ float gacc[INK2_ATT_GROUPS][32];
  float acc = 0.f;
  for (int t0 = 0; t0 < n; t0 += INK2_ATS_TILE) {
    const int tn = min(INK2_ATS_TILE, n - t0);
    __syncthreads();
    for (int j = threadIdx.x; j < tn; j += blockDim.x) wsh[j] = __fmul_rn((float)sc[t0 + j], inv);
    __syncthreads();
    if (active) {
      const int kt = first + t0;
      int j = g;
      for (; j + (INK2_ATS_UNROLL - 1) * groups < tn; j += INK2_ATS_UNROLL * groups) {
        float vv[INK2_ATS_UNROLL];
#pragma unroll
        for (int u = 0; u < INK2_ATS_UNROLL; ++u) {
          const size_t slotIdx = (size_t)((kt + j + u * groups) % cap);
          vv[u] = ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd);
        }
#pragma unroll
        for (int u = 0; u < INK2_ATS_UNROLL; ++u) acc = fmaf(wsh[j + u * groups], vv[u], acc);
      }
      for (; j < tn; j += groups) {
        const size_t slotIdx = (size_t)((kt + j) % cap);
        acc = fmaf(wsh[j], ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd), acc);
      }
    }
  }
  if (active) gacc[g][lane] = acc;
  __syncthreads();
  if (threadIdx.x < 32 && dd < headDim) {
    float a = 0.f;
    for (int gg = 0; gg < groups; ++gg) a += gacc[gg][threadIdx.x];
    if constexpr (AsymK8V4) a = ink2_fwht16_elem(a, threadIdx.x & 31);
    out[(size_t)h * headDim + dd] = a;
  }
}

// Past the staging limit in the tree mode (>24576 cap): same fixed INK2_ATS_TILE
// shared-memory weight staging and single fp32 reciprocal as k_ink2_attend_out_tiled,
// keeping the tree mode's 16 key groups and avoiding unstaged global fp64 divides.
template <class T, bool NVFP4 = false, bool AsymK8V4 = false, bool Packed = false>
__global__ void __launch_bounds__(INK2_ATS_TREE_GROUPS * 32)
    k_ink2_attend_out_tree_tiled(const double *scores, const T *vcache, const float *r, float *out, const float *meta,
                                 int heads, int kvHeads, int headDim, int relLen, int window, int cap, Ink2Seq sq,
                                 const void *vscale = nullptr) {
  ink2_pdl_enter();
  const int h = blockIdx.x, seq = blockIdx.z;
  scores = ink2_row(scores, sq.scores, seq);
  r = ink2_row(r, sq.r, seq);
  out = ink2_row(out, sq.out, seq);
  meta = ink2_row(meta, sq.meta, seq);
  const int cache_lane = ink2_attend_cache_lane<Packed>(meta, seq);
  vcache = ink2_row(vcache, sq.vc, cache_lane);
  vscale = ink2_scale_row_const<T, NVFP4, AsymK8V4>(vscale, cap, kvHeads, headDim, cache_lane);
  const int kvh = h / (heads / kvHeads);
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const double *sc = scores + (size_t)h * cap;
  __shared__ double wpart[INK2_ATS_TREE_GROUPS];
  __shared__ float sinv;
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
  double part = 0.0;
  for (int j = threadIdx.x; j < n; j += blockDim.x) part += sc[j];
  for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffff, part, o);
  if (lane == 0) wpart[g] = part;
  __syncthreads();
  if (threadIdx.x == 0) {
    double denom = exp(-*(const double *)(r + (size_t)h * relLen));
    for (int w = 0; w < INK2_ATS_TREE_GROUPS; ++w) denom += wpart[w];
    sinv = (float)(1.0 / denom);
  }
  __syncthreads();
  const float inv = sinv;
  const int dd = blockIdx.y * 32 + lane;
  __shared__ float wsh[INK2_ATS_TILE];
  __shared__ float gacc[INK2_ATS_TREE_GROUPS][32];
  float acc = 0.f;
  const int groups = INK2_ATS_TREE_GROUPS;
  for (int t0 = 0; t0 < n; t0 += INK2_ATS_TILE) {
    const int tn = min(INK2_ATS_TILE, n - t0);
    __syncthreads();
    for (int j = threadIdx.x; j < tn; j += blockDim.x) wsh[j] = __fmul_rn((float)sc[t0 + j], inv);
    __syncthreads();
    if (dd < headDim) {
      const int kt = first + t0;
      int j = g;
      for (; j + (INK2_ATS_UNROLL - 1) * groups < tn; j += INK2_ATS_UNROLL * groups) {
        float vv[INK2_ATS_UNROLL];
#pragma unroll
        for (int u = 0; u < INK2_ATS_UNROLL; ++u) {
          const size_t slotIdx = (size_t)((kt + j + u * groups) % cap);
          vv[u] = ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd);
        }
#pragma unroll
        for (int u = 0; u < INK2_ATS_UNROLL; ++u) acc = fmaf(wsh[j + u * groups], vv[u], acc);
      }
      for (; j < tn; j += groups) {
        const size_t slotIdx = (size_t)((kt + j) % cap);
        acc = fmaf(wsh[j], ink2_ats_vval<T, NVFP4>(vcache, vscale, slotIdx, kvHeads, headDim, kvh, dd), acc);
      }
    }
  }
  gacc[g][lane] = acc;
  __syncthreads();
  if (threadIdx.x < 32 && dd < headDim) {
    float a = 0.f;
    for (int gg = 0; gg < INK2_ATS_TREE_GROUPS; ++gg) a += gacc[gg][threadIdx.x];
    if constexpr (AsymK8V4) a = ink2_fwht16_elem(a, threadIdx.x & 31);
    out[(size_t)h * headDim + dd] = a;
  }
}

// FlashDecoding Split-K v4 (GQA-grouped + vectorized FP16 loads, headDim == 128):
// - Dispatches ONLY on deep global caches (maxKeys > 8192) when
//   FAK_INKLING2_ATTEND_FLASH=1, so short/local SWA layers keep their exact
//   bit-identical staged path.
// - Grid is (kvHeads=8, splits=S, C): each block loads K and V ONCE per key and
//   updates all GQA Q-heads (heads/kvHeads = 3) in registers -> 3x less KV DRAM traffic.
// - FP16 K/V loads use 64-bit uint2 (4 halfs/lane, 100% coalesced 256B/warp).
#define INK2_FLASH_WARPS 4
#define INK2_FLASH_MAX_SPLITS 512

static __device__ __forceinline__ void ink2_flash_fp8x4(uint32_t raw, float &x0, float &x1, float &x2, float &x3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((uint16_t)(raw & 0xffffu)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((uint16_t)(raw >> 16)));
  const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&h1));
  x0 = a.x; x1 = a.y; x2 = b.x; x3 = b.y;
#else
  x0 = ink2_e4m3fn_decode((uint8_t)(raw & 0xffu));
  x1 = ink2_e4m3fn_decode((uint8_t)((raw >> 8) & 0xffu));
  x2 = ink2_e4m3fn_decode((uint8_t)((raw >> 16) & 0xffu));
  x3 = ink2_e4m3fn_decode((uint8_t)((raw >> 24) & 0xffu));
#endif
}

static __device__ __forceinline__ float ink2_flash_qdot4(uint32_t qa, uint32_t qb, float x0, float x1, float x2, float x3) {
  const float2 p0 = __half22float2(*reinterpret_cast<const __half2 *>(&qa));
  const float2 p1 = __half22float2(*reinterpret_cast<const __half2 *>(&qb));
  return fmaf(p1.y, x3, fmaf(p1.x, x2, fmaf(p0.y, x1, p0.x * x0)));
}

template <class T, bool NVFP4 = false, int GQA = 3, bool SingleSplit = false>
__global__ void __launch_bounds__(INK2_FLASH_WARPS * 32,
                                  (GQA > 4) ? 2 : ((GQA == 4 || NVFP4 || sizeof(T) == 4) ? 4 : 5))
    k_ink2_attend_flash_gqa_split(const float *q, const float *r, const float *sinks, const float *relBias,
                                  const T *kcache, const T *vcache, float *scratch, const float *meta, int heads,
                                  int kvHeads, int headDim, int relLen, int extent, int window, int cap, float scale,
                                  int splits, Ink2Seq sq, const void *kscale = nullptr, const void *vscale = nullptr) {
  ink2_pdl_enter();
  const int blk = blockIdx.x, sp = blockIdx.y, seq = blockIdx.z;
  const int h0 = blk * GQA;
  const int kvh = h0 / (heads / kvHeads);
  q = ink2_row(q, sq.q, seq);
  r = ink2_row(r, sq.r, seq);
  sinks = ink2_row(sinks, sq.sinks, seq);
  kcache = ink2_row(kcache, sq.kc, seq);
  vcache = ink2_row(vcache, sq.vc, seq);
  kscale = ink2_scale_row_const<T, NVFP4, false>(kscale, cap, kvHeads, headDim, seq);
  vscale = ink2_scale_row_const<T, NVFP4, false>(vscale, cap, kvHeads, headDim, seq);
  if constexpr (SingleSplit) {
    scratch = ink2_row(scratch, sq.out, seq);
  } else {
    scratch = (float *)ink2_row((double *)scratch, sq.scores, seq);
  }
  meta = ink2_row(meta, sq.meta, seq);

  const size_t kvDim = (size_t)kvHeads * headDim;
  int first;
  const int n = ink2_ats_keys(meta, window, cap, &first);
  const int pos = first + n - 1;
  const int per = (n + splits - 1) / splits;
  const int j0 = sp * per;
  const int j1 = min(n, j0 + per);

  const int sublane = threadIdx.x & 15;
  const int subwarp = threadIdx.x >> 4;
  const uint32_t hwMask = (subwarp & 1) ? 0xffff0000u : 0x0000ffffu;
  constexpr int SUBWARPS = INK2_FLASH_WARPS * 2;
  const int d8 = sublane << 3;
  const size_t kBase = (size_t)kvh * headDim + d8;

  uint32_t qh[GQA][4];
  float acc[GQA][8];
  float m[GQA], l[GQA];
#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    const float4 qa = *(const float4 *)(q + (size_t)(h0 + g) * headDim + d8);
    const float4 qb = *(const float4 *)(q + (size_t)(h0 + g) * headDim + d8 + 4);
    const __half2 h0_ = __floats2half2_rn(qa.x * scale, qa.y * scale);
    const __half2 h1_ = __floats2half2_rn(qa.z * scale, qa.w * scale);
    const __half2 h2_ = __floats2half2_rn(qb.x * scale, qb.y * scale);
    const __half2 h3_ = __floats2half2_rn(qb.z * scale, qb.w * scale);
    qh[g][0] = *reinterpret_cast<const uint32_t *>(&h0_);
    qh[g][1] = *reinterpret_cast<const uint32_t *>(&h1_);
    qh[g][2] = *reinterpret_cast<const uint32_t *>(&h2_);
    qh[g][3] = *reinterpret_cast<const uint32_t *>(&h3_);
#pragma unroll
    for (int d = 0; d < 8; ++d) acc[g][d] = 0.f;
    m[g] = -INFINITY;
    l[g] = 0.f;
  }

  int j = j0 + subwarp;
  int slot = (j < j1) ? ((first + j) % cap) : 0;
  const int jFastEnd = min(j1, max(0, n - extent));

  if constexpr (!NVFP4 && (sizeof(T) == 1 || sizeof(T) == 2)) {
    for (; j + SUBWARPS < jFastEnd; j += 2 * SUBWARPS) {
      const size_t s0 = (size_t)slot;
      int next1 = slot + SUBWARPS; if (next1 >= cap) next1 -= cap;
      const size_t s1 = (size_t)next1;
      slot = next1 + SUBWARPS; if (slot >= cap) slot -= cap;

      float dot[2][GQA];
      float ksc0 = 1.f, ksc1 = 1.f;
      if constexpr (sizeof(T) == 1) {
        const uint2 kr0 = __ldg((const uint2 *)(kcache + s0 * kvDim + kBase));
        const uint2 kr1 = __ldg((const uint2 *)(kcache + s1 * kvDim + kBase));
        ksc0 = __ldg((const float *)kscale + s0 * (size_t)kvHeads + (size_t)kvh);
        ksc1 = __ldg((const float *)kscale + s1 * (size_t)kvHeads + (size_t)kvh);
        {
          float x0, x1, x2, x3;
          ink2_flash_fp8x4(kr0.x, x0, x1, x2, x3);
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[0][g] = ink2_flash_qdot4(qh[g][0], qh[g][1], x0, x1, x2, x3);
          ink2_flash_fp8x4(kr0.y, x0, x1, x2, x3);
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[0][g] += ink2_flash_qdot4(qh[g][2], qh[g][3], x0, x1, x2, x3);
        }
        {
          float x0, x1, x2, x3;
          ink2_flash_fp8x4(kr1.x, x0, x1, x2, x3);
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[1][g] = ink2_flash_qdot4(qh[g][0], qh[g][1], x0, x1, x2, x3);
          ink2_flash_fp8x4(kr1.y, x0, x1, x2, x3);
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[1][g] += ink2_flash_qdot4(qh[g][2], qh[g][3], x0, x1, x2, x3);
        }
      } else {
        const uint4 kr0 = __ldg((const uint4 *)(kcache + s0 * kvDim + kBase));
        const uint4 kr1 = __ldg((const uint4 *)(kcache + s1 * kvDim + kBase));
        auto dot16 = [&](const uint4 &r16, int u) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.y));
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[u][g] = ink2_flash_qdot4(qh[g][0], qh[g][1], f0.x, f0.y, f1.x, f1.y);
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.w));
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[u][g] += ink2_flash_qdot4(qh[g][2], qh[g][3], f2.x, f2.y, f3.x, f3.y);
        };
        dot16(kr0, 0);
        dot16(kr1, 1);
      }

      uint2 vr8_0 = {}, vr8_1 = {};
      uint4 vr16_0 = {}, vr16_1 = {};
      float vsc0 = 1.f, vsc1 = 1.f;
      if constexpr (sizeof(T) == 1) {
        vr8_0 = __ldg((const uint2 *)(vcache + s0 * kvDim + kBase));
        vr8_1 = __ldg((const uint2 *)(vcache + s1 * kvDim + kBase));
        vsc0 = __ldg((const float *)vscale + s0 * (size_t)kvHeads + (size_t)kvh);
        vsc1 = __ldg((const float *)vscale + s1 * (size_t)kvHeads + (size_t)kvh);
      } else {
        vr16_0 = __ldg((const uint4 *)(vcache + s0 * kvDim + kBase));
        vr16_1 = __ldg((const uint4 *)(vcache + s1 * kvDim + kBase));
      }

#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
#pragma unroll
          for (int g = 0; g < GQA; ++g) dot[u][g] += __shfl_xor_sync(hwMask, dot[u][g], o, 16);
        }
      }

      float w[2][GQA];
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        const float sc0 = sizeof(T) == 1 ? dot[0][g] * ksc0 : dot[0][g];
        const float sc1 = sizeof(T) == 1 ? dot[1][g] * ksc1 : dot[1][g];
        const float m2 = fmaxf(sc0, sc1);
        const bool raise = (m2 > m[g]);
        const float mNew = raise ? m2 : m[g];
        const float alpha = raise ? ((m[g] == -INFINITY) ? 0.f : __expf(m[g] - mNew)) : 1.f;
        w[0][g] = __expf(sc0 - mNew);
        w[1][g] = __expf(sc1 - mNew);
        if (raise) {
          l[g] = l[g] * alpha + (w[0][g] + w[1][g]);
          m[g] = mNew;
#pragma unroll
          for (int d = 0; d < 8; ++d) acc[g][d] *= alpha;
        } else {
          l[g] += (w[0][g] + w[1][g]);
        }
        if constexpr (sizeof(T) == 1) {
          w[0][g] *= vsc0;
          w[1][g] *= vsc1;
        }
      }

      if constexpr (sizeof(T) == 1) {
        auto acc8 = [&](const uint2 &vr, int u) {
          float x0, x1, x2, x3;
          ink2_flash_fp8x4(vr.x, x0, x1, x2, x3);
#pragma unroll
          for (int g = 0; g < GQA; ++g) {
            const float wu = w[u][g];
            acc[g][0] = fmaf(wu, x0, acc[g][0]); acc[g][1] = fmaf(wu, x1, acc[g][1]);
            acc[g][2] = fmaf(wu, x2, acc[g][2]); acc[g][3] = fmaf(wu, x3, acc[g][3]);
          }
          ink2_flash_fp8x4(vr.y, x0, x1, x2, x3);
#pragma unroll
          for (int g = 0; g < GQA; ++g) {
            const float wu = w[u][g];
            acc[g][4] = fmaf(wu, x0, acc[g][4]); acc[g][5] = fmaf(wu, x1, acc[g][5]);
            acc[g][6] = fmaf(wu, x2, acc[g][6]); acc[g][7] = fmaf(wu, x3, acc[g][7]);
          }
        };
        acc8(vr8_0, 0);
        acc8(vr8_1, 1);
      } else {
        auto acc16 = [&](const uint4 &r16, int u) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.y));
#pragma unroll
          for (int g = 0; g < GQA; ++g) {
            const float wu = w[u][g];
            acc[g][0] = fmaf(wu, f0.x, acc[g][0]); acc[g][1] = fmaf(wu, f0.y, acc[g][1]);
            acc[g][2] = fmaf(wu, f1.x, acc[g][2]); acc[g][3] = fmaf(wu, f1.y, acc[g][3]);
          }
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&r16.w));
#pragma unroll
          for (int g = 0; g < GQA; ++g) {
            const float wu = w[u][g];
            acc[g][4] = fmaf(wu, f2.x, acc[g][4]); acc[g][5] = fmaf(wu, f2.y, acc[g][5]);
            acc[g][6] = fmaf(wu, f3.x, acc[g][6]); acc[g][7] = fmaf(wu, f3.y, acc[g][7]);
          }
        };
        acc16(vr16_0, 0);
        acc16(vr16_1, 1);
      }
    }
    for (; j < jFastEnd; j += SUBWARPS) {
      const size_t su = (size_t)slot;
      slot += SUBWARPS; if (slot >= cap) slot -= cap;
      float k[8], ksc = 1.f, vsc = 1.f;
      uint2 vr8 = {};
      uint4 vr16 = {};
      if constexpr (sizeof(T) == 1) {
        const uint2 kr = __ldg((const uint2 *)(kcache + su * kvDim + kBase));
        vr8 = __ldg((const uint2 *)(vcache + su * kvDim + kBase));
        ksc = __ldg((const float *)kscale + su * (size_t)kvHeads + (size_t)kvh);
        vsc = __ldg((const float *)vscale + su * (size_t)kvHeads + (size_t)kvh);
        ink2_flash_fp8x4(kr.x, k[0], k[1], k[2], k[3]);
        ink2_flash_fp8x4(kr.y, k[4], k[5], k[6], k[7]);
      } else {
        const uint4 kr = __ldg((const uint4 *)(kcache + su * kvDim + kBase));
        vr16 = __ldg((const uint4 *)(vcache + su * kvDim + kBase));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&kr.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&kr.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&kr.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&kr.w));
        k[0] = f0.x; k[1] = f0.y; k[2] = f1.x; k[3] = f1.y;
        k[4] = f2.x; k[5] = f2.y; k[6] = f3.x; k[7] = f3.y;
      }
      float dot[GQA];
#pragma unroll
      for (int g = 0; g < GQA; ++g)
        dot[g] = ink2_flash_qdot4(qh[g][0], qh[g][1], k[0], k[1], k[2], k[3]) +
                 ink2_flash_qdot4(qh[g][2], qh[g][3], k[4], k[5], k[6], k[7]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1)
#pragma unroll
        for (int g = 0; g < GQA; ++g) dot[g] += __shfl_xor_sync(hwMask, dot[g], o, 16);
      float v[8];
      if constexpr (sizeof(T) == 1) {
        ink2_flash_fp8x4(vr8.x, v[0], v[1], v[2], v[3]);
        ink2_flash_fp8x4(vr8.y, v[4], v[5], v[6], v[7]);
      } else {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&vr16.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&vr16.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&vr16.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&vr16.w));
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
      }
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        const float sc = sizeof(T) == 1 ? dot[g] * ksc : dot[g];
        const float mNew = fmaxf(m[g], sc);
        const float alpha = (m[g] == -INFINITY) ? 0.f : __expf(m[g] - mNew);
        const float wv = __expf(sc - mNew);
        l[g] = l[g] * alpha + wv;
        m[g] = mNew;
        const float ws = sizeof(T) == 1 ? wv * vsc : wv;
#pragma unroll
        for (int d = 0; d < 8; ++d) acc[g][d] = fmaf(ws, v[d], acc[g][d] * alpha);
      }
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      if (m[g] > -INFINITY) m[g] -= sinks[h0 + g];
    }
  }

  for (; j < j1; j += SUBWARPS) {
    const int dist = pos - (first + j);
    const size_t slotIdx = (size_t)slot;
    slot += SUBWARPS; if (slot >= cap) slot -= cap;

    float k[8], ksc = 1.f;
    if constexpr (NVFP4) {
      const int hBytes = headDim >> 1, hBlks = headDim >> 4;
      const uint8_t *kr = (const uint8_t *)kcache + slotIdx * (size_t)(kvHeads * hBytes) + (size_t)kvh * hBytes;
      const uint8_t *ks = (const uint8_t *)kscale + slotIdx * (size_t)(kvHeads * hBlks) + (size_t)kvh * hBlks;
      const float bsc = ink2_e4m3fn_decode(ks[d8 >> 4]);
      for (int b = 0; b < 4; ++b) {
        const float2 pf = ink2_e2m1x2_decode_f2(kr[(d8 >> 1) + b]);
        k[2 * b] = __fmul_rn(pf.x, bsc);
        k[2 * b + 1] = __fmul_rn(pf.y, bsc);
      }
    } else if constexpr (sizeof(T) == 2) {
      const uint4 raw = __ldg((const uint4 *)(kcache + slotIdx * kvDim + kBase));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.w));
      k[0] = f0.x; k[1] = f0.y; k[2] = f1.x; k[3] = f1.y;
      k[4] = f2.x; k[5] = f2.y; k[6] = f3.x; k[7] = f3.y;
    } else if constexpr (sizeof(T) == 1) {
      const uint2 raw = __ldg((const uint2 *)(kcache + slotIdx * kvDim + kBase));
      ksc = __ldg((const float *)kscale + slotIdx * (size_t)kvHeads + (size_t)kvh);
      ink2_flash_fp8x4(raw.x, k[0], k[1], k[2], k[3]);
      ink2_flash_fp8x4(raw.y, k[4], k[5], k[6], k[7]);
    } else {
      const float4 fa = *(const float4 *)(kcache + slotIdx * kvDim + kBase);
      const float4 fb = *(const float4 *)(kcache + slotIdx * kvDim + kBase + 4);
      k[0] = fa.x; k[1] = fa.y; k[2] = fa.z; k[3] = fa.w;
      k[4] = fb.x; k[5] = fb.y; k[6] = fb.z; k[7] = fb.w;
    }

    float dot[GQA], rd[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      dot[g] = ink2_flash_qdot4(qh[g][0], qh[g][1], k[0], k[1], k[2], k[3]) +
               ink2_flash_qdot4(qh[g][2], qh[g][3], k[4], k[5], k[6], k[7]);
      rd[g] = 0.f;
    }
    if (dist < extent) {
      const float *rb = relBias + (size_t)dist * relLen;
      for (int i = sublane; i < relLen; i += 16) {
        const float rbv = rb[i];
#pragma unroll
        for (int g = 0; g < GQA; ++g) rd[g] = fmaf(rbv, r[(size_t)(h0 + g) * relLen + i], rd[g]);
      }
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
      for (int g = 0; g < GQA; ++g) {
        dot[g] += __shfl_xor_sync(hwMask, dot[g], o, 16);
        if (dist < extent) rd[g] += __shfl_xor_sync(hwMask, rd[g], o, 16);
      }
    }

    float v[8], vsc = 1.f;
    if constexpr (NVFP4) {
      const int hBytes = headDim >> 1, hBlks = headDim >> 4;
      const uint8_t *vr = (const uint8_t *)vcache + slotIdx * (size_t)(kvHeads * hBytes) + (size_t)kvh * hBytes;
      const uint8_t *vs = (const uint8_t *)vscale + slotIdx * (size_t)(kvHeads * hBlks) + (size_t)kvh * hBlks;
      const float bsc = ink2_e4m3fn_decode(vs[d8 >> 4]);
      for (int b = 0; b < 4; ++b) {
        const float2 pf = ink2_e2m1x2_decode_f2(vr[(d8 >> 1) + b]);
        v[2 * b] = __fmul_rn(pf.x, bsc);
        v[2 * b + 1] = __fmul_rn(pf.y, bsc);
      }
    } else if constexpr (sizeof(T) == 2) {
      const uint4 raw = __ldg((const uint4 *)(vcache + slotIdx * kvDim + kBase));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else if constexpr (sizeof(T) == 1) {
      const uint2 raw = __ldg((const uint2 *)(vcache + slotIdx * kvDim + kBase));
      vsc = __ldg((const float *)vscale + slotIdx * (size_t)kvHeads + (size_t)kvh);
      ink2_flash_fp8x4(raw.x, v[0], v[1], v[2], v[3]);
      ink2_flash_fp8x4(raw.y, v[4], v[5], v[6], v[7]);
    } else {
      const float4 fa = *(const float4 *)(vcache + slotIdx * kvDim + kBase);
      const float4 fb = *(const float4 *)(vcache + slotIdx * kvDim + kBase + 4);
      v[0] = fa.x; v[1] = fa.y; v[2] = fa.z; v[3] = fa.w;
      v[4] = fb.x; v[5] = fb.y; v[6] = fb.z; v[7] = fb.w;
    }

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
      float bias = -sinks[h0 + g];
      if (dist < extent) bias += rd[g];
      const float sc = (sizeof(T) == 1 && !NVFP4 ? dot[g] * ksc : dot[g]) + bias;
      const float mNew = fmaxf(m[g], sc);
      const float alpha = (m[g] == -INFINITY) ? 0.f : __expf(m[g] - mNew);
      const float wv = __expf(sc - mNew);
      l[g] = l[g] * alpha + wv;
      m[g] = mNew;
      const float ws = (sizeof(T) == 1 && !NVFP4) ? wv * vsc : wv;
#pragma unroll
      for (int d = 0; d < 8; ++d) acc[g][d] = fmaf(ws, v[d], acc[g][d] * alpha);
    }
  }

  __shared__ float sm[SUBWARPS];
  __shared__ float sl[SUBWARPS];
  __shared__ float sacc[SUBWARPS][128];
  const int dd = threadIdx.x;

#pragma unroll
  for (int g = 0; g < GQA; ++g) {
    if (sublane == 0) {
      sm[subwarp] = m[g];
      sl[subwarp] = l[g];
    }
#pragma unroll
    for (int d = 0; d < 8; ++d) sacc[subwarp][d8 + d] = acc[g][d];
    __syncthreads();

    if constexpr (SingleSplit) {
      float M = 0.f;
      for (int w = 0; w < SUBWARPS; ++w) {
        if (sm[w] > M) M = sm[w];
      }
      float L = expf(-M);
      float ba = 0.f;
      for (int w = 0; w < SUBWARPS; ++w) {
        if (sm[w] > -INFINITY) {
          const float fw = expf(sm[w] - M);
          L += sl[w] * fw;
          ba = fmaf(sacc[w][dd], fw, ba);
        }
      }
      scratch[(size_t)(h0 + g) * headDim + dd] = ba / L;
    } else {
      float *dst = scratch + (size_t)(h0 + g) * (size_t)cap * 2 + (size_t)sp * 130;
      float bm = -INFINITY;
      for (int w = 0; w < SUBWARPS; ++w) bm = fmaxf(bm, sm[w]);
      float bl = 0.f;
      float ba = 0.f;
      if (bm > -INFINITY) {
        for (int w = 0; w < SUBWARPS; ++w) {
          if (sm[w] > -INFINITY) {
            const float fw = expf(sm[w] - bm);
            bl += sl[w] * fw;
            ba = fmaf(sacc[w][dd], fw, ba);
          }
        }
      }
      if (dd == 0) {
        dst[0] = bm;
        dst[1] = bl;
      }
      dst[2 + dd] = ba;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(128)
    k_ink2_attend_flash_combine(const float *scratch, float *out, int heads, int headDim, int cap, int splits,
                                Ink2Seq sq) {
  ink2_pdl_enter();
  const int h = blockIdx.x, seq = blockIdx.z;
  scratch = (const float *)ink2_row((const double *)scratch, sq.scores, seq);
  out = ink2_row(out, sq.out, seq);
  const float *base = scratch + (size_t)h * (size_t)cap * 2;
  const int dd = threadIdx.x;

  float M = 0.f;
  for (int s = 0; s < splits; ++s) {
    const float ms = base[(size_t)s * 130];
    if (ms > M) M = ms;
  }
  float L = expf(-M);
  float acc = 0.f;
  for (int s = 0; s < splits; ++s) {
    const float ms = base[(size_t)s * 130];
    if (ms > -INFINITY) {
      const float ls = base[(size_t)s * 130 + 1];
      const float fw = expf(ms - M);
      L += ls * fw;
      acc = fmaf(base[(size_t)s * 130 + 2 + dd], fw, acc);
    }
  }
  out[(size_t)h * headDim + dd] = acc / L;
}

static int g_ink2_ats_flash = -1;
static bool ink2_ats_flash(void) {
  if (g_ink2_ats_flash < 0) {
    const char *v = getenv("FAK_INKLING2_ATTEND_FLASH");
    g_ink2_ats_flash = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_ats_flash == 1;
}

static int g_ink2_ats_swa_flash = -1;
static bool ink2_ats_swa_flash(void) {
  if (g_ink2_ats_swa_flash < 0) {
    const char *v = getenv("FAK_INKLING2_ATTEND_SWA_FLASH");
    g_ink2_ats_swa_flash = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_ats_swa_flash == 1;
}

static int g_ink2_ats_exact = -1;

static bool ink2_ats_exact(void) {
  if (g_ink2_ats_exact < 0) {
    const char *v = getenv("FAK_INKLING2_ATTEND_TREE");
    g_ink2_ats_exact = (v && v[0] == '0' && v[1] == 0) ? 1 : 0;
  }
  return g_ink2_ats_exact == 1;
}

// Test hook: 1 selects the bit-identical serial output launch, 0 the tree; returns the
// previous mode.
extern "C" int fcuda_ink2_attend_exact_select(int mode) {
  const int prev = ink2_ats_exact() ? 1 : 0;
  g_ink2_ats_exact = mode ? 1 : 0;
  return prev;
}

static int g_ink2_ats_mode = -1;

static bool ink2_ats_enabled(void) {
  if (g_ink2_ats_mode < 0) {
    const char *v = getenv("FAK_INKLING2_ATTEND_SPLIT");
    g_ink2_ats_mode = (v && v[0] == '0' && v[1] == 0) ? 0 : 1;
  }
  return g_ink2_ats_mode == 1;
}

// Test hook: 1 selects the split attend, 0 the reference; returns the previous mode.
extern "C" int fcuda_ink2_attend_split_select(int mode) {
  const int prev = ink2_ats_enabled() ? 1 : 0;
  g_ink2_ats_mode = mode ? 1 : 0;
  return prev;
}

static inline int ink2_flash_gqa_tile(int gqa) {
  if (gqa == 1 || gqa == 2 || gqa == 3 || gqa == 4 || gqa == 6 || gqa == 8) return gqa;
  if ((gqa % 4) == 0) return 4;
  if ((gqa % 3) == 0) return 3;
  if ((gqa % 2) == 0) return 2;
  return 1;
}

template <class T, bool NVFP4, bool SingleSplit>
static void ink2_launch_flash_gqa_split(const float *q, const float *r, const float *sinks, const float *relBias,
                                        const T *kcache, const T *vcache, float *scratch, const float *meta, int heads,
                                        int kvHeads, int headDim, int relLen, int extent, int window, int cap,
                                        float scale, int splits, const Ink2Seq &sq, int C, const void *kscale,
                                        const void *vscale) {
  const int tile = ink2_flash_gqa_tile(heads / kvHeads);
  const dim3 gf(heads / tile, splits, C);
  switch (tile) {
    case 1:
      FCUDA_TS("k_ink2_attend_flash_gqa_split", gf,
               (k_ink2_attend_flash_gqa_split<T, NVFP4, 1, SingleSplit><<<gf, INK2_FLASH_WARPS * 32, 0, g_stream>>>(
                   q, r, sinks, relBias, kcache, vcache, scratch, meta, heads, kvHeads, headDim, relLen, extent, window,
                   cap, scale, splits, sq, kscale, vscale)));
      break;
    case 2:
      FCUDA_TS("k_ink2_attend_flash_gqa_split", gf,
               (k_ink2_attend_flash_gqa_split<T, NVFP4, 2, SingleSplit><<<gf, INK2_FLASH_WARPS * 32, 0, g_stream>>>(
                   q, r, sinks, relBias, kcache, vcache, scratch, meta, heads, kvHeads, headDim, relLen, extent, window,
                   cap, scale, splits, sq, kscale, vscale)));
      break;
    case 3:
      FCUDA_TS("k_ink2_attend_flash_gqa_split", gf,
               (k_ink2_attend_flash_gqa_split<T, NVFP4, 3, SingleSplit><<<gf, INK2_FLASH_WARPS * 32, 0, g_stream>>>(
                   q, r, sinks, relBias, kcache, vcache, scratch, meta, heads, kvHeads, headDim, relLen, extent, window,
                   cap, scale, splits, sq, kscale, vscale)));
      break;
    case 4:
      FCUDA_TS("k_ink2_attend_flash_gqa_split", gf,
               (k_ink2_attend_flash_gqa_split<T, NVFP4, 4, SingleSplit><<<gf, INK2_FLASH_WARPS * 32, 0, g_stream>>>(
                   q, r, sinks, relBias, kcache, vcache, scratch, meta, heads, kvHeads, headDim, relLen, extent, window,
                   cap, scale, splits, sq, kscale, vscale)));
      break;
    case 6:
      FCUDA_TS("k_ink2_attend_flash_gqa_split", gf,
               (k_ink2_attend_flash_gqa_split<T, NVFP4, 6, SingleSplit><<<gf, INK2_FLASH_WARPS * 32, 0, g_stream>>>(
                   q, r, sinks, relBias, kcache, vcache, scratch, meta, heads, kvHeads, headDim, relLen, extent, window,
                   cap, scale, splits, sq, kscale, vscale)));
      break;
    case 8:
      FCUDA_TS("k_ink2_attend_flash_gqa_split", gf,
               (k_ink2_attend_flash_gqa_split<T, NVFP4, 8, SingleSplit><<<gf, INK2_FLASH_WARPS * 32, 0, g_stream>>>(
                   q, r, sinks, relBias, kcache, vcache, scratch, meta, heads, kvHeads, headDim, relLen, extent, window,
                   cap, scale, splits, sq, kscale, vscale)));
      break;
  }
}

// Launches the split attend; false (nothing launched) when the shape keeps the
// reference: the chunk maxes need headDim / 2 >= INK2_ATS_CHUNKS doubles of out and
// the parked max needs an even relLen >= 2 (8-byte aligned rows). blockIdx.z is the
// sequence of sq; every sequence's r and out rows must keep that alignment. T is the
// cache element; each instantiation keeps its own shared-memory opt-in state, as the
// attribute is per kernel.
template <class T, bool NVFP4 = false, bool AsymK8V4 = false, bool Packed = false>
static bool ink2_attend_split(const float *q, const float *r, const float *sinks, const float *relBias,
                              const T *kcache, const T *vcache, double *scores, float *out, const float *meta,
                              int heads, int kvHeads, int headDim, int relLen, int extent, int window, int cap,
                              float scale, const Ink2Seq &sq, int C, const void *kscale = nullptr,
                              const void *vscale = nullptr, bool packed_tree = false) {
  constexpr bool kVNVFP4 = NVFP4 || AsymK8V4;
  // Size chunk count to the layer's maximum live key span: local sliding-window
  // layers (window=128) and small/medium global caches (cap<=4096) keep 8 chunks
  // (192 blocks at 24 heads) so short/windowed decode does not pay 4x block launch
  // overhead across 47 visits; deep global caches (cap>4096) widen to 16 chunks.
  const int maxKeys = (window > 0 && window < cap) ? window : cap;
  int chunks = maxKeys > 4096 ? 16 : 8;
  if (chunks > INK2_ATS_CHUNKS) chunks = INK2_ATS_CHUNKS;
  if (!ink2_ats_enabled() || headDim / 2 < chunks || chunks < 1 || (headDim & 31) != 0 || relLen < 2 ||
      (relLen & 1) != 0 || ((uintptr_t)r & 7) != 0 || ((uintptr_t)out & 7) != 0 || (sq.r & 1) != 0 ||
      (sq.out & 1) != 0)
    return false;
  // the opt-in is per kernel and per staging footprint: exact stages exps and weights,
  // the tree only weights
  const bool exact = Packed ? !packed_tree : ink2_ats_exact();
  size_t osmem = (size_t)cap * (exact ? sizeof(double) + sizeof(float) : sizeof(float));
  static size_t optin[2] = {0, 0}, refused[2] = {0, 0};
  const int k = exact ? 0 : 1;
  bool staged = true;
  if (osmem > optin[k]) {
    const cudaError_t e =
        refused[k] != 0 && osmem >= refused[k] ? cudaErrorInvalidValue
        : exact ? cudaFuncSetAttribute(k_ink2_attend_out<true, T, kVNVFP4, AsymK8V4, Packed>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)osmem)
                : cudaFuncSetAttribute(k_ink2_attend_out_tree<true, T, kVNVFP4, AsymK8V4, Packed>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       (int)osmem);
    if (e != cudaSuccess) {
      cudaGetLastError();
      if (refused[k] == 0 || osmem < refused[k]) refused[k] = osmem;
      staged = false;
    } else {
      optin[k] = osmem;
    }
  }
  if (!staged) osmem = 0;
  const bool gqaFlashOK = kvHeads > 0 && heads >= kvHeads && (heads % kvHeads) == 0;
  if (!Packed && !AsymK8V4 && ink2_ats_flash() && ink2_ats_swa_flash() && headDim == 128 && window > 0 && window <= 256 &&
      gqaFlashOK) {
    ink2_launch_flash_gqa_split<T, NVFP4, true>(q, r, sinks, relBias, kcache, vcache, out, meta, heads, kvHeads,
                                                headDim, relLen, extent, window, cap, scale, 1, sq, C, kscale, vscale);
    return true;
  }
  if (!Packed && !AsymK8V4 && ink2_ats_flash() && headDim == 128 && window == 0 && maxKeys >= 256 && gqaFlashOK) {
    // NVFP4 uses 128 regs/thread (max 4 blocks/SM on 188-SM sm_120 -> 752 blocks = 94 splits);
    // FP8/FP16 use 95-96 regs/thread (5 blocks/SM -> 940 blocks -> 117 splits).
    int splits = maxKeys >= 131072 ? (NVFP4 ? 94 : 117)
               : maxKeys >= 32768  ? 64
               : maxKeys >= 8192   ? 32
               : maxKeys >= 2048   ? 16
               : 8;
    if (const char *spEnv = getenv("FAK_INK2_FLASH_SPLITS")) {
      const int sv = atoi(spEnv);
      if (sv >= 4) splits = sv;
    }
    if (splits > INK2_FLASH_MAX_SPLITS) splits = INK2_FLASH_MAX_SPLITS;
    const int maxFit = (int)((size_t)cap * 2 / 130);
    if (splits > maxFit) splits = maxFit;
    if (splits >= 4) {
      const dim3 gc(heads, 1, C);
      ink2_launch_flash_gqa_split<T, NVFP4, false>(q, r, sinks, relBias, kcache, vcache, (float *)scores, meta, heads,
                                                   kvHeads, headDim, relLen, extent, window, cap, scale, splits, sq, C,
                                                   kscale, vscale);
      FCUDA_TS("k_ink2_attend_flash_combine", gc,
               (k_ink2_attend_flash_combine<<<gc, 128, 0, g_stream>>>((const float *)scores, out, heads, headDim, cap,
                                                                      splits, sq)));
      return true;
    }
  }
  const dim3 g1(heads, chunks, C), g3(heads, headDim / 32, C);
  FCUDA_TS("k_ink2_attend_scores", g1, (k_ink2_attend_scores<T, NVFP4, AsymK8V4, Packed><<<g1, INK2_ATS_WARPS * 32, 0, g_stream>>>(
                                           q, r, sinks, relBias, kcache, scores, out, meta, heads, kvHeads, headDim,
                                           relLen, extent, window, cap, scale, sq, kscale)));
  FCUDA_TS("k_ink2_attend_exp", g1, k_ink2_attend_exp<<<g1, 256, 0, g_stream>>>(scores, out, (float *)r, meta, headDim,
                                                                                  relLen, window, cap, chunks, sq));
  const int othreads = (INK2_ATT_THREADS / headDim) * 32;
  if (!exact) {
    if (staged) {
      FCUDA_TS("k_ink2_attend_out_tree", g3, (k_ink2_attend_out_tree<true, T, kVNVFP4, AsymK8V4, Packed><<<g3, INK2_ATS_TREE_GROUPS * 32, osmem, g_stream>>>(
                                                 scores, vcache, r, out, meta, heads, kvHeads, headDim, relLen, window, cap, sq, vscale)));
    } else {
      FCUDA_TS("k_ink2_attend_out_tree_tiled", g3,
               (k_ink2_attend_out_tree_tiled<T, kVNVFP4, AsymK8V4, Packed><<<g3, INK2_ATS_TREE_GROUPS * 32, 0, g_stream>>>(
                   scores, vcache, r, out, meta, heads, kvHeads, headDim, relLen, window, cap, sq, vscale)));
    }
  } else if (staged) {
    FCUDA_TS("k_ink2_attend_out", g3, (k_ink2_attend_out<true, T, kVNVFP4, AsymK8V4, Packed><<<g3, othreads, osmem, g_stream>>>(
                                          scores, vcache, r, out, meta, heads, kvHeads, headDim, relLen, window, cap, sq, vscale)));
  } else {
    FCUDA_TS("k_ink2_attend_out_tiled", g3, (k_ink2_attend_out_tiled<T, kVNVFP4, AsymK8V4, Packed><<<g3, othreads, 0, g_stream>>>(
                                                scores, vcache, r, out, meta, heads, kvHeads, headDim, relLen, window,
                                                cap, sq, vscale)));
  }
  return true;
}
