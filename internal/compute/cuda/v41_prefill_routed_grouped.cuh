// v41_prefill_routed_grouped.cuh - grouped (bucketed) variant of the fused device routed MoE for one
// DS4.1 prefill layer (ticket ds41-prefill-gemm-20261202, V2: grouped expert GEMMs).
//
// The per-expert entry (fcuda_v41_prefill_routed_layer, v41_prefill_routed.cuh) launches seven kernels
// and three cuBLAS calls per used expert. At real routing (~384 experts touched per 2048-token ubatch,
// ~32 rows each) those launches dominate. This entry point batches the used experts instead:
//
//   * Buckets. Experts are bucketed by their row count rounded up to a power of two C (cap). Every
//     expert in a bucket is padded to C rows, so one bucket is a uniform batch. Padding is at most 2x
//     the real rows of an expert.
//   * Chunks. A bucket is split into chunks of K experts, K = min(slab experts, 2*T / C). The chunk
//     bound keeps K*C rows inside the 2*T row scratch, and the slab bound keeps one projection of K
//     experts inside the slab reservation.
//   * Per chunk (all on g_stream, one launch each unless noted):
//       gather   one block per padded slot: X rows -> fp16 Xg [K, C, H]; pad slots zero filled;
//       dequant  ONE launch for all K experts of a projection (gate, then up, then down) into the
//                fp16 slab [K, out, in]; the expert index table selects each blob slot;
//       GEMM     cublasGemmStridedBatchedEx over K, one call per projection (uniform m, n, k, strides);
//       SwiGLU   one launch over K*C*I elements;
//       scatter  one block per padded slot: route-weighted atomicAdd into dOut; pad slots skip.
//
// Index tables. The host builds the schedule (bucket order, chunk records, the padded source table
// src[slot] = global pair index or -1 for padding) once per call and uploads it with two async copies
// before the first kernel. The host buffers are reserved once, so the call allocates nothing.
//
// Numerics. Operands are the same fp16 values as the per-expert entry (dequantized IQ weights, fp16
// gathered rows, fp16 SwiGLU activations) with f32 accumulation. The GEMM shapes differ (batched and
// padded), so the accumulation order differs. The scatter sums each token's contributions from several
// experts with atomicAdd, so the summation order is not fixed across runs. Both are within the
// scale-normalized tolerance of the per-expert entry; this path is not bit-identical to it.
//
// fp16 range guard: the same guard as the per-expert entry (input |x| and SwiGLU activations above
// FCUDA_V41R_FP16_BOUND, or NaN, set one flag word; the call returns 5 and the output is invalid).
//
// Included after v41_prefill_routed.cuh in the canonical TU (cuda_kernels.cu): it uses g_v41r kernels
// (k_v41r_ovf_input, k_v41r_swiglu16), the stage ring, g_blas and g_stream.
//
// Return codes: 0 success; 1 refused (not reserved for this H/I/E/T, bad slot or stale generation, slot
// not IN_USE after compute wait, blob too small, bad geometry, schedule overflow); 2 not reserved; 3 +
// dequant code; 5 fp16 range guard tripped; 100 + cublasStatus_t when a GEMM failed; 1000 + cudaError_t
// for a CUDA failure.

#ifndef FAK_V41_PREFILL_ROUTED_GROUPED_CUH
#define FAK_V41_PREFILL_ROUTED_GROUPED_CUH

struct fcuda_v41_grouped_scratch {
  __half *xg = nullptr;     // 2*tmax x H fp16: gathered rows of one chunk [K, C, H]
  __half *a = nullptr;      // 2*tmax x I fp16: SwiGLU activations of one chunk [K, C, I]
  float *g = nullptr;       // 2*tmax x I f32: gate projection [K, C, I]
  float *u = nullptr;       // 2*tmax x I f32: up projection [K, C, I]
  float *d = nullptr;       // 2*tmax x H f32: down projection [K, C, H]
  __half *slab = nullptr;   // kmax x I*H fp16: dequantized weights of one projection for K experts
  int *dExp = nullptr;      // E ints: blob slot (expert) per schedule position
  int *dSrc = nullptr;      // padcap ints: source pair index per padded slot, -1 = padding
  unsigned int *ovf = nullptr;  // 1 word, fp16 range guard flag
  int *hExp = nullptr;      // host mirror of dExp
  int *hSrc = nullptr;      // host mirror of dSrc
  int *hChunk = nullptr;    // host chunk records, 4 ints each: C, K, expBase, srcBase
  int tmax = 0, e = 0, h = 0, i = 0, kmax = 0, padcap = 0, chunkcap = 0;
};

static fcuda_v41_grouped_scratch g_v41g;

static void fcuda_v41g_free_all(void) {
  if (g_v41g.xg) fcuda_free(g_v41g.xg);
  if (g_v41g.a) fcuda_free(g_v41g.a);
  if (g_v41g.g) fcuda_free(g_v41g.g);
  if (g_v41g.u) fcuda_free(g_v41g.u);
  if (g_v41g.d) fcuda_free(g_v41g.d);
  if (g_v41g.slab) fcuda_free(g_v41g.slab);
  if (g_v41g.dExp) fcuda_free(g_v41g.dExp);
  if (g_v41g.dSrc) fcuda_free(g_v41g.dSrc);
  if (g_v41g.ovf) fcuda_free(g_v41g.ovf);
  free(g_v41g.hExp);
  free(g_v41g.hSrc);
  free(g_v41g.hChunk);
  g_v41g = fcuda_v41_grouped_scratch();
}

// fcuda_v41_routed_grouped_reserve: reserve the grouped scratch for up to tmax rows, E experts in the
// blob, and an H x I layer. slab_bytes bounds the fp16 weight slab (K experts of one projection); it
// must hold at least one expert, else the call returns 1. All or nothing. A repeat call with the same
// H and I and tmax <= the reservation and E <= the reservation returns 0; any other change returns 1.
// Returns 2 on allocation failure (rolled back).
extern "C" int fcuda_v41_routed_grouped_reserve(int tmax, int E, int H, int I, size_t slab_bytes) {
  if (tmax <= 0 || E <= 0 || H <= 0 || I <= 0 || H % 256 != 0 || I % 256 != 0) return 1;
  if (g_v41g.xg)
    return (g_v41g.h == H && g_v41g.i == I && tmax <= g_v41g.tmax && E <= g_v41g.e) ? 0 : 1;
  const size_t per_expert = (size_t)I * H * sizeof(__half);
  size_t kmax = slab_bytes / per_expert;
  if (kmax < 1) return 1;
  if (kmax > (size_t)E) kmax = (size_t)E;
  fcuda_v41_grouped_scratch s;
  s.tmax = tmax; s.e = E; s.h = H; s.i = I;
  s.kmax = (int)kmax;
  s.padcap = 2 * tmax * E;
  s.chunkcap = E + 32;
  const size_t R = (size_t)2 * (size_t)tmax;
  s.xg = (__half *)fcuda_malloc(R * H * sizeof(__half));
  s.a = (__half *)fcuda_malloc(R * I * sizeof(__half));
  s.g = (float *)fcuda_malloc(R * I * sizeof(float));
  s.u = (float *)fcuda_malloc(R * I * sizeof(float));
  s.d = (float *)fcuda_malloc(R * H * sizeof(float));
  s.slab = (__half *)fcuda_malloc(kmax * per_expert);
  s.dExp = (int *)fcuda_malloc((size_t)E * sizeof(int));
  s.dSrc = (int *)fcuda_malloc((size_t)s.padcap * sizeof(int));
  s.ovf = (unsigned int *)fcuda_malloc(sizeof(unsigned int));
  s.hExp = (int *)malloc((size_t)E * sizeof(int));
  s.hSrc = (int *)malloc((size_t)s.padcap * sizeof(int));
  s.hChunk = (int *)malloc((size_t)s.chunkcap * 4 * sizeof(int));
  g_v41g = s;
  if (!s.xg || !s.a || !s.g || !s.u || !s.d || !s.slab || !s.dExp || !s.dSrc || !s.ovf ||
      !s.hExp || !s.hSrc || !s.hChunk) {
    fcuda_v41g_free_all();
    return 2;
  }
  return 0;
}

// Batched dequant of K experts of one projection in one launch. Expert j of the chunk is blob slot
// expv[j] (device table). The projection is [out, in] at proj_off inside each expert's blob stride, and
// lands at slab + j*out*in. One warp per super-block; the lane decode is the one of the per-expert path.
template <int FMT>
__global__ void k_v41g_dequant(const unsigned char *__restrict__ blob, const int *__restrict__ expv,
                               __half *__restrict__ slab, int k, int out, int in, long long stride,
                               long long proj_off) {
  const long long nsb = (long long)out * (in / 256);
  const long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= (long long)k * nsb) return;
  const long long j = warp / nsb;
  const long long sb = warp - j * nsb;
  const unsigned char *blk = blob + (size_t)expv[j] * (size_t)stride + (size_t)proj_off +
                             (size_t)sb * (FMT == 0 ? 66 : (FMT == 1 ? 74 : 56));
  __half *dst = slab + (size_t)j * (size_t)out * (size_t)in + (size_t)sb * 256 + 8 * lane;
  if (FMT == 0) fcuda_v41pd_iq2xxs_lane(blk, lane, dst);
  else if (FMT == 1) fcuda_v41pd_iq2xs_lane(blk, lane, dst);
  else fcuda_v41pd_iq1m_lane(blk, lane, dst);
}

static int fcuda_v41g_dequant(int fmt, const unsigned char *blob, const int *expv, __half *slab, int k,
                              int out, int in, long long stride, long long proj_off) {
  const long long total = (long long)k * out * (in / 256);
  const int threads = 256;
  const long long blocks = (total * 32 + threads - 1) / threads;
  if (fmt == 0) {
    FCUDA_TS("k_v41g_dequant", (unsigned int)blocks, k_v41g_dequant<0><<<(unsigned int)blocks, threads, 0, g_stream>>>(blob, expv, slab, k, out, in, stride, proj_off));
  } else if (fmt == 1) {
    FCUDA_TS("k_v41g_dequant", (unsigned int)blocks, k_v41g_dequant<1><<<(unsigned int)blocks, threads, 0, g_stream>>>(blob, expv, slab, k, out, in, stride, proj_off));
  } else {
    FCUDA_TS("k_v41g_dequant", (unsigned int)blocks, k_v41g_dequant<2><<<(unsigned int)blocks, threads, 0, g_stream>>>(blob, expv, slab, k, out, in, stride, proj_off));
  }
  return (int)cudaGetLastError();
}

// Gather one padded slot per block. src < 0 (padding) or a row id outside [0,T) is zero filled.
__global__ void k_v41g_gather(const float *__restrict__ X, const float *__restrict__ rowF,
                              const int *__restrict__ src, __half *__restrict__ Xg, int H, int T) {
  const int s = blockIdx.x;
  const int si = src[s];
  __half *dst = Xg + (size_t)s * H;
  const int ri = si >= 0 ? __float2int_rn(rowF[si]) : -1;
  if (ri < 0 || ri >= T) {
    for (int h = threadIdx.x; h < H; h += blockDim.x) dst[h] = __float2half(0.f);
    return;
  }
  const float *x = X + (size_t)ri * (size_t)H;
  for (int h = threadIdx.x; h < H; h += blockDim.x) dst[h] = __float2half(x[h]);
}

// Route-weighted scatter of one padded slot per block. Padding and out-of-range rows are skipped.
// Several experts of a chunk can hit the same token row, so the adds are atomic.
__global__ void k_v41g_scatter(const float *__restrict__ D, const float *__restrict__ rowF,
                               const float *__restrict__ wF, const int *__restrict__ src,
                               float *__restrict__ out, int H, int T) {
  const int s = blockIdx.x;
  const int si = src[s];
  if (si < 0) return;
  const int ri = __float2int_rn(rowF[si]);
  if (ri < 0 || ri >= T) return;
  const float w = wF[si];
  float *dst = out + (size_t)ri * (size_t)H;
  const float *sr = D + (size_t)s * H;
  for (int h = threadIdx.x; h < H; h += blockDim.x) atomicAdd(dst + h, w * sr[h]);
}

// Strided-batched HGEMM over K experts: Y[k][C,out] (f32) = Xb[k][C,in] (fp16) @ W[k][out,in]^T (fp16).
// Every expert of a chunk has the same m, n, k, so one cuBLAS call covers the chunk.
static int fcuda_v41g_gemm_sb(const __half *Wslab, const __half *Xb, float *Y, int out, int in, int C, int k) {
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasGemmStridedBatchedEx(
      g_blas, CUBLAS_OP_T, CUBLAS_OP_N, out, C, in, &alpha,
      Wslab, CUDA_R_16F, in, (long long)out * in,
      Xb, CUDA_R_16F, in, (long long)C * in,
      &beta, Y, CUDA_R_32F, out, (long long)C * out,
      k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st == CUBLAS_STATUS_SUCCESS ? 0 : 100 + (int)st;
}

// fcuda_v41_prefill_routed_layer_grouped: the routed MoE of one prefill layer over a staged blob, with
// the used experts bucketed and batched. The arguments and the staged blob layout match
// fcuda_v41_prefill_routed_layer; U must be at most the reserved E. See the header comment.
extern "C" int fcuda_v41_prefill_routed_layer_grouped(int slot, unsigned long long gen, int fmt,
                                                      const float *dX, const float *dRowF, const float *dWtF,
                                                      const int *hGroupOff, int U, int H, int I, int T,
                                                      float limit, float *dOut) {
  if (!dX || !dRowF || !dWtF || !hGroupOff || !dOut || U <= 0 || H <= 0 || I <= 0 || T <= 0 ||
      H % 256 != 0 || I % 256 != 0 || fmt < 0 || fmt > 2)
    return 1;
  if (!g_v41g.xg) return 2;
  if (g_v41g.h != H || g_v41g.i != I || T > g_v41g.tmax || U > g_v41g.e) return 1;
  if (!fcuda_v41_stage_current(slot, gen)) return 1;
  if (fcuda_v41_stage_compute_wait(slot, gen) != 0) return 1;
  fcuda_v41_stage_slot &s = g_v41_stage_slots[slot];
  if (s.state != FCUDA_V41_STAGE_IN_USE) return 1;
  const size_t bps = fmt == 0 ? 66 : fmt == 1 ? 74 : 56;
  const size_t gb = (size_t)I * (H / 256) * bps;
  const size_t db = (size_t)H * (I / 256) * bps;
  const size_t stride = 2 * gb + db;
  if ((size_t)U * stride > s.used) return 1;
  const int P = hGroupOff[U];
  if (hGroupOff[0] != 0 || P < 0) return 1;
  for (int u = 0; u < U; u++) {
    if (hGroupOff[u] < 0 || hGroupOff[u] > P || hGroupOff[u + 1] < hGroupOff[u] ||
        hGroupOff[u + 1] - hGroupOff[u] > T) return 1;
  }

  // Host schedule: experts with rows, bucketed by padded row count C (a power of two), ascending C.
  // Each bucket is cut into chunks of K experts. Chunk c covers hChunk[4c..4c+3] = C, K, expBase, srcBase.
  int *hExp = g_v41g.hExp, *hSrc = g_v41g.hSrc, *hChunk = g_v41g.hChunk;
  int nexp = 0, npad = 0, nchunk = 0;
  for (int lev = 0; lev < 31; lev++) {
    const int Cc = 1 << lev;
    const int start = nexp;
    for (int u = 0; u < U; u++) {
      const int cnt = hGroupOff[u + 1] - hGroupOff[u];
      if (cnt <= 0) continue;
      int cap = 1;
      while (cap < cnt) cap <<= 1;
      if (cap == Cc) hExp[nexp++] = u;
    }
    if (nexp == start) continue;
    if ((long long)Cc > 2LL * T) return 1;
    int Kb = (int)((2LL * T) / Cc);
    if (Kb > g_v41g.kmax) Kb = g_v41g.kmax;
    if (Kb < 1) return 1;
    for (int j0 = start; j0 < nexp; j0 += Kb) {
      const int k = (nexp - j0) < Kb ? (nexp - j0) : Kb;
      if (nchunk >= g_v41g.chunkcap) return 1;
      hChunk[4 * nchunk + 0] = Cc;
      hChunk[4 * nchunk + 1] = k;
      hChunk[4 * nchunk + 2] = j0;
      hChunk[4 * nchunk + 3] = npad;
      nchunk++;
      for (int jj = 0; jj < k; jj++) {
        const int u = hExp[j0 + jj];
        const int cnt = hGroupOff[u + 1] - hGroupOff[u];
        for (int r = 0; r < Cc; r++) {
          if (npad >= g_v41g.padcap) return 1;
          hSrc[npad++] = r < cnt ? hGroupOff[u] + r : -1;
        }
      }
    }
  }

  cudaError_t me = cudaSuccess;
  FCUDA_TS("fill", dim3(0, 0), me = cudaMemsetAsync(dOut, 0, sizeof(float) * (size_t)T * H, g_stream));
  int st = fcuda_v41_stage_status(me, "grouped zero");
  if (st) return st;
  FCUDA_TS("fill", dim3(0, 0), me = cudaMemsetAsync(g_v41g.ovf, 0, sizeof(unsigned int), g_stream));
  st = fcuda_v41_stage_status(me, "grouped guard clear");
  if (st) return st;
  {
    const long long xn = (long long)T * H;
    long long xb = (xn + 255) / 256;
    const int xblocks = (int)(xb > 4096 ? 4096 : xb);
    FCUDA_TS("k_v41r_ovf_input", xblocks, k_v41r_ovf_input<<<xblocks, 256, 0, g_stream>>>(dX, xn, g_v41g.ovf));
    st = fcuda_v41_stage_status(cudaGetLastError(), "grouped input guard");
    if (st) return st;
  }
  if (nexp > 0) {
    cudaError_t mc = cudaSuccess;
    FCUDA_TS("h2d_upload", dim3(0, 0), mc = cudaMemcpyAsync(g_v41g.dExp, hExp, sizeof(int) * (size_t)nexp,
                                                cudaMemcpyHostToDevice, g_stream));
    st = fcuda_v41_stage_status(mc, "grouped expert table");
    if (st) return st;
  }
  if (npad > 0) {
    cudaError_t mc = cudaSuccess;
    FCUDA_TS("h2d_upload", dim3(0, 0), mc = cudaMemcpyAsync(g_v41g.dSrc, hSrc, sizeof(int) * (size_t)npad,
                                                cudaMemcpyHostToDevice, g_stream));
    st = fcuda_v41_stage_status(mc, "grouped source table");
    if (st) return st;
  }
  const unsigned char *blob = s.dev;
  for (int c = 0; c < nchunk; c++) {
    const int Cc = hChunk[4 * c + 0];
    const int k = hChunk[4 * c + 1];
    const int expBase = hChunk[4 * c + 2];
    const int srcBase = hChunk[4 * c + 3];
    const int slots = k * Cc;
    const int *expv = g_v41g.dExp + expBase;
    const int *srcv = g_v41g.dSrc + srcBase;
    FCUDA_TS("k_v41g_gather", slots, k_v41g_gather<<<slots, 256, 0, g_stream>>>(dX, dRowF, srcv, g_v41g.xg, H, T));
    st = fcuda_v41_stage_status(cudaGetLastError(), "grouped gather");
    if (st) return st;
    // gate and up: one batched dequant launch per projection, then one strided-batched HGEMM.
    int rc = fcuda_v41g_dequant(fmt, blob, expv, g_v41g.slab, k, I, H, (long long)stride, 0);
    if (rc) return 3 + rc;
    rc = fcuda_v41g_gemm_sb(g_v41g.slab, g_v41g.xg, g_v41g.g, I, H, Cc, k);
    if (rc) return rc;
    rc = fcuda_v41g_dequant(fmt, blob, expv, g_v41g.slab, k, I, H, (long long)stride, (long long)gb);
    if (rc) return 3 + rc;
    rc = fcuda_v41g_gemm_sb(g_v41g.slab, g_v41g.xg, g_v41g.u, I, H, Cc, k);
    if (rc) return rc;
    const long long elems = (long long)slots * I;
    const int blocks = (int)((elems + 255) / 256);
    FCUDA_TS("k_v41r_swiglu16", blocks, k_v41r_swiglu16<<<blocks, 256, 0, g_stream>>>(g_v41g.g, g_v41g.u, g_v41g.a, elems, limit, g_v41g.ovf));
    st = fcuda_v41_stage_status(cudaGetLastError(), "grouped swiglu");
    if (st) return st;
    // down: one batched dequant launch, one strided-batched HGEMM, then the weighted scatter.
    rc = fcuda_v41g_dequant(fmt, blob, expv, g_v41g.slab, k, H, I, (long long)stride, (long long)(2 * gb));
    if (rc) return 3 + rc;
    rc = fcuda_v41g_gemm_sb(g_v41g.slab, g_v41g.a, g_v41g.d, H, I, Cc, k);
    if (rc) return rc;
    FCUDA_TS("k_v41g_scatter", slots, k_v41g_scatter<<<slots, 256, 0, g_stream>>>(g_v41g.d, dRowF, dWtF, srcv, dOut, H, T));
    st = fcuda_v41_stage_status(cudaGetLastError(), "grouped scatter");
    if (st) return st;
  }
  unsigned int tripped = 0;
  cudaError_t mc = cudaSuccess;
  FCUDA_TS("readback", dim3(0, 0), mc = cudaMemcpyAsync(&tripped, g_v41g.ovf, sizeof(unsigned int),
                                              cudaMemcpyDeviceToHost, g_stream));
  st = fcuda_v41_stage_status(mc, "grouped guard read");
  if (st) return st;
  st = fcuda_v41_stage_status(cudaStreamSynchronize(g_stream), "grouped guard sync");
  if (st) return st;
  if (tripped) return 5;
  return 0;
}

#endif  // FAK_V41_PREFILL_ROUTED_GROUPED_CUH
