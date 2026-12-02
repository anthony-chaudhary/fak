// v41_prefill_routed.cuh - device-side routed MoE for one DS4.1 prefill layer (ticket
// ds41-prefill-gemm-20261202, step 5: fused routed layer).
//
// The per-projection panel (fcuda_v41_prefill_gemm_panel_staged) still returns to the host between
// gate, up, SwiGLU and down for every expert group. This entry point keeps the whole routed layer on
// g_stream: one call per layer, with the layer's routing list uploaded once by the caller.
//
// Inputs:
//   * the staged blob of the layer's used experts (ticket slot/gen from v41_prefill_stage.cuh). The
//     blob holds, for each used expert u in group order, its gate [I,H], up [I,H] and down [H,I] raw
//     IQ super-block bytes back to back. stride = 2*gb + db, gb = I*(H/256)*bps, db = H*(I/256)*bps.
//   * dX: T x H f32 activations (device), row-major.
//   * dRowF / dWtF: P (token row, route weight) pairs, GROUPED by used expert. Row ids are stored as
//     f32 (exact for T < 2^24) so the routing list lives in one F32 device tensor per field.
//   * hGroupOff: host array of U+1 offsets; group u covers pairs [off[u], off[u+1]).
//     A token appears at most once inside a group (the caller refuses duplicate picks), so the
//     scatter-add needs no atomics.
//
// Per group (n rows, sequential on g_stream):
//   gather X rows -> fp16 [n,H];
//   dequant gate -> fp16 [I,H], HGEMM -> G f32 [n,I]; dequant up -> U f32 [n,I];
//   SwiGLU with the swiglu_limit clamp (gate clamped above, up clamped both sides) -> fp16 A [n,I];
//   dequant down -> fp16 [H,I], HGEMM -> D f32 [n,H];
//   scatter-add w * D into dOut[row] (f32).
// dOut is zeroed on entry. Operands are fp16 with f32 accumulation; the witness reference uses the
// same fp16 operands, so the only difference is accumulation order.
//
// Device defenses (independent of the host checks in cuda_v41_prefill_routed.go):
//   * the gather and scatter bounds-check each row id against T: an out-of-range gather row is zero
//     filled, an out-of-range scatter row is skipped. The host refuses such rows before launch.
//   * fp16 range guard: one flag word is set (atomicOr) whenever an fp16 operand would exceed
//     FCUDA_V41R_FP16_BOUND in magnitude (or be NaN): the input X before the gather rounding, and the
//     SwiGLU activation before its fp16 rounding. The flag is read back once at the end of the layer;
//     if set, the routed output is invalid and the call returns 5, and the caller runs the
//     per-projection f32 arm for that layer.
//
// The scratch (fp16 operands, gathered rows, SwiGLU activations, projections, guard flag) is reserved
// once for the largest T so the routed layer never calls fcuda_malloc/fcuda_free (cudaFree synchronizes
// the device, which would serialize the copy stream). The per-projection fp16 weight scratch is private
// to this file, so it does not alias the staged GEMM scratch.
//
// Included after v41_prefill_stage.cuh in the canonical TU (cuda_kernels.cu).
//
// Return codes: 0 success; 1 refused (not reserved for this H/I/T, bad slot or stale generation, slot
// not IN_USE after compute wait, blob too small, bad geometry); 2 not reserved; 3 + dequant code;
// 5 fp16 range guard tripped (output invalid, run the f32 arm); 100 + cublasStatus_t when an HGEMM
// failed; 1000 + cudaError_t for a CUDA failure.

#ifndef FAK_V41_PREFILL_ROUTED_CUH
#define FAK_V41_PREFILL_ROUTED_CUH

#define FCUDA_V41R_FP16_BOUND 60000.f

struct fcuda_v41_routed_scratch {
  __half *xg = nullptr;   // tmax x H fp16, gathered rows
  __half *a = nullptr;    // tmax x I fp16, SwiGLU activations
  float *g = nullptr;     // tmax x I f32, gate projection
  float *u = nullptr;     // tmax x I f32, up projection
  float *d = nullptr;     // tmax x H f32, down projection
  __half *w = nullptr;    // I*H fp16, one dequantized projection at a time
  unsigned int *ovf = nullptr;  // 1 word, fp16 range guard flag (0 clear, 1 tripped)
  int tmax = 0, h = 0, i = 0;
};

static fcuda_v41_routed_scratch g_v41r;

static void fcuda_v41r_free_all(void) {
  if (g_v41r.xg) fcuda_free(g_v41r.xg);
  if (g_v41r.a) fcuda_free(g_v41r.a);
  if (g_v41r.g) fcuda_free(g_v41r.g);
  if (g_v41r.u) fcuda_free(g_v41r.u);
  if (g_v41r.d) fcuda_free(g_v41r.d);
  if (g_v41r.w) fcuda_free(g_v41r.w);
  if (g_v41r.ovf) fcuda_free(g_v41r.ovf);
  g_v41r = fcuda_v41_routed_scratch();
}

// fcuda_v41_routed_reserve: allocate the routed scratch once for up to tmax rows of an H x I layer.
// All or nothing. A repeat call with the same H and I and tmax <= the reservation returns 0; a different
// geometry or a larger tmax returns 1 and changes nothing. Returns 2 on allocation failure (rolled back).
extern "C" int fcuda_v41_routed_reserve(int tmax, int H, int I) {
  if (tmax <= 0 || H <= 0 || I <= 0 || H % 256 != 0 || I % 256 != 0) return 1;
  if (g_v41r.xg) return (g_v41r.h == H && g_v41r.i == I && tmax <= g_v41r.tmax) ? 0 : 1;
  const size_t T = (size_t)tmax;
  fcuda_v41_routed_scratch s;
  s.tmax = tmax; s.h = H; s.i = I;
  s.xg = (__half *)fcuda_malloc(T * H * sizeof(__half));
  s.a = (__half *)fcuda_malloc(T * I * sizeof(__half));
  s.g = (float *)fcuda_malloc(T * I * sizeof(float));
  s.u = (float *)fcuda_malloc(T * I * sizeof(float));
  s.d = (float *)fcuda_malloc(T * H * sizeof(float));
  s.w = (__half *)fcuda_malloc((size_t)I * H * sizeof(__half));
  s.ovf = (unsigned int *)fcuda_malloc(sizeof(unsigned int));
  g_v41r = s;
  if (!s.xg || !s.a || !s.g || !s.u || !s.d || !s.w || !s.ovf) {
    fcuda_v41r_free_all();
    return 2;
  }
  return 0;
}

// Gather one row per block. A row id outside [0,T) is zero filled, never read.
__global__ void k_v41r_gather16(const float *__restrict__ X, const float *__restrict__ rowF,
                                __half *__restrict__ Xg, int H, int T) {
  const int i = blockIdx.x;
  const int ri = __float2int_rn(rowF[i]);
  __half *dst = Xg + (size_t)i * H;
  if (ri < 0 || ri >= T) {
    for (int h = threadIdx.x; h < H; h += blockDim.x) dst[h] = __float2half(0.f);
    return;
  }
  const float *src = X + (size_t)ri * (size_t)H;
  for (int h = threadIdx.x; h < H; h += blockDim.x) dst[h] = __float2half(src[h]);
}

// Range guard over the layer input: flags any X element the fp16 gather cannot hold safely.
__global__ void k_v41r_ovf_input(const float *__restrict__ X, long long n, unsigned int *ovf) {
  for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
       k += (long long)gridDim.x * blockDim.x) {
    if (!(fabsf(X[k]) <= FCUDA_V41R_FP16_BOUND)) atomicOr(ovf, 1u);
  }
}

__global__ void k_v41r_swiglu16(const float *__restrict__ G, const float *__restrict__ Uu,
                                __half *__restrict__ A, long long n, float limit,
                                unsigned int *ovf) {
  for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
       k += (long long)gridDim.x * blockDim.x) {
    float g = G[k];
    float u = Uu[k];
    if (limit > 0.f) {
      g = fminf(g, limit);
      u = fmaxf(-limit, fminf(u, limit));
    }
    const float s = g / (1.f + expf(-g));
    const float v = s * u;
    if (!(fabsf(v) <= FCUDA_V41R_FP16_BOUND)) atomicOr(ovf, 1u);
    A[k] = __float2half(v);
  }
}

// Weighted scatter-add of one group row. A row id outside [0,T) is skipped.
__global__ void k_v41r_scatter(const float *__restrict__ D, const float *__restrict__ rowF,
                               const float *__restrict__ wF, float *__restrict__ out, int H, int T) {
  const int i = blockIdx.x;
  const int ri = __float2int_rn(rowF[i]);
  if (ri < 0 || ri >= T) return;
  const float w = wF[i];
  float *dst = out + (size_t)ri * (size_t)H;
  const float *src = D + (size_t)i * H;
  for (int h = threadIdx.x; h < H; h += blockDim.x) dst[h] += w * src[h];
}

// fcuda_v41r_gemm16: Y[P,out] (f32) = X[P,in] (fp16) @ W[out,in]^T (fp16), F32 accumulate. The same
// cublasGemmEx shape as fcuda_matmul_f16_status (colMajor == 0), without its per-call scratch.
static int fcuda_v41r_gemm16(const __half *Wh, const __half *Xh, float *Y, int out, int in, int P) {
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  FCUDA_TS("cublas_gemm_ex", dim3(out, P), st = cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, out, P, in,
                                         &alpha, Wh, CUDA_R_16F, in, Xh, CUDA_R_16F, in,
                                         &beta, Y, CUDA_R_32F, out,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return st == CUBLAS_STATUS_SUCCESS ? 0 : 100 + (int)st;
}

// fcuda_v41_prefill_routed_layer: the routed MoE of one prefill layer over a staged blob. See the
// header comment for the layout, the grouping contract and the fp16 range guard.
extern "C" int fcuda_v41_prefill_routed_layer(int slot, unsigned long long gen, int fmt,
                                              const float *dX, const float *dRowF, const float *dWtF,
                                              const int *hGroupOff, int U, int H, int I, int T,
                                              float limit, float *dOut) {
  if (!dX || !dRowF || !dWtF || !hGroupOff || !dOut || U <= 0 || H <= 0 || I <= 0 || T <= 0 ||
      H % 256 != 0 || I % 256 != 0 || fmt < 0 || fmt > 2)
    return 1;
  if (!g_v41r.xg) return 2;
  if (g_v41r.h != H || g_v41r.i != I || T > g_v41r.tmax) return 1;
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
  cudaError_t me = cudaSuccess;
  FCUDA_TS("fill", dim3(0, 0), me = cudaMemsetAsync(dOut, 0, sizeof(float) * (size_t)T * H, g_stream));
  int st = fcuda_v41_stage_status(me, "routed zero");
  if (st) return st;
  FCUDA_TS("fill", dim3(0, 0), me = cudaMemsetAsync(g_v41r.ovf, 0, sizeof(unsigned int), g_stream));
  st = fcuda_v41_stage_status(me, "routed guard clear");
  if (st) return st;
  {
    const long long xn = (long long)T * H;
    long long xb = (xn + 255) / 256;
    const int xblocks = (int)(xb > 4096 ? 4096 : xb);
    FCUDA_TS("k_v41r_ovf_input", xblocks, k_v41r_ovf_input<<<xblocks, 256, 0, g_stream>>>(dX, xn, g_v41r.ovf));
    st = fcuda_v41_stage_status(cudaGetLastError(), "routed input guard");
    if (st) return st;
  }
  for (int u = 0; u < U; u++) {
    const int base = hGroupOff[u];
    const int n = hGroupOff[u + 1] - base;
    if (n <= 0) continue;
    const unsigned char *blob = s.dev + (size_t)u * stride;
    const float *rowF = dRowF + base;
    const float *wtF = dWtF + base;
    FCUDA_TS("k_v41r_gather16", n, k_v41r_gather16<<<n, 256, 0, g_stream>>>(dX, rowF, g_v41r.xg, H, T));
    st = fcuda_v41_stage_status(cudaGetLastError(), "routed gather");
    if (st) return st;
    // gate and up: dequant to fp16 [I,H], then HGEMM against the gathered rows.
    int rc = fcuda_v41_prefill_dequant_fp16(fmt, blob, (unsigned short *)g_v41r.w, I, H);
    if (rc) return 3 + rc;
    rc = fcuda_v41r_gemm16(g_v41r.w, g_v41r.xg, g_v41r.g, I, H, n);
    if (rc) return rc;
    rc = fcuda_v41_prefill_dequant_fp16(fmt, blob + gb, (unsigned short *)g_v41r.w, I, H);
    if (rc) return 3 + rc;
    rc = fcuda_v41r_gemm16(g_v41r.w, g_v41r.xg, g_v41r.u, I, H, n);
    if (rc) return rc;
    const long long elems = (long long)n * I;
    const int blocks = (int)((elems + 255) / 256);
    FCUDA_TS("k_v41r_swiglu16", blocks, k_v41r_swiglu16<<<blocks, 256, 0, g_stream>>>(g_v41r.g, g_v41r.u, g_v41r.a, elems, limit, g_v41r.ovf));
    st = fcuda_v41_stage_status(cudaGetLastError(), "routed swiglu");
    if (st) return st;
    // down: dequant to fp16 [H,I], HGEMM against the SwiGLU activations, then weighted scatter.
    rc = fcuda_v41_prefill_dequant_fp16(fmt, blob + 2 * gb, (unsigned short *)g_v41r.w, H, I);
    if (rc) return 3 + rc;
    rc = fcuda_v41r_gemm16(g_v41r.w, g_v41r.a, g_v41r.d, H, I, n);
    if (rc) return rc;
    FCUDA_TS("k_v41r_scatter", n, k_v41r_scatter<<<n, 256, 0, g_stream>>>(g_v41r.d, rowF, wtF, dOut, H, T));
    st = fcuda_v41_stage_status(cudaGetLastError(), "routed scatter");
    if (st) return st;
  }
  // One guard read per layer. The stream is synchronized before the flag is inspected.
  unsigned int tripped = 0;
  cudaError_t mc = cudaSuccess;
  FCUDA_TS("readback", dim3(0, 0), mc = cudaMemcpyAsync(&tripped, g_v41r.ovf, sizeof(unsigned int),
                                              cudaMemcpyDeviceToHost, g_stream));
  st = fcuda_v41_stage_status(mc, "routed guard read");
  if (st) return st;
  st = fcuda_v41_stage_status(cudaStreamSynchronize(g_stream), "routed guard sync");
  if (st) return st;
  if (tripped) return 5;
  return 0;
}

#endif  // FAK_V41_PREFILL_ROUTED_CUH
