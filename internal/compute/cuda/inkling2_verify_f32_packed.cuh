// Same per-warp FMA and reduction order as k_ink2p_gemm_f32.
__global__ void k_ink2v_f32_packed(const float *W, const float *X, float *Y,
                                     int rows, int cols, int T, int panel) {
  ink2_pdl_enter();
  extern __shared__ float weights[];
  const int r = blockIdx.x;
  const float *wr = W + (size_t)r * cols;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) weights[i] = wr[i];
  __syncthreads();
  const int lane = threadIdx.x & 31;
  const int begin = blockIdx.y * panel;
  const int end = min(begin + panel, T);
  for (int t = begin + (threadIdx.x >> 5); t < end; t += 8) {
    const float *x = X + (size_t)t * cols;
    float sum = 0.f;
    for (int i = lane; i < cols; i += 32) sum = fmaf(weights[i], x[i], sum);
    sum = ink2_warp_sum(sum);
    if (lane == 0) Y[(size_t)t * rows + r] = sum;
  }
}

extern "C" int fcuda_ink2v_f32_packed(const float *W, const float *X, float *Y, int rows, int cols, int T) {
  if (rows < 1 || cols < 1 || cols > 8192 || T < 10 || T > 56) return (int)cudaErrorInvalidValue;
  const int panel = rows < 96 ? 16 : T;
  dim3 grid(rows, (T + panel - 1) / panel);
  FCUDA_TS("k_ink2v_f32_packed", grid,
           k_ink2v_f32_packed<<<grid, 256, (size_t)cols * sizeof(float), g_stream>>>(W, X, Y, rows, cols, T, panel));
  return (int)cudaGetLastError();
}

// Opt-in cuBLAS SGEMM for row-major Y[T, rows] = X[T, cols] * W[rows, cols]^T.
// Reuses persistent g_blas + pre-allocated g_blas_workspace initialized in fcuda_init
// (before CUDA graph capture), so it is 100% CUDA-graph-capture-safe.
extern "C" int fcuda_ink2v_f32_cublas(const float *W, const float *X, float *Y, int rows, int cols, int T) {
  if (!g_blas || !g_stream || !W || !X || !Y || rows < 1 || cols < 1 || T < 8)
    return (int)cudaErrorInvalidValue;
  const float one = 1.0f, zero = 0.0f;
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  FCUDA_TS("cublas_sgemm", dim3(rows, T),
           st = cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N,
                            rows, T, cols,
                            &one,
                            W, cols,
                            X, cols,
                            &zero,
                            Y, rows));
  if (st != CUBLAS_STATUS_SUCCESS) return (int)cudaErrorUnknown;
  return (int)cudaGetLastError();
}
