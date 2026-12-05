// session.cuh — Per-session non-blocking CUDA stream, cuBLAS handle, and stream-ordered pool (#13986).
// Every operation here is bound to fcuda_session_t::stream and fcuda_session_t::blas,
// never touching g_stream, g_blas, g_pool, or g_argmax_idx.

#ifndef FAK_CUDA_SESSION_CUH
#define FAK_CUDA_SESSION_CUH

#include <mutex>

struct fcuda_session {
  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;
  void *blas_workspace = nullptr;
  size_t blas_workspace_bytes = 0;
  int *argmax_idx = nullptr;
  signed char *q8_qX = nullptr;
  int q8_qX_cap = 0;
  float *q8_xScale = nullptr;
  int q8_xScale_cap = 0;
  std::unordered_map<size_t, std::vector<void *>> pool;
  std::unordered_map<void *, size_t> live;
};

static void fcuda_session_release_resources(fcuda_session_t *s) {
  if (!s) return;
  if (s->stream) {
    (void)cudaStreamSynchronize(s->stream);
  }
  for (auto &kv : s->pool) {
    for (void *p : kv.second) {
      if (p) (void)cudaFree(p);
    }
  }
  s->pool.clear();
  for (auto &kv : s->live) {
    if (kv.first) (void)cudaFree(kv.first);
  }
  s->live.clear();
  if (s->q8_qX) {
    (void)cudaFree(s->q8_qX);
    s->q8_qX = nullptr;
  }
  if (s->q8_xScale) {
    (void)cudaFree(s->q8_xScale);
    s->q8_xScale = nullptr;
  }
  if (s->argmax_idx) {
    (void)cudaFree(s->argmax_idx);
    s->argmax_idx = nullptr;
  }
  if (s->blas) {
    (void)cublasDestroy(s->blas);
    s->blas = nullptr;
  }
  if (s->blas_workspace) {
    (void)cudaFree(s->blas_workspace);
    s->blas_workspace = nullptr;
  }
  if (s->stream) {
    (void)cudaStreamDestroy(s->stream);
    s->stream = nullptr;
  }
  delete s;
}

extern "C" int fcuda_session_create(fcuda_session_t **out, int tf32) {
  if (!out) return (int)cudaErrorInvalidValue;
  *out = nullptr;
  fcuda_session_t *s = new (std::nothrow) fcuda_session_t();
  if (!s) return (int)cudaErrorMemoryAllocation;
  cudaError_t ce = cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking);
  if (ce != cudaSuccess) {
    fcuda_session_release_resources(s);
    return (int)ce;
  }
  if (cublasCreate(&s->blas) != CUBLAS_STATUS_SUCCESS) {
    fcuda_session_release_resources(s);
    return (int)cudaErrorUnknown;
  }
  cublasSetPointerMode(s->blas, CUBLAS_POINTER_MODE_HOST);
  cublasSetStream(s->blas, s->stream);
  cublasSetMathMode(s->blas, tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
  const size_t ws = (size_t)32 * 1024 * 1024;
  if (fcuda_alloc_status(cudaMalloc(&s->blas_workspace, ws)) == cudaSuccess && s->blas_workspace) {
    s->blas_workspace_bytes = ws;
    cublasSetWorkspace(s->blas, s->blas_workspace, ws);
  }
  ce = fcuda_alloc_status(cudaMalloc(&s->argmax_idx, sizeof(int)));
  if (ce != cudaSuccess || !s->argmax_idx) {
    s->argmax_idx = nullptr;
    fcuda_session_release_resources(s);
    return (int)(ce != cudaSuccess ? ce : cudaErrorMemoryAllocation);
  }
  *out = s;
  return 0;
}

extern "C" void fcuda_session_destroy(fcuda_session_t *s) {
  fcuda_session_release_resources(s);
}

extern "C" void fcuda_session_set_tf32(fcuda_session_t *s, int on) {
  if (!s || !s->blas) return;
  cublasSetMathMode(s->blas, on ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
}

extern "C" int fcuda_session_sync(fcuda_session_t *s) {
  if (!s || !s->stream) return (int)cudaErrorInvalidValue;
  return (int)cudaStreamSynchronize(s->stream);
}

extern "C" void *fcuda_session_malloc(fcuda_session_t *s, size_t bytes) {
  if (!s) return nullptr;
  if (bytes == 0) bytes = 1;
  void *d = nullptr;
  auto it = s->pool.find(bytes);
  if (it != s->pool.end() && !it->second.empty()) {
    d = it->second.back();
    it->second.pop_back();
  } else {
    cudaError_t e = fcuda_alloc_status(cudaMalloc(&d, bytes));
    if (e != cudaSuccess || !d) return nullptr;
  }
  s->live[d] = bytes;
  return d;
}

extern "C" void fcuda_session_free(fcuda_session_t *s, void *d) {
  if (!s || !d) return;
  auto it = s->live.find(d);
  if (it == s->live.end()) return;
  size_t bytes = it->second;
  s->live.erase(it);
  s->pool[bytes].push_back(d);
}

extern "C" size_t fcuda_session_live_allocations(fcuda_session_t *s) {
  return s ? s->live.size() : 0;
}

extern "C" int fcuda_session_h2d_async(fcuda_session_t *s, void *d, const void *h, size_t bytes) {
  if (!s || !s->stream) return (int)cudaErrorInvalidValue;
  if (bytes == 0) return 0;
  cudaError_t e = cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s->stream);
  if (e != cudaSuccess) return (int)e;
  e = cudaStreamSynchronize(s->stream);
  if (e != cudaSuccess) return (int)e;
  g_h2d_bytes.fetch_add(bytes, std::memory_order_relaxed);
  return 0;
}

extern "C" int fcuda_session_d2h_async(fcuda_session_t *s, void *h, const void *d, size_t bytes) {
  if (!s || !s->stream) return (int)cudaErrorInvalidValue;
  if (bytes == 0) return (int)cudaStreamSynchronize(s->stream);
  cudaError_t e = cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, s->stream);
  if (e != cudaSuccess) return (int)e + 1000;
  e = cudaStreamSynchronize(s->stream);
  if (e != cudaSuccess) return (int)e + 1000;
  g_host_bytes.fetch_add(bytes, std::memory_order_relaxed);
  return 0;
}

extern "C" int fcuda_session_d2d_async(fcuda_session_t *s, void *dst, const void *src, size_t bytes) {
  if (!s || !s->stream) return (int)cudaErrorInvalidValue;
  if (bytes == 0) return 0;
  return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s->stream);
}

extern "C" int fcuda_session_matmul_f32(fcuda_session_t *s, const float *dW, const float *dX,
                                        float *dY, int out, int in, int P) {
  if (!s || !s->blas || !s->stream) return (int)CUBLAS_STATUS_NOT_INITIALIZED;
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasSgemm(s->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  out, P, in,
                                  &alpha, dW, in, dX, in, &beta, dY, out);
  if (st != CUBLAS_STATUS_SUCCESS) {
    (void)cudaMemsetAsync(dY, 0, (size_t)out * (size_t)P * sizeof(float), s->stream);
    return (int)st;
  }
  return 0;
}

extern "C" int fcuda_session_matmul_f16(fcuda_session_t *s, const void *dWhalf, const float *dX,
                                        float *dY, int out, int in, int P, int colMajor) {
  if (!s || !s->blas || !s->stream) return (int)CUBLAS_STATUS_NOT_INITIALIZED;
  const __half *A = (const __half *)dWhalf;
  size_t n = (size_t)P * (size_t)in;
  __half *dXh = (__half *)fcuda_session_malloc(s, n * sizeof(__half));
  if (!dXh) return (int)CUBLAS_STATUS_ALLOC_FAILED;
  if (n > 0 && (n % 4) == 0 &&
      reinterpret_cast<uintptr_t>(dX) % alignof(fak_f16_cvt_vec4<float>) == 0 &&
      reinterpret_cast<uintptr_t>(dXh) % alignof(fak_f16_cvt_vec4<__half>) == 0) {
    const int n4 = (int)(n / 4);
    k_f32_to_f16_vec4<<<(n4 + 255) / 256, 256, 0, s->stream>>>(dX, dXh, n4);
  } else {
    k_f32_to_f16<<<((int)n + 255) / 256, 256, 0, s->stream>>>(dX, dXh, (int)n);
  }
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      s->blas, colMajor ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N,
      out, P, in, &alpha, A, CUDA_R_16F, colMajor ? out : in,
      dXh, CUDA_R_16F, in, &beta, dY, CUDA_R_32F, out,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  fcuda_session_free(s, dXh);
  return st == CUBLAS_STATUS_SUCCESS ? 0 : (int)st;
}

extern "C" int fcuda_session_q8_matmul_f32(fcuda_session_t *s, const int8_t *dW, const float *dScales,
                                           const float *dX, float *dY, int out, int in, int P, int block) {
  if (!s || !s->stream || !dW || !dScales || !dX || !dY || out <= 0 || in <= 0 || P <= 0 ||
      block <= 0 || in % block != 0 || P > INT_MAX / in) return -1;
  int nblk = in / block;
  int needQX = P * in;
  int needScale = P * nblk;
  if (needQX > s->q8_qX_cap) {
    if (s->q8_qX) {
      (void)cudaStreamSynchronize(s->stream);
      (void)cudaFree(s->q8_qX);
      s->q8_qX = nullptr;
      s->q8_qX_cap = 0;
    }
    if (fcuda_alloc_status(cudaMalloc(&s->q8_qX, (size_t)needQX)) != cudaSuccess || !s->q8_qX) {
      s->q8_qX = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    s->q8_qX_cap = needQX;
  }
  if (needScale > s->q8_xScale_cap) {
    if (s->q8_xScale) {
      (void)cudaStreamSynchronize(s->stream);
      (void)cudaFree(s->q8_xScale);
      s->q8_xScale = nullptr;
      s->q8_xScale_cap = 0;
    }
    if (fcuda_alloc_status(cudaMalloc(&s->q8_xScale, (size_t)needScale * sizeof(float))) != cudaSuccess || !s->q8_xScale) {
      s->q8_xScale = nullptr;
      return FCUDA_SCRATCH_ALLOC_FAILED;
    }
    s->q8_xScale_cap = needScale;
  }
  const int quant_threads = block == 32 ? 32 : 64;
  k_q8_quant_act<<<dim3(nblk, P), quant_threads, 0, s->stream>>>(dX, s->q8_qX, s->q8_xScale, P, in, block);
  cudaError_t le = cudaGetLastError();
  if (le != cudaSuccess) return (int)le;
  k_q8_gemm<<<dim3((out + 7) / 8, P), 256, 0, s->stream>>>(
      (const signed char *)dW, dScales, s->q8_qX, s->q8_xScale, dY, out, in, P, block);
  return (int)cudaGetLastError();
}

extern "C" int fcuda_session_q4k_matmul_f32(fcuda_session_t *s, const uint8_t *dW, const float *dX,
                                            float *dY, int out, int in, int P) {
  if (!s || !s->stream || !dW || !dX || !dY || out <= 0 || in <= 0 || P <= 0) return -1;
  constexpr int token_tile = 4;
  k_q4k_gemm_panel<token_tile><<<dim3(out, (P + token_tile - 1) / token_tile), 32, 0, s->stream>>>(
      (const unsigned char *)dW, dX, dY, out, in, P);
  return (int)cudaGetLastError();
}

extern "C" void fcuda_session_rmsnorm_f32(fcuda_session_t *s, const float *dX, const float *dW,
                                          float *dY, int rows, int n, float eps) {
  if (!s || !s->stream) return;
  int cls = fak_rmsnorm_width_class(n);
  if (cls == FAK_RMSNORM_WIDTH_SUBWARP) {
    const int g = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16;
    const long long rowsPerBlock = 8LL * (32 / g);
    const unsigned blocks = (unsigned)(((long long)rows + rowsPerBlock - 1) / rowsPerBlock);
    switch (g) {
      case 1: k_rmsnorm_subwarp_per_row<1><<<blocks, 256, 0, s->stream>>>(dX, dW, dY, rows, n, eps); break;
      case 2: k_rmsnorm_subwarp_per_row<2><<<blocks, 256, 0, s->stream>>>(dX, dW, dY, rows, n, eps); break;
      case 4: k_rmsnorm_subwarp_per_row<4><<<blocks, 256, 0, s->stream>>>(dX, dW, dY, rows, n, eps); break;
      case 8: k_rmsnorm_subwarp_per_row<8><<<blocks, 256, 0, s->stream>>>(dX, dW, dY, rows, n, eps); break;
      default: k_rmsnorm_subwarp_per_row<16><<<blocks, 256, 0, s->stream>>>(dX, dW, dY, rows, n, eps); break;
    }
  } else if (cls == FAK_RMSNORM_WIDTH_WARP) {
    int warps = 8;
    int blocks = (rows + warps - 1) / warps;
    k_rmsnorm_warp_per_row<<<blocks, warps * 32, 0, s->stream>>>(dX, dW, dY, rows, n, eps);
  } else {
    k_rmsnorm<<<rows, 256, 0, s->stream>>>(dX, dW, dY, rows, n, eps);
  }
}

extern "C" void fcuda_session_rope_f32(fcuda_session_t *s, float *dX, int pos,
                                       int nHeads, int headDim, double theta) {
  if (!s || !s->stream) return;
  int total = nHeads * (headDim / 2);
  k_rope<false><<<(total + 127) / 128, 128, 0, s->stream>>>(dX, pos, nHeads, headDim, theta);
}

extern "C" void fcuda_session_swiglu_f32(fcuda_session_t *s, const float *dG, const float *dU, float *dY, int n) {
  if (!s || !s->stream) return;
  k_swiglu<<<(n + 255) / 256, 256, 0, s->stream>>>(dG, dU, dY, n);
}

extern "C" void fcuda_session_add_f32(fcuda_session_t *s, float *dDst, const float *dSrc, int n) {
  if (!s || !s->stream) return;
  k_add<<<(n + 255) / 256, 256, 0, s->stream>>>(dDst, dSrc, n);
}

extern "C" void fcuda_session_add_bias_f32(fcuda_session_t *s, float *dDst, const float *dBias, int rows, int width) {
  if (!s || !s->stream) return;
  int total = rows * width;
  k_add_bias<<<(total + 255) / 256, 256, 0, s->stream>>>(dDst, dBias, rows, width);
}

extern "C" void fcuda_session_flash_attention_f32(fcuda_session_t *s, const float *dQ, const float *dK,
                                                  const float *dV, float *dOut, int nPos, int maxPos,
                                                  int nH, int nKV, int hd, float scale) {
  (void)maxPos;
  if (!s || !s->stream) return;
  size_t shmem = ((size_t)hd + FLASH_THREADS) * sizeof(float);
  k_flash_attention<false><<<nH, FLASH_THREADS, shmem, s->stream>>>(dQ, dK, dV, dOut, nPos, nH, nKV, hd, scale);
}

extern "C" void fcuda_session_kv_write(fcuda_session_t *s, float *dstBase, const float *src, int offset, int n) {
  if (!s || !s->stream || n <= 0) return;
  unsigned blocks = ((unsigned)n + 255u) / 256u;
  k_copyrow<<<blocks, 256, 0, s->stream>>>(dstBase, src, offset, n);
}

extern "C" int fcuda_session_argmax_f32(fcuda_session_t *s, const float *dLogits, int n) {
  if (!s || !s->stream || !s->argmax_idx) return -1;
  int hIdx = 0;
  k_argmax<<<1, 256, 0, s->stream>>>(dLogits, n, s->argmax_idx);
  cudaError_t e = cudaMemcpyAsync(&hIdx, s->argmax_idx, sizeof(int), cudaMemcpyDeviceToHost, s->stream);
  if (e != cudaSuccess) return -1;
  e = cudaStreamSynchronize(s->stream);
  if (e != cudaSuccess) return -1;
  g_host_bytes.fetch_add(sizeof(int), std::memory_order_relaxed);
  return hIdx;
}

#endif
