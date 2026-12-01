// Up to 8 DFlash2 blocks share one BF16 weight traversal via cuBLAS SM120 BF16 Tensor Core GEMM.
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

struct ink2df_tc_ptrs {
  const float *x[8];
  float *y[8];
};

static __device__ __forceinline__ uint16_t ink2df_f32_to_bf16(float v) {
  uint16_t out;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
  return out;
}

__global__ static void k_ink2df_pack_x_bf16(
    ink2df_tc_ptrs ptrs, uint16_t *dst, int rows_per_lane, int cols) {
  const int m = blockIdx.x;
  const int l = (rows_per_lane == 8) ? (m >> 3) : (m / rows_per_lane);
  const int tok = (rows_per_lane == 8) ? (m & 7) : (m - l * rows_per_lane);
  const float *s = ptrs.x[l] + (size_t)tok * cols;
  uint16_t *d = dst + (size_t)m * cols;
  if ((cols & 3) == 0 && (((uintptr_t)s & 15u) == 0) && (((uintptr_t)d & 7u) == 0)) {
    const int cols4 = cols >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(s);
    uint2 *d4 = reinterpret_cast<uint2 *>(d);
    for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
      const float4 v = s4[i];
      const uint32_t p0 = uint32_t(ink2df_f32_to_bf16(v.x)) | (uint32_t(ink2df_f32_to_bf16(v.y)) << 16);
      const uint32_t p1 = uint32_t(ink2df_f32_to_bf16(v.z)) | (uint32_t(ink2df_f32_to_bf16(v.w)) << 16);
      d4[i] = make_uint2(p0, p1);
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
      d[i] = ink2df_f32_to_bf16(s[i]);
    }
  }
}

__global__ static void k_ink2df_unpack_y_f32(
    const float *src, ink2df_tc_ptrs ptrs, int rows_per_lane, int cols) {
  const int m = blockIdx.x;
  const int l = (rows_per_lane == 8) ? (m >> 3) : (m / rows_per_lane);
  const int tok = (rows_per_lane == 8) ? (m & 7) : (m - l * rows_per_lane);
  const float *s = src + (size_t)m * cols;
  float *d = ptrs.y[l] + (size_t)tok * cols;
  if ((cols & 3) == 0 && (((uintptr_t)s & 15u) == 0) && (((uintptr_t)d & 15u) == 0)) {
    const int cols4 = cols >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(s);
    float4 *d4 = reinterpret_cast<float4 *>(d);
    for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
      d4[i] = s4[i];
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
      d[i] = s[i];
    }
  }
}

static uint16_t *g_ink2df_tc_xbuf = nullptr;
static size_t g_ink2df_tc_xcap = 0;
static float *g_ink2df_tc_ybuf = nullptr;
static size_t g_ink2df_tc_ycap = 0;

static int ink2df_tc_ensure_scratch(size_t xbytes, size_t ybytes) {
  if (xbytes > g_ink2df_tc_xcap) {
    if (g_ink2df_tc_xbuf) {
      cudaFree(g_ink2df_tc_xbuf);
      g_ink2df_tc_xbuf = nullptr;
      g_ink2df_tc_xcap = 0;
    }
    const size_t alloc = xbytes < (2u << 20) ? (2u << 20) : xbytes;
    cudaError_t e = fcuda_alloc_status(cudaMalloc(&g_ink2df_tc_xbuf, alloc));
    if (e != cudaSuccess) return int(e);
    g_ink2df_tc_xcap = alloc;
  }
  if (ybytes > g_ink2df_tc_ycap) {
    if (g_ink2df_tc_ybuf) {
      cudaFree(g_ink2df_tc_ybuf);
      g_ink2df_tc_ybuf = nullptr;
      g_ink2df_tc_ycap = 0;
    }
    const size_t alloc = ybytes < (4u << 20) ? (4u << 20) : ybytes;
    cudaError_t e = fcuda_alloc_status(cudaMalloc(&g_ink2df_tc_ybuf, alloc));
    if (e != cudaSuccess) return int(e);
    g_ink2df_tc_ycap = alloc;
  }
  return 0;
}

extern "C" int fcuda_ink2df_linear_batch_tc(
    const float *const *x, const uint16_t *weights, float *const *y,
    int lanes, int rows_per_lane, int out_rows, int in_cols) {
  if (!x || !y || !weights || lanes < 1 || lanes > 8 ||
      rows_per_lane < 1 || rows_per_lane > 8 ||
      out_rows < 1 || in_cols < 1 ||
      out_rows > INT_MAX / rows_per_lane || in_cols > INT_MAX / rows_per_lane ||
      out_rows > INT_MAX / in_cols) {
    return int(cudaErrorInvalidValue);
  }
  ink2df_tc_ptrs ptrs = {};
  for (int i = 0; i < lanes; ++i) {
    if (!x[i] || !y[i]) return int(cudaErrorInvalidValue);
    ptrs.x[i] = x[i];
    ptrs.y[i] = y[i];
  }
  const int total_m = lanes * rows_per_lane;
  const size_t xbytes = (size_t)total_m * (size_t)in_cols * sizeof(uint16_t);
  const size_t ybytes = (size_t)total_m * (size_t)out_rows * sizeof(float);
  int rc = ink2df_tc_ensure_scratch(xbytes, ybytes);
  if (rc != 0) return rc;

  if (!g_blas) {
    cublasStatus_t cs = cublasCreate(&g_blas);
    if (cs != CUBLAS_STATUS_SUCCESS) return int(cudaErrorUnknown);
  }
  cublasSetStream(g_blas, g_stream);

  FCUDA_TS("k_ink2df_pack_x_bf16", total_m,
      k_ink2df_pack_x_bf16<<<total_m, 256, 0, g_stream>>>(ptrs, g_ink2df_tc_xbuf, rows_per_lane, in_cols));
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) return int(ce);

  const float one = 1.0f, zero = 0.0f;
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  FCUDA_TS("cublas_gemm_ink2df_linear_batch_tc", dim3(out_rows, total_m),
      st = cublasGemmEx(
          g_blas, CUBLAS_OP_T, CUBLAS_OP_N,
          out_rows, total_m, in_cols,
          &one,
          weights, CUDA_R_16BF, in_cols,
          g_ink2df_tc_xbuf, CUDA_R_16BF, in_cols,
          &zero,
          g_ink2df_tc_ybuf, CUDA_R_32F, out_rows,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  if (st != CUBLAS_STATUS_SUCCESS) return int(cudaErrorUnknown);

  FCUDA_TS("k_ink2df_unpack_y_f32", total_m,
      k_ink2df_unpack_y_f32<<<total_m, 256, 0, g_stream>>>(g_ink2df_tc_ybuf, ptrs, rows_per_lane, out_rows));
  return int(cudaGetLastError());
}

struct ink2df_pack_args {
  const float *src[8];
  int row_off[8];
  int row_cnt[8];
};

__global__ static void k_ink2df_pack_rows(
    ink2df_pack_args args, float *dst, int lanes, int cols) {
  const int row = blockIdx.x;
  int l = 0;
  for (; l < lanes; ++l) {
    if (row >= args.row_off[l] && row < args.row_off[l] + args.row_cnt[l]) break;
  }
  if (l >= lanes) return;
  const int local_row = row - args.row_off[l];
  const float *s = args.src[l] + (size_t)local_row * cols;
  float *d = dst + (size_t)row * cols;
  if ((cols & 3) == 0 && (((uintptr_t)s & 15u) == 0) && (((uintptr_t)d & 15u) == 0)) {
    const int cols4 = cols >> 2;
    const float4 *s4 = reinterpret_cast<const float4 *>(s);
    float4 *d4 = reinterpret_cast<float4 *>(d);
    for (int i = threadIdx.x; i < cols4; i += blockDim.x) {
      d4[i] = s4[i];
    }
  } else {
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
      d[i] = s[i];
    }
  }
}

extern "C" int fcuda_ink2df_pack_rows(
    const float *const *src, const int *row_cnt, int lanes, float *dst, int cols) {
  if (!src || !row_cnt || !dst || lanes < 1 || lanes > 8 || cols < 1) {
    return int(cudaErrorInvalidValue);
  }
  ink2df_pack_args args = {};
  int total_rows = 0;
  for (int i = 0; i < lanes; ++i) {
    if (!src[i] || row_cnt[i] < 0 || row_cnt[i] > 8) {
      return int(cudaErrorInvalidValue);
    }
    args.src[i] = src[i];
    args.row_off[i] = total_rows;
    args.row_cnt[i] = row_cnt[i];
    total_rows += row_cnt[i];
  }
  if (total_rows == 0) return 0;
  if (total_rows > INT_MAX / cols) return int(cudaErrorInvalidValue);
  FCUDA_TS("k_ink2df_pack_rows", total_rows,
      k_ink2df_pack_rows<<<total_rows, 256, 0, g_stream>>>(args, dst, lanes, cols));
  return int(cudaGetLastError());
}

struct ink2df_path_pack_args {
  const int32_t *src[8];
  int off[8];
  int cnt[8];
};

__global__ static void k_ink2df_pack_paths(ink2df_path_pack_args args, int32_t *dst, int lanes) {
  const int tid = threadIdx.x;
  for (int l = 0; l < lanes; ++l) {
    if (tid < args.cnt[l]) {
      dst[args.off[l] + tid] = args.src[l][tid];
    }
  }
}

extern "C" int fcuda_ink2df_pack_paths(
    const int32_t *const *src, const int *depths, int lanes, int32_t *dst) {
  if (!src || !depths || !dst || lanes < 1 || lanes > 8) return int(cudaErrorInvalidValue);
  ink2df_path_pack_args args = {};
  int total = 0;
  for (int i = 0; i < lanes; ++i) {
    if (!src[i] || depths[i] < 0 || depths[i] > 8) return int(cudaErrorInvalidValue);
    args.src[i] = src[i];
    args.off[i] = total;
    args.cnt[i] = depths[i];
    total += depths[i];
  }
  if (total == 0) return 0;
  FCUDA_TS("k_ink2df_pack_paths", 1,
      k_ink2df_pack_paths<<<1, 32, 0, g_stream>>>(args, dst, lanes));
  return int(cudaGetLastError());
}
