// v41_prefill_gemm_witness.cu - standalone witness for cuda/v41_prefill_dequant.cuh (ticket
// ds41-prefill-gemm-20261202).
//
// Dequantizes random resident IQ1_M / IQ2_XXS / IQ2_XS [out, in] matrices on device with
// fcuda_v41_prefill_dequant_fp16 and compares every fp16 bit pattern against a host reference
// that applies the same lane arithmetic in plain C (one RNE rounding to fp16 per weight).
// The host reference reads the grid and sign tables back from the device symbols that
// iq_gemv.cuh defines, so the witness checks the dequant arithmetic and block layout; the tables
// themselves are checked against hostiq by testdata/v41_q8c.
//
// The GEMM arm (fcuda_v41_prefill_gemm_panel) is checked against a host double-precision
// reference over X @ W^T with W = the dequantized fp16 weights and X narrowed to fp16; tolerance
// 1e-4 relative to max(1, |ref|). It links cuBLAS.
//
// Build: nvcc -O2 -arch=sm_120 -Xcompiler -ffp-contract=off -o v41_prefill_gemm_witness \
//          v41_prefill_gemm_witness.cu -lcublas   (run from this directory on Aegis)
// Exit 0 means every weight matched in every format and shape, and every GEMM case is in tolerance.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Shim for the TU-level symbols the fragments reference (cuda_kernels.cu owns the real ones).
static cudaStream_t g_stream = 0;
#define FCUDA_TS(name, grid, ...) __VA_ARGS__
static int g_cuda_cleanup_status = 0;
static bool v41_candidates_stream_uncertain(void) { return false; }
static void sequence_split_note_failed_fence(cudaError_t e) { (void)e; }

// The GEMM arm needs the cuBLAS handle, the scratch allocator, and fcuda_matmul_f16. In the
// canonical TU (cuda_kernels.cu) those come from runtime_memory.cuh and quant_matmul.cuh, which
// pull in the whole allocator graph and cannot stand alone. This witness shims them with the same
// contracts: fcuda_matmul_f16 below is a copy of the row-major HGEMM recipe (op_T on W, lda=in,
// X narrowed to fp16, F32 accumulate and output). The production TU links the real one.
static cublasHandle_t g_blas = nullptr;
extern "C" void *fcuda_malloc(size_t bytes) { void *p = nullptr; return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr; }
extern "C" void fcuda_free(void *d) { if (d) cudaFree(d); }

__global__ void k_witness_f32_to_f16(const float *src, __half *dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(src[i]);
}
extern "C" void fcuda_matmul_f16(const void *dWhalf, const float *dX, float *dY, int out, int in, int P, int colMajor) {
  (void)colMajor;  // the witness exercises the row-major recipe only (colMajor == 0)
  const __half *A = (const __half *)dWhalf;
  __half *dXh = (__half *)fcuda_malloc((size_t)P * in * sizeof(__half));
  const int n = P * in;
  k_witness_f32_to_f16<<<(n + 255) / 256, 256>>>(dX, dXh, n);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, out, P, in,
                                   &alpha, A, CUDA_R_16F, in, dXh, CUDA_R_16F, in,
                                   &beta, dY, CUDA_R_32F, out,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) fprintf(stderr, "witness cublasGemmEx failed: %d\n", (int)st);
  fcuda_free(dXh);
}

#include "../../iq_gemv.cuh"
#include "../../v41_prefill_dequant.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint8_t rnd8(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint8_t)rs; }

static const uint16_t kD[4] = {0x2c00, 0x3000, 0x3400, 0x3800};  // finite f16 super-scales

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static uint16_t get16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

static int bytes_for(int fmt) { return fmt == 0 ? 66 : (fmt == 1 ? 74 : 56); }

// Random raw super-blocks with a bounded f16 super-scale per block (finite weights).
static void fill_weights(int fmt, uint8_t *raw, size_t nblocks) {
  const int bb = bytes_for(fmt);
  for (size_t i = 0; i < nblocks * (size_t)bb; ++i) raw[i] = rnd8();
  for (size_t b = 0; b < nblocks; ++b) {
    uint8_t *blk = raw + b * bb;
    const uint16_t S = kD[b % 4];
    if (fmt == 2) {
      // iq1m_scale_t: the top nibbles of the four scale words spell the f16 super-scale.
      uint16_t sc[4];
      for (int k = 0; k < 4; ++k) sc[k] = get16(blk + 48 + 2 * k);
      sc[0] = (uint16_t)((sc[0] & 0x0fff) | ((S & 0xf) << 12));
      sc[1] = (uint16_t)((sc[1] & 0x0fff) | ((S & 0xf0) << 8));
      sc[2] = (uint16_t)((sc[2] & 0x0fff) | ((S & 0xf00) << 4));
      sc[3] = (uint16_t)((sc[3] & 0x0fff) | (S & 0xf000));
      for (int k = 0; k < 4; ++k) put16(blk + 48 + 2 * k, sc[k]);
    } else {
      put16(blk, S);
    }
  }
}

// Host reference: the lane arithmetic of fcuda_v41pd_*_lane, one lane at a time, in plain C.
static uint64_t h_grid_xxs[256], h_grid_xs[512];
static uint32_t h_grid_1s[2048];  // fcuda_iq1s_grid_gpu is unsigned int[2048]
static uint8_t h_ksigns[128];
static const float kDelta = 0.125f;  // FCUDA_IQ1M_DELTA

static void host_block(int fmt, const uint8_t *blk, __half *out256) {
  for (int lane = 0; lane < 32; ++lane) {
    __half *dst = out256 + 8 * lane;
    if (fmt == 0) {
      const int ib32 = lane >> 2, l = lane & 3;
      const uint16_t *qs = (const uint16_t *)(blk + 2);
      const float d = __half2float(*(const __half *)blk);
      const uint8_t gidx = blk[2 + 8 * ib32 + l];
      const uint32_t aux1 = (uint32_t)qs[4 * ib32 + 2] | ((uint32_t)qs[4 * ib32 + 3] << 16);
      const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
      const uint8_t signs = h_ksigns[(aux1 >> (7 * l)) & 127];
      const uint64_t grid = h_grid_xxs[gidx];
      for (int j = 0; j < 8; ++j) {
        float v = (float)((uint8_t)(grid >> (8 * j)));
        if (signs & (1u << j)) v = -v;
        dst[j] = __float2half_rn(db * v);
      }
    } else if (fmt == 1) {
      const int ib32 = lane >> 2, l = lane & 3;
      const float d = __half2float(*(const __half *)blk);
      const uint16_t q = ((const uint16_t *)(blk + 2))[4 * ib32 + l];
      const uint8_t sc = blk[66 + ib32];
      const float db = d * (0.5f + (float)(l < 2 ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
      const uint64_t grid = h_grid_xs[q & 511];
      const uint8_t signs = h_ksigns[q >> 9];
      for (int j = 0; j < 8; ++j) {
        float v = (float)((uint8_t)(grid >> (8 * j)));
        if (signs & (1u << j)) v = -v;
        dst[j] = __float2half_rn(db * v);
      }
    } else {
      const int ib = lane >> 2, il = lane & 3;
      const uint8_t *qs = blk, *qh = blk + 32;
      const uint16_t *sc = (const uint16_t *)(blk + 48);
      const uint16_t scale = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
      const int ib16 = 2 * ib + il / 2;
      const float d = __half2float(__ushort_as_half(scale)) * (float)(2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
      const float delta = (qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2))) ? -1.f - kDelta : -1.f + kDelta;
      uint32_t g0 = (uint32_t)h_grid_1s[qs[4 * ib + il] | (((qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
      uint32_t g1 = (g0 >> 4) & 0x0f0f0f0f;
      g0 &= 0x0f0f0f0f;
      const int8_t q[8] = {(int8_t)(g0), (int8_t)(g0 >> 8), (int8_t)(g0 >> 16), (int8_t)(g0 >> 24),
                           (int8_t)(g1), (int8_t)(g1 >> 8), (int8_t)(g1 >> 16), (int8_t)(g1 >> 24)};
      for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(d * ((float)q[j] + delta));
    }
  }
}

static int g_fail = 0;

static void check_format(int fmt, int out, int in, const char *tag) {
  const int nsb = in / 256;
  const int bb = bytes_for(fmt);
  const size_t nblocks = (size_t)out * nsb;
  std::vector<uint8_t> W(nblocks * bb);
  fill_weights(fmt, W.data(), nblocks);

  std::vector<uint16_t> Yd(nblocks * 256);
  uint8_t *dW; uint16_t *dY;
  CK(cudaMalloc(&dW, W.size()));
  CK(cudaMalloc(&dY, Yd.size() * 2));
  CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
  CK(cudaMemset(dY, 0xee, Yd.size() * 2));
  if (fcuda_v41_prefill_dequant_fp16(fmt, dW, dY, out, in) != 0) { fprintf(stderr, "launch refused\n"); exit(2); }
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(Yd.data(), dY, Yd.size() * 2, cudaMemcpyDeviceToHost));

  int bad = 0;
  std::vector<__half> ref(256);
  for (size_t b = 0; b < nblocks; ++b) {
    host_block(fmt, W.data() + b * bb, ref.data());
    for (int i = 0; i < 256; ++i) {
      uint16_t hr; memcpy(&hr, &ref[i], 2);
      if (hr != Yd[b * 256 + i]) {
        if (bad < 4) fprintf(stderr, "  mismatch %s block=%zu idx=%d ref=%04x dev=%04x\n", tag, b, i, hr, Yd[b * 256 + i]);
        ++bad;
      }
    }
  }
  printf("dequant[%s] out=%d in=%d weights=%zu mismatch=%d\n", tag, out, in, nblocks * 256, bad);
  g_fail += bad;
  cudaFree(dW); cudaFree(dY);
}

// GEMM-vs-reference: Y[P,out] = X[P,in] @ W^T through fcuda_v41_prefill_gemm_panel. The reference
// multiplies the host-dequantized fp16 weights (the same bits the device dequant writes) by X
// narrowed to fp16, in double. The device path is fp16 operands with F32 accumulate, so the only
// divergence is accumulation order: the tolerance is 1e-4 relative to max(1, |ref|).
static int check_gemm(int fmt, int out, int in, int P, const char *tag) {
  const int nsb = in / 256;
  const int bb = bytes_for(fmt);
  const size_t nblocks = (size_t)out * nsb;
  std::vector<uint8_t> W(nblocks * bb);
  fill_weights(fmt, W.data(), nblocks);
  std::vector<float> X((size_t)P * in);
  for (size_t i = 0; i < X.size(); ++i) X[i] = ((float)rnd8() / 127.5f) - 1.0f;

  // Host reference operands.
  std::vector<float> Wf((size_t)out * in), Xf((size_t)P * in);
  std::vector<__half> blk(256);
  for (size_t b = 0; b < nblocks; ++b) {
    host_block(fmt, W.data() + b * bb, blk.data());
    const size_t o = b / nsb, s = b % nsb;
    for (int i = 0; i < 256; ++i) Wf[o * in + s * 256 + i] = __half2float(blk[i]);
  }
  for (size_t i = 0; i < X.size(); ++i) Xf[i] = __half2float(__float2half_rn(X[i]));

  uint8_t *dW; float *dX, *dY;
  std::vector<float> Yd((size_t)P * out);
  CK(cudaMalloc(&dW, W.size()));
  CK(cudaMalloc(&dX, X.size() * sizeof(float)));
  CK(cudaMalloc(&dY, Yd.size() * sizeof(float)));
  CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemset(dY, 0xff, Yd.size() * sizeof(float)));
  if (fcuda_v41_prefill_gemm_panel(fmt, dW, dX, dY, out, in, P) != 0) { fprintf(stderr, "gemm launch refused\n"); exit(2); }
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(Yd.data(), dY, Yd.size() * sizeof(float), cudaMemcpyDeviceToHost));

  double max_abs = 0.0, max_rel = 0.0;
  int bad = 0;
  for (int p = 0; p < P; ++p) {
    for (int o = 0; o < out; ++o) {
      double ref = 0.0;
      for (int i = 0; i < in; ++i) ref += (double)Wf[(size_t)o * in + i] * (double)Xf[(size_t)p * in + i];
      const double dev = (double)Yd[(size_t)p * out + o];
      const double err = std::fabs(dev - ref);
      const double rel = err / std::fmax(1.0, std::fabs(ref));
      if (err > max_abs) max_abs = err;
      if (rel > max_rel) max_rel = rel;
      if (rel > 1e-4 || !std::isfinite(dev)) {
        if (bad < 4) fprintf(stderr, "  gemm mismatch %s p=%d o=%d ref=%.7g dev=%.7g\n", tag, p, o, ref, dev);
        ++bad;
      }
    }
  }
  printf("gemm[%s] out=%d in=%d P=%d max_abs=%.3e max_rel=%.3e bad=%d\n", tag, out, in, P, max_abs, max_rel, bad);
  cudaFree(dW); cudaFree(dX); cudaFree(dY);
  return bad;
}

int main(void) {
  CK(cudaMemcpyFromSymbol(h_grid_xxs, fcuda_iq2xxs_grid, sizeof(h_grid_xxs)));
  CK(cudaMemcpyFromSymbol(h_grid_xs, fcuda_iq2xs_grid, sizeof(h_grid_xs)));
  CK(cudaMemcpyFromSymbol(h_grid_1s, fcuda_iq1s_grid_gpu, sizeof(h_grid_1s)));
  CK(cudaMemcpyFromSymbol(h_ksigns, fcuda_ksigns_iq2xs, sizeof(h_ksigns)));
  if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 2; }
  cublasSetMathMode(g_blas, CUBLAS_DEFAULT_MATH);

  // DS4.1 expert shape (hidden 5120) and a small ragged shape; each format.
  check_format(0, 37, 5120, "IQ2_XXS");
  check_format(1, 37, 5120, "IQ2_XS");
  check_format(2, 37, 5120, "IQ1_M");
  check_format(0, 3, 256, "IQ2_XXS-min");
  check_format(1, 3, 256, "IQ2_XS-min");
  check_format(2, 3, 256, "IQ1_M-min");

  // GEMM arm vs host reference: the DS4.1 expert shape at the default threshold (8 rows) and a
  // larger panel, plus the ragged minimum shape, for each format.
  g_fail += check_gemm(0, 37, 5120, 8, "IQ2_XXS-P8");
  g_fail += check_gemm(1, 37, 5120, 8, "IQ2_XS-P8");
  g_fail += check_gemm(2, 37, 5120, 8, "IQ1_M-P8");
  g_fail += check_gemm(0, 37, 5120, 33, "IQ2_XXS-P33");
  g_fail += check_gemm(1, 37, 5120, 33, "IQ2_XS-P33");
  g_fail += check_gemm(2, 37, 5120, 33, "IQ1_M-P33");
  g_fail += check_gemm(0, 3, 256, 2, "IQ2_XXS-min");
  g_fail += check_gemm(1, 3, 256, 2, "IQ2_XS-min");
  g_fail += check_gemm(2, 3, 256, 2, "IQ1_M-min");

  // Refusal path: bad geometry must launch nothing and report 1.
  if (fcuda_v41_prefill_dequant_fp16(0, NULL, NULL, 1, 256) != 1) { fprintf(stderr, "null refusal broken\n"); g_fail++; }
  if (fcuda_v41_prefill_dequant_fp16(0, NULL, NULL, 1, 300) != 1) { fprintf(stderr, "geometry refusal broken\n"); g_fail++; }
  if (fcuda_v41_prefill_dequant_fp16(3, NULL, NULL, 1, 256) != 1) { fprintf(stderr, "fmt refusal broken\n"); g_fail++; }
  if (fcuda_v41_prefill_gemm_panel(0, NULL, NULL, NULL, 1, 256, 2) != 1) { fprintf(stderr, "gemm null refusal broken\n"); g_fail++; }
  if (fcuda_v41_prefill_gemm_panel(0, (const unsigned char *)1, (const float *)1, (float *)1, 1, 300, 2) != 1) { fprintf(stderr, "gemm geometry refusal broken\n"); g_fail++; }
  cublasDestroy(g_blas);

  printf("V41_PREFILL_GEMM_WITNESS %s fail=%d\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
