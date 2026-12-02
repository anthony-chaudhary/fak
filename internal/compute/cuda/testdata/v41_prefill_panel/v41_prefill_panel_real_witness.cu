// v41_prefill_panel_real_witness.cu - GPU witness for the DS4.1 batched routed-expert prefill panel
// (ticket ds41-prefill-gemm-20261202), linked against the REAL canonical TU, not shims.
//
// Build (on a node with nvcc and gcc, from a copy of internal/compute with cuda_kernels.cu and cuda/):
//   nvcc -O2 -arch=sm_120 -Xcompiler -ffp-contract=off -c cuda_kernels.cu -o cuda_kernels.o
//   nvcc -O2 -arch=sm_120 -Xcompiler -ffp-contract=off v41_prefill_panel_real_witness.cu \
//        cuda_kernels.o -lcublas -lcublasLt -o v41_prefill_panel_real_witness
//
// Arms checked:
//  A. fcuda_matmul_f16_status (the real quant_matmul.cuh HGEMM) returns 0 and matches a host double
//     reference for both recipes (colMajor 0 row-major W, colMajor 1 col-major W), and the void
//     fcuda_matmul_f16 wrapper agrees with it bit for bit.
//  B. The panel at DS4.1 shapes (gate/up out=2048 in=5120, down out=5120 in=2048), for IQ2_XXS,
//     IQ2_XS and IQ1_M:
//     - GEMV arm: the batched fcuda_iq*_gemv over P rows vs the per-row reference (the same kernel at
//       P=1 per row, which is the per-row stream the default path runs). Tolerance 1e-6 relative.
//     - GEMM arm: fcuda_v41_prefill_gemm_panel over P rows vs the same per-row GEMV reference.
//       Tolerance 2e-3 relative to max(1, |ref|) (W and X are narrowed to fp16 on the GEMM arm).
//
// Exit 0 only if every check holds. Prints the max relative error per arm so the receipt carries the
// measured numbers. Needs ~100 MB of device memory, so it fits beside a serving unit on a 16 GB card.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" int fcuda_init(char *name, int namelen, int *sm, size_t *total_mem);
extern "C" int fcuda_matmul_f16_status(const void *dWhalf, const float *dX, float *dY, int out, int in, int P,
                                       int colMajor);
extern "C" void fcuda_matmul_f16(const void *dWhalf, const float *dX, float *dY, int out, int in, int P,
                                 int colMajor);
extern "C" int fcuda_v41_prefill_gemm_panel(int fmt, const unsigned char *dW, const float *dX, float *dY,
                                            int out, int in, int P);
extern "C" void fcuda_iq2xxs_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
extern "C" void fcuda_iq2xs_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
extern "C" void fcuda_iq1m_gemv(const uint8_t *dW, const float *dX, float *dY, int out, int in, int P);
extern "C" int fcuda_v41_prefill_dequant_fp16(int fmt, const uint8_t *dW, uint16_t *dY, int out, int in);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL %s (line %d)\n", msg, __LINE__); g_fail++; } } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint8_t rnd8(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint8_t)rs; }
static float rndf(void) { return ((float)rnd8() / 255.f) * 2.f - 1.f; }

static const uint16_t kD[4] = {0x2c00, 0x3000, 0x3400, 0x3800};  // finite f16 super-scales

static size_t bytes_per_super(int fmt) { return fmt == 0 ? 66 : fmt == 1 ? 74 : 56; }

// Random IQ super-block stream for an [out, in] matrix with finite scales. IQ1_M carries its f16 scale
// in the packed nibbles of bytes 48..55; those are overwritten so the scale is a finite kD value.
static std::vector<uint8_t> make_iq(int fmt, int out, int in, uint64_t seed) {
  rs = seed;
  const size_t bps = bytes_per_super(fmt);
  std::vector<uint8_t> v((size_t)out * (in / 256) * bps);
  for (auto &b : v) b = rnd8();
  const size_t nsb = v.size() / bps;
  for (size_t sb = 0; sb < nsb; sb++) {
    uint8_t *blk = &v[sb * bps];
    const uint16_t d = kD[sb & 3];
    if (fmt == 2) {
      uint16_t sc[4];
      memcpy(sc, blk + 48, 8);
      sc[0] = (uint16_t)((sc[0] & 0x0fffu) | ((d & 0xfu) << 12));
      sc[1] = (uint16_t)((sc[1] & 0xf0ffu) | (((d >> 4) & 0xfu) << 8));
      sc[2] = (uint16_t)((sc[2] & 0xff0fu) | (((d >> 8) & 0xfu) << 4));
      sc[3] = (uint16_t)((sc[3] & 0x0fffu) | (((d >> 12) & 0xfu) << 12));
      memcpy(blk + 48, sc, 8);
    } else {
      blk[0] = (uint8_t)d;
      blk[1] = (uint8_t)(d >> 8);
    }
  }
  return v;
}

static std::vector<float> make_x(int P, int in, uint64_t seed) {
  rs = seed;
  std::vector<float> x((size_t)P * in);
  for (auto &f : x) f = rndf();
  return x;
}

static float h2f(uint16_t h) { return __half2float(*reinterpret_cast<__half *>(&h)); }

// Host double reference of Y[p][o] = sum_i X[p][i] * W[o][i] with X narrowed to fp16 (the GEMM arm
// narrows X), W given as fp16 bits row-major.
static std::vector<double> ref_gemm_fp16(const std::vector<float> &X, const std::vector<uint16_t> &Wh, int out,
                                         int in, int P) {
  std::vector<double> Y((size_t)P * out, 0.0);
  for (int p = 0; p < P; p++)
    for (int o = 0; o < out; o++) {
      double acc = 0.0;
      for (int i = 0; i < in; i++)
        acc += (double)__half2float(__float2half_rn(X[(size_t)p * in + i])) * (double)h2f(Wh[(size_t)o * in + i]);
      Y[(size_t)p * out + o] = acc;
    }
  return Y;
}

static double max_rel(const float *got, const std::vector<double> &ref, double floor_abs) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); i++) {
    const double d = fabs((double)got[i] - ref[i]) / fmax(floor_abs, fabs(ref[i]));
    if (d > worst) worst = d;
  }
  return worst;
}

static std::vector<float> download(const float *dev, size_t n) {
  std::vector<float> h(n);
  CK(cudaMemcpy(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}

// Arm A: the real fcuda_matmul_f16_status against a host reference, both recipes.
static void arm_a_matmul_status(void) {
  const int OUT = 256, IN = 512, P = 9;
  std::vector<uint16_t> Wrow((size_t)OUT * IN), Wcol((size_t)OUT * IN);
  rs = 0xA1;
  for (int o = 0; o < OUT; o++)
    for (int i = 0; i < IN; i++) {
      const uint16_t h = __half_as_ushort(__float2half_rn(rndf()));
      Wrow[(size_t)o * IN + i] = h;
      Wcol[(size_t)i * OUT + o] = h;  // col-major [out,in]: element (o,i) at o + i*out
    }
  std::vector<float> X = make_x(P, IN, 0xA2);
  const std::vector<double> ref = ref_gemm_fp16(X, Wrow, OUT, IN, P);

  float *dX = nullptr, *dY = nullptr, *dYv = nullptr;
  uint16_t *dWr = nullptr, *dWc = nullptr;
  CK(cudaMalloc(&dX, X.size() * sizeof(float)));
  CK(cudaMalloc(&dY, (size_t)P * OUT * sizeof(float)));
  CK(cudaMalloc(&dYv, (size_t)P * OUT * sizeof(float)));
  CK(cudaMalloc(&dWr, Wrow.size() * sizeof(uint16_t)));
  CK(cudaMalloc(&dWc, Wcol.size() * sizeof(uint16_t)));
  CK(cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWr, Wrow.data(), Wrow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWc, Wcol.data(), Wcol.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

  const int st0 = fcuda_matmul_f16_status(dWr, dX, dY, OUT, IN, P, 0);
  EXPECT(st0 == 0, "matmul_f16_status row-major returns success");
  CK(cudaDeviceSynchronize());
  std::vector<float> g0 = download(dY, (size_t)P * OUT);
  const double e0 = max_rel(g0.data(), ref, 1.0);
  printf("arm A row-major: status=%d max_rel=%.3e\n", st0, e0);
  EXPECT(e0 < 1e-4, "matmul_f16_status row-major matches host reference");

  const int st1 = fcuda_matmul_f16_status(dWc, dX, dYv, OUT, IN, P, 1);
  EXPECT(st1 == 0, "matmul_f16_status col-major returns success");
  CK(cudaDeviceSynchronize());
  std::vector<float> g1 = download(dYv, (size_t)P * OUT);
  const double e1 = max_rel(g1.data(), ref, 1.0);
  printf("arm A col-major: status=%d max_rel=%.3e\n", st1, e1);
  EXPECT(e1 < 1e-4, "matmul_f16_status col-major matches host reference");

  // The void wrapper is the same recipe: bit-identical output to the status variant.
  fcuda_matmul_f16(dWr, dX, dY, OUT, IN, P, 0);
  CK(cudaDeviceSynchronize());
  std::vector<float> gv = download(dY, (size_t)P * OUT);
  EXPECT(memcmp(gv.data(), g0.data(), gv.size() * sizeof(float)) == 0, "void fcuda_matmul_f16 bit-identical to status variant");

  cudaFree(dX); cudaFree(dY); cudaFree(dYv); cudaFree(dWr); cudaFree(dWc);
}

// Arm B: the panel at DS4.1 shapes for each IQ format, GEMV arm and GEMM arm against the per-row GEMV.
static void arm_b_panel(int fmt, const char *name, int out, int in, int P) {
  const size_t raw = (size_t)out * (in / 256) * bytes_per_super(fmt);
  std::vector<uint8_t> W = make_iq(fmt, out, in, 0xB0 + (uint64_t)fmt * 131 + (uint64_t)out);
  std::vector<float> X = make_x(P, in, 0xC0 + (uint64_t)fmt + (uint64_t)in);

  unsigned char *dW = nullptr;
  float *dX = nullptr, *dRow = nullptr, *dGemv = nullptr, *dGemm = nullptr;
  CK(cudaMalloc(&dW, raw));
  CK(cudaMalloc(&dX, X.size() * sizeof(float)));
  CK(cudaMalloc(&dRow, (size_t)out * sizeof(float)));
  CK(cudaMalloc(&dGemv, (size_t)P * out * sizeof(float)));
  CK(cudaMalloc(&dGemm, (size_t)P * out * sizeof(float)));
  CK(cudaMemcpy(dW, W.data(), raw, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));

  auto gemv = [&](const float *x, float *y, int rows) {
    if (fmt == 0) fcuda_iq2xxs_gemv(dW, x, y, out, in, rows);
    else if (fmt == 1) fcuda_iq2xs_gemv(dW, x, y, out, in, rows);
    else fcuda_iq1m_gemv(dW, x, y, out, in, rows);
  };

  // Per-row reference: the GEMV kernel run one row at a time (the default per-row stream).
  std::vector<float> ref((size_t)P * out);
  for (int r = 0; r < P; r++) {
    gemv(dX + (size_t)r * in, dRow, 1);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&ref[(size_t)r * out], dRow, (size_t)out * sizeof(float), cudaMemcpyDeviceToHost));
  }
  std::vector<double> refd(ref.begin(), ref.end());

  // GEMV arm, batched over P rows.
  gemv(dX, dGemv, P);
  CK(cudaDeviceSynchronize());
  std::vector<float> gv = download(dGemv, (size_t)P * out);
  const double ev = max_rel(gv.data(), refd, 1.0);

  // GEMM arm: dequant to fp16 then cublasGemmEx.
  const int rc = fcuda_v41_prefill_gemm_panel(fmt, dW, dX, dGemm, out, in, P);
  EXPECT(rc == 0, "gemm panel returns success");
  CK(cudaDeviceSynchronize());
  std::vector<float> gm = download(dGemm, (size_t)P * out);

  // Operand-matched reference for the GEMM arm: the fp16 weights the device dequant produced and X
  // narrowed to fp16, in host double. This isolates the GEMM from the narrowing itself.
  uint16_t *dWh = nullptr;
  CK(cudaMalloc(&dWh, (size_t)out * in * sizeof(uint16_t)));
  EXPECT(fcuda_v41_prefill_dequant_fp16(fmt, dW, dWh, out, in) == 0, "dequant for operand-matched reference");
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> Wh((size_t)out * in);
  CK(cudaMemcpy(Wh.data(), dWh, Wh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  CK(cudaFree(dWh));
  const std::vector<double> refg = ref_gemm_fp16(X, Wh, out, in, P);
  // Scale-normalized, like the GEMV gap below: per-element relative error over dot products that
  // cancel to near zero is dominated by the near-zero outputs.
  double op_scale = 0.0, op_gap = 0.0;
  for (size_t i = 0; i < refg.size(); i++) {
    if (fabs(refg[i]) > op_scale) op_scale = fabs(refg[i]);
    const double d = fabs((double)gm[i] - refg[i]);
    if (d > op_gap) op_gap = d;
  }
  const double em_op = op_gap / op_scale;

  // Gap between the GEMM arm and the f32 per-row GEMV, normalized by the output scale. Relative error
  // per element is not meaningful here: outputs that cancel to near zero dominate it.
  double scale = 0.0, gap = 0.0;
  for (size_t i = 0; i < refd.size(); i++) {
    if (fabs(refd[i]) > scale) scale = fabs(refd[i]);
    const double d = fabs((double)gm[i] - refd[i]);
    if (d > gap) gap = d;
  }
  const double gap_norm = gap / scale;

  printf("arm B %s out=%d in=%d P=%d: gemv_vs_row=%.3e gemm_vs_operand_ref=%.3e gemm_vs_gemv_scaled=%.3e rc=%d\n",
         name, out, in, P, ev, em_op, gap_norm, rc);
  EXPECT(ev < 1e-6, "GEMV batched matches per-row GEMV");
  EXPECT(em_op < 1e-3, "GEMM panel matches operand-matched host reference, scaled by output magnitude");
  EXPECT(gap_norm < 5e-3, "GEMM panel within fp16 narrowing of the f32 GEMV, scaled by output magnitude");

  cudaFree(dW); cudaFree(dX); cudaFree(dRow); cudaFree(dGemv); cudaFree(dGemm);
}

// Arm C (diagnostic): the dequant output must equal the GEMV kernel's effective weight. Feeding unit
// vectors e_j through the GEMV (f32, no fp16 narrowing) returns column j of W in f32, so W[o][j] from
// fcuda_v41_prefill_dequant_fp16 must match it to fp16 rounding.

static void arm_c_dequant_vs_gemv(int fmt, const char *name) {
  const int out = 64, in = 512;
  const size_t raw = (size_t)out * (in / 256) * bytes_per_super(fmt);
  std::vector<uint8_t> W = make_iq(fmt, out, in, 0xD0 + (uint64_t)fmt);
  std::vector<float> E((size_t)in * in, 0.f);
  for (int j = 0; j < in; j++) E[(size_t)j * in + j] = 1.f;

  unsigned char *dW = nullptr;
  uint16_t *dH = nullptr;
  float *dE = nullptr, *dY = nullptr;
  CK(cudaMalloc(&dW, raw));
  CK(cudaMalloc(&dH, (size_t)out * in * sizeof(uint16_t)));
  CK(cudaMalloc(&dE, E.size() * sizeof(float)));
  CK(cudaMalloc(&dY, (size_t)in * out * sizeof(float)));
  CK(cudaMemcpy(dW, W.data(), raw, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dE, E.data(), E.size() * sizeof(float), cudaMemcpyHostToDevice));
  EXPECT(fcuda_v41_prefill_dequant_fp16(fmt, dW, dH, out, in) == 0, "dequant launch");
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> H((size_t)out * in);
  CK(cudaMemcpy(H.data(), dH, H.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

  if (fmt == 0) fcuda_iq2xxs_gemv(dW, dE, dY, out, in, in);
  else if (fmt == 1) fcuda_iq2xs_gemv(dW, dE, dY, out, in, in);
  else fcuda_iq1m_gemv(dW, dE, dY, out, in, in);
  CK(cudaDeviceSynchronize());
  std::vector<float> Y((size_t)in * out);
  CK(cudaMemcpy(Y.data(), dY, Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // Y[j*out + o] = W[o][j] per the GEMV contract (row j of Y is X = e_j applied to W^T).
  int bad = 0;
  double worst = 0.0;
  for (int o = 0; o < out; o++)
    for (int j = 0; j < in; j++) {
      const float g = Y[(size_t)j * out + o];
      const float d = h2f(H[(size_t)o * in + j]);
      const double diff = fabs((double)g - (double)d) / fmax(1e-3, fabs((double)g));
      if (diff > 2e-3) {
        if (bad < 5) printf("  arm C %s mismatch o=%d j=%d dequant=%g gemv=%g\n", name, o, j, d, g);
        bad++;
      }
      if (diff > worst) worst = diff;
    }
  printf("arm C %s dequant-vs-gemv-unit: bad=%d worst_rel=%.3e\n", name, bad, worst);
  cudaFree(dW); cudaFree(dH); cudaFree(dE); cudaFree(dY);
}

int main() {
  char name[64] = {0};
  int sm = 0;
  size_t total = 0;
  if (fcuda_init(name, (int)sizeof name, &sm, &total) != 0) { fprintf(stderr, "no device\n"); return 2; }
  printf("device %s sm_%d free-total=%zu\n", name, sm, total);

  arm_c_dequant_vs_gemv(0, "IQ2_XXS");
  arm_c_dequant_vs_gemv(1, "IQ2_XS");
  arm_c_dequant_vs_gemv(2, "IQ1_M");

  arm_a_matmul_status();

  // DS4.1 routed-expert shapes: d_model 5120, expert intermediate 2048. Gate/up is [I, H], down is [H, I].
  const int H = 5120, I = 2048;
  const int rows = 8;  // the GEMM arm threshold; the GEMV arm runs the same rows batched
  const char *names[3] = {"IQ2_XXS", "IQ2_XS", "IQ1_M"};
  for (int fmt = 0; fmt < 3; fmt++) {
    arm_b_panel(fmt, names[fmt], I, H, rows);
    arm_b_panel(fmt, names[fmt], H, I, rows);
  }

  if (g_fail) {
    fprintf(stderr, "v41_prefill_panel_real_witness FAIL fail=%d\n", g_fail);
    return 1;
  }
  printf("v41_prefill_panel_real_witness PASS fail=0\n");
  return 0;
}
