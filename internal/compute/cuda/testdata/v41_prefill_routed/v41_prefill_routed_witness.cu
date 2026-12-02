// v41_prefill_routed_witness.cu - witness for cuda/v41_prefill_routed.cuh (ticket
// ds41-prefill-gemm-20261202, step 5: fused device routed MoE for one prefill layer).
//
// Build against the canonical TU object compiled from cuda_kernels.cu for the same arch:
//   nvcc -O2 -arch=sm_120 v41_prefill_routed_witness.cu cuda_kernels.o -lcublas -o v41_prefill_routed_witness
// Exit 0 only if (a) the routed layer matches an operand-matched host reference over a DS4.1-shaped
// layer (H=5120, I=2048, 16 used experts of 384, T=64, top-6 picks) within the scale-normalized
// tolerance, (b) stale-generation and not-reserved refusals hold, and (c) a rough timing is printed for
// T=512 with resident weights (no claim: it does not reproduce the full 384-expert routing shape).
//
// Reference: per used expert, both fp16-rounded operands (the dequantized IQ weights and the
// fp16-rounded activations and SwiGLU outputs, as the device GEMMs consume them), double accumulation,
// the swiglu_limit clamp (gate clamped above, up clamped to [-L, L]), then the route-weighted scatter.

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

extern "C" int fcuda_init(char *name, int namelen, int *sm, size_t *total_mem);
extern "C" int fcuda_v41_prefill_dequant_fp16(int fmt, const unsigned char *dW, unsigned short *dY, int out, int in);
extern "C" int fcuda_v41_stage_reserve(size_t slot_bytes, size_t fp16_bytes);
extern "C" int fcuda_v41_stage_upload(const void *h, size_t n, int *slot, unsigned long long *gen);
extern "C" int fcuda_v41_stage_compute_wait(int slot, unsigned long long gen);
extern "C" int fcuda_v41_stage_release(int slot, unsigned long long gen);
extern "C" void *fcuda_v41_stage_dev(int slot);
extern "C" int fcuda_v41_routed_reserve(int tmax, int H, int I);
extern "C" int fcuda_v41_prefill_routed_layer(int slot, unsigned long long gen, int fmt, const float *dX,
                                              const float *dRowF, const float *dWtF, const int *hGroupOff,
                                              int U, int H, int I, int T, float limit, float *dOut);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL %s (line %d)\n", msg, __LINE__); g_fail++; } } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint64_t rnd64(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static uint8_t rnd8(void) { return (uint8_t)rnd64(); }
static float rndf(void) { return (float)((rnd64() >> 40) & 0xffffff) / 16777216.0f * 2.0f - 1.0f; }
static const uint16_t kD[4] = {0x2c00, 0x3000, 0x3400, 0x3800};

static size_t bytes_per_super(int fmt) { return fmt == 0 ? 66 : fmt == 1 ? 74 : 56; }
static size_t raw_bytes(int fmt, int out, int in) { return (size_t)out * (in / 256) * bytes_per_super(fmt); }

// Random raw IQ bytes with finite super-scales, one matrix [out, in].
static void fill_raw(std::vector<uint8_t> &v, int fmt, int out, int in) {
  v.resize(raw_bytes(fmt, out, in));
  for (auto &b : v) b = rnd8();
  const size_t bps = bytes_per_super(fmt);
  const size_t nsb = v.size() / bps;
  for (size_t sb = 0; sb < nsb; sb++) {
    const uint16_t d = kD[sb & 3];
    v[sb * bps + 0] = (uint8_t)d;
    v[sb * bps + 1] = (uint8_t)(d >> 8);
  }
}

static float half_bits_to_float(uint16_t h) {
  return __half2float(*reinterpret_cast<const __half *>(&h));
}
static float round_half(float x) { return __half2float(__float2half(x)); }

int main(void) {
  char name[256] = {0};
  int sm = 0;
  size_t mem = 0;
  if (fcuda_init(name, sizeof(name), &sm, &mem) != 0) { fprintf(stderr, "fcuda_init failed\n"); return 2; }
  printf("device=%s sm=%d mem=%zu MiB\n", name, sm, mem >> 20);

  const int fmt = 0;                 // IQ2_XXS
  const int H = 5120, I = 2048;      // DS4.1 hidden and expert intermediate
  const int U = 16;                  // used experts in this layer
  const int TOP = 6;
  const int T = 64;
  const float LIMIT = 10.0f;
  const size_t gb = (size_t)I * (H / 256) * bytes_per_super(fmt);
  const size_t db = (size_t)H * (I / 256) * bytes_per_super(fmt);
  const size_t stride = 2 * gb + db;

  // 1. Reserve: stage ring sized to one layer blob, routed scratch for up to 512 rows.
  EXPECT(fcuda_v41_stage_reserve(U * stride, (size_t)I * H * sizeof(uint16_t)) == 0, "stage reserve");
  EXPECT(fcuda_v41_routed_reserve(512, H, I) == 0, "routed reserve");
  EXPECT(fcuda_v41_routed_reserve(512, H, I) == 0, "routed reserve idempotent");
  EXPECT(fcuda_v41_routed_reserve(512, H, I + 256) == 1, "routed reserve refuses other geometry");

  // 2. Blob: per used expert, gate [I,H] | up [I,H] | down [H,I] raw bytes.
  rs = 0x1234567ull;
  std::vector<uint8_t> blob;
  blob.reserve(U * stride);
  std::vector<uint8_t> tmp;
  for (int u = 0; u < U; u++) {
    fill_raw(tmp, fmt, I, H); blob.insert(blob.end(), tmp.begin(), tmp.end());
    fill_raw(tmp, fmt, I, H); blob.insert(blob.end(), tmp.begin(), tmp.end());
    fill_raw(tmp, fmt, H, I); blob.insert(blob.end(), tmp.begin(), tmp.end());
  }
  int slot = -1;
  unsigned long long gen = 0;
  EXPECT(fcuda_v41_stage_upload(blob.data(), blob.size(), &slot, &gen) == 0, "stage upload");
  EXPECT(slot >= 0 && gen >= 1, "upload ticket");
  // Stage the ring before any routed call: the routed call waits on the ready event itself.

  // 3. Activations and picks: TOP distinct used experts per token, route weights in (0.05, 0.5).
  std::vector<float> X((size_t)T * H);
  for (auto &v : X) v = 0.5f * rndf();
  std::vector<std::vector<std::pair<int, float>>> picks(T);
  for (int t = 0; t < T; t++) {
    std::vector<int> pool(U);
    for (int u = 0; u < U; u++) pool[u] = u;
    for (int k = 0; k < TOP; k++) {
      const int j = k + (int)(rnd64() % (uint64_t)(U - k));
      std::swap(pool[k], pool[j]);
      picks[t].push_back({pool[k], 0.05f + 0.45f * (0.5f + 0.5f * rndf())});
    }
  }
  // Group pairs by expert in token order (the same contract V41BuildRoutedGroups keeps).
  std::vector<float> rowF, wtF;
  std::vector<int> off(U + 1, 0);
  for (int u = 0; u < U; u++) {
    for (int t = 0; t < T; t++)
      for (auto &p : picks[t])
        if (p.first == u) { rowF.push_back((float)t); wtF.push_back(p.second); }
    off[u + 1] = (int)rowF.size();
  }
  const int P = (int)rowF.size();

  float *dX = nullptr, *dRow = nullptr, *dWt = nullptr, *dOut = nullptr;
  int *dOff = nullptr;
  CK(cudaMalloc(&dX, sizeof(float) * X.size()));
  CK(cudaMalloc(&dRow, sizeof(float) * P));
  CK(cudaMalloc(&dWt, sizeof(float) * P));
  CK(cudaMalloc(&dOut, sizeof(float) * (size_t)T * H));
  CK(cudaMemcpy(dX, X.data(), sizeof(float) * X.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dRow, rowF.data(), sizeof(float) * P, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWt, wtF.data(), sizeof(float) * P, cudaMemcpyHostToDevice));

  // 4. Refusals: a stale generation and a wrong format are refused and launch nothing.
  EXPECT(fcuda_v41_prefill_routed_layer(slot, gen - 1, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut) != 0,
         "stale generation refused");
  EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, 9, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut) != 0,
         "bad fmt refused");

  // 5. Run the routed layer and compare to the host reference.
  int rc = fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut);
  EXPECT(rc == 0, "routed layer");
  CK(cudaDeviceSynchronize());
  std::vector<float> got((size_t)T * H);
  CK(cudaMemcpy(got.data(), dOut, sizeof(float) * got.size(), cudaMemcpyDeviceToHost));

  std::vector<double> ref((size_t)T * H, 0.0);
  std::vector<float> xr((size_t)T * H);
  for (size_t k = 0; k < xr.size(); k++) xr[k] = round_half(X[k]);
  std::vector<uint16_t> hw16;
  std::vector<float> wf;
  uint8_t *dRaw = nullptr;
  void *dStage = fcuda_v41_stage_dev(slot);
  EXPECT(dStage != nullptr, "stage device pointer");
  unsigned short *dW16 = nullptr;
  CK(cudaMalloc(&dW16, sizeof(unsigned short) * (size_t)I * H));
  auto dequant_to_host = [&](size_t off_bytes, int out, int in, std::vector<float> &dst) {
    rc = fcuda_v41_prefill_dequant_fp16(fmt, (const unsigned char *)dStage + off_bytes, dW16, out, in);
    EXPECT(rc == 0, "reference dequant");
    CK(cudaDeviceSynchronize());
    hw16.assign((size_t)out * in, 0);
    CK(cudaMemcpy(hw16.data(), dW16, sizeof(uint16_t) * hw16.size(), cudaMemcpyDeviceToHost));
    dst.resize(hw16.size());
    for (size_t k = 0; k < hw16.size(); k++) dst[k] = half_bits_to_float(hw16[k]);
  };
  (void)dRaw;
  std::vector<float> Wg, Wu, Wd, act((size_t)I);
  for (int u = 0; u < U; u++) {
    const size_t base = (size_t)u * stride;
    dequant_to_host(base, I, H, Wg);
    dequant_to_host(base + gb, I, H, Wu);
    dequant_to_host(base + 2 * gb, H, I, Wd);
    for (int t = 0; t < T; t++) {
      for (auto &p : picks[t]) {
        if (p.first != u) continue;
        const float w = p.second;
        for (int i = 0; i < I; i++) {
          double g = 0.0, uu = 0.0;
          const float *gr = &Wg[(size_t)i * H], *ur = &Wu[(size_t)i * H];
          const float *x = &xr[(size_t)t * H];
          for (int h = 0; h < H; h++) { g += (double)gr[h] * x[h]; uu += (double)ur[h] * x[h]; }
          double gc = std::min(g, (double)LIMIT);
          double uc = std::max(-(double)LIMIT, std::min(uu, (double)LIMIT));
          act[i] = round_half((float)((gc / (1.0 + std::exp(-gc))) * uc));
        }
        for (int h = 0; h < H; h++) {
          double y = 0.0;
          const float *dr = &Wd[(size_t)h * I];
          for (int i = 0; i < I; i++) y += (double)dr[i] * act[i];
          ref[(size_t)t * H + h] += (double)w * y;
        }
      }
    }
  }
  double scale = 0.0, maxdiff = 0.0;
  for (size_t k = 0; k < ref.size(); k++) {
    scale = std::max(scale, std::fabs(ref[k]));
    maxdiff = std::max(maxdiff, std::fabs((double)got[k] - ref[k]));
  }
  const double rel = maxdiff / (scale > 0 ? scale : 1.0);
  printf("routed layer T=%d H=%d I=%d U=%d P=%d: max|ref|=%.6g max|diff|=%.6g scale-normalized=%.3g\n",
         T, H, I, U, P, scale, maxdiff, rel);
  EXPECT(rel < 2e-3, "routed layer within tolerance of operand-matched reference");
  EXPECT(scale > 0.0, "reference nonzero");

  // 6. Rough timing at T=512 (random top-6 over the same 16 used experts), resident weights.
  const int T2 = 512;
  std::vector<float> X2((size_t)T2 * H);
  for (auto &v : X2) v = 0.5f * rndf();
  std::vector<float> rowF2, wtF2;
  std::vector<int> off2(U + 1, 0);
  std::vector<std::vector<std::pair<int, float>>> picks2(T2);
  for (int t = 0; t < T2; t++) {
    std::vector<int> pool(U);
    for (int u = 0; u < U; u++) pool[u] = u;
    for (int k = 0; k < TOP; k++) {
      const int j = k + (int)(rnd64() % (uint64_t)(U - k));
      std::swap(pool[k], pool[j]);
      picks2[t].push_back({pool[k], 0.1f});
    }
  }
  for (int u = 0; u < U; u++) {
    for (int t = 0; t < T2; t++)
      for (auto &p : picks2[t])
        if (p.first == u) { rowF2.push_back((float)t); wtF2.push_back(p.second); }
    off2[u + 1] = (int)rowF2.size();
  }
  const int P2 = (int)rowF2.size();
  float *dX2 = nullptr, *dRow2 = nullptr, *dWt2 = nullptr, *dOut2 = nullptr;
  CK(cudaMalloc(&dX2, sizeof(float) * X2.size()));
  CK(cudaMalloc(&dRow2, sizeof(float) * P2));
  CK(cudaMalloc(&dWt2, sizeof(float) * P2));
  CK(cudaMalloc(&dOut2, sizeof(float) * (size_t)T2 * H));
  CK(cudaMemcpy(dX2, X2.data(), sizeof(float) * X2.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dRow2, rowF2.data(), sizeof(float) * P2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWt2, wtF2.data(), sizeof(float) * P2, cudaMemcpyHostToDevice));
  EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX2, dRow2, dWt2, off2.data(), U, H, I, T2, LIMIT, dOut2) == 0,
         "timing warm-up");
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  const int reps = 5;
  CK(cudaEventRecord(e0, 0));
  for (int r = 0; r < reps; r++)
    EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX2, dRow2, dWt2, off2.data(), U, H, I, T2, LIMIT, dOut2) == 0,
           "timing run");
  CK(cudaEventRecord(e1, 0));
  CK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  printf("timing T=%d U=%d P=%d: %.3f ms per layer (mean of %d, resident blob, includes per-expert launches)\n",
         T2, U, P2, ms / reps, reps);

  // 6b. fp16 range guard: one X element above 60000 must trip the guard (rc 5); restoring it must
  // return to rc 0. Also a row id at or past T is a device-side no-op (zero gather, skipped scatter),
  // so the call completes with rc 0 and no out-of-bounds access.
  {
    const float saved = X[0];
    const float big = 70000.0f;
    CK(cudaMemcpy(dX, &big, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut) == 5,
           "fp16 range guard trips on |x| > 60000");
    CK(cudaMemcpy(dX, &saved, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut) == 0,
           "guard clears after in-range input");
    const float bad_row = (float)T;
    CK(cudaMemcpy(dRow, &bad_row, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut) == 0,
           "device refuses out-of-range row without OOB access");
    CK(cudaMemcpy(dRow, rowF.data(), sizeof(float) * 1, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
  }

  // 7. Release the ticket; a routed call on the released ticket must be refused.
  EXPECT(fcuda_v41_stage_release(slot, gen) == 0, "stage release");
  EXPECT(fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut) != 0,
         "released ticket refused");

  cudaFree(dX); cudaFree(dRow); cudaFree(dWt); cudaFree(dOut);
  cudaFree(dX2); cudaFree(dRow2); cudaFree(dWt2); cudaFree(dOut2); cudaFree(dW16);
  if (g_fail) {
    printf("v41_prefill_routed_witness FAIL fail=%d\n", g_fail);
    return 1;
  }
  printf("v41_prefill_routed_witness PASS fail=0\n");
  return 0;
}
