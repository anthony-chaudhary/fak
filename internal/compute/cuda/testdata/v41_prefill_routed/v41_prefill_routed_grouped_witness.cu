// v41_prefill_routed_grouped_witness.cu - witness for cuda/v41_prefill_routed_grouped.cuh (ticket
// ds41-prefill-gemm-20261202, V2: grouped expert GEMMs for one prefill layer).
//
// Build against the canonical TU object compiled from cuda_kernels.cu for the same arch:
//   nvcc -O2 -arch=sm_120 v41_prefill_routed_grouped_witness.cu cuda_kernels.o -lcublas -o v41_prefill_routed_grouped_witness
// Usage: v41_prefill_routed_grouped_witness [I] [U] [TMAX]   (defaults I=256, U=384, TMAX=2048; H=5120, top-6 picks)
// A tier with T > TMAX is printed as SKIP and not run. argv[4] is the fp16 slab budget in MiB (default 32).
//
// Exit 0 only if, for T=512 and T=2048 with U used experts of E=U and top-6 uniform routing:
//   (a) the grouped entry matches the per-expert entry on the same staged blob and routing within the
//       scale-normalized tolerance (not bit-identical: batched GEMM shapes and atomicAdd scatter);
//   (b) both return 0;
// and the refusals hold: a stale generation is refused and the fp16 range guard trips (rc 5) and clears.
// Timing is printed for both entries (mean of 3 after one warm-up). I defaults to 256, not the DS4.1 2048,
// because the Aegis card had ~1.1 GB free VRAM while the peer serving unit held the rest; the shape used
// is printed.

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
extern "C" int fcuda_v41_stage_reserve(size_t slot_bytes, size_t fp16_bytes);
extern "C" int fcuda_v41_stage_upload(const void *h, size_t n, int *slot, unsigned long long *gen);
extern "C" int fcuda_v41_stage_release(int slot, unsigned long long gen);
extern "C" int fcuda_v41_routed_reserve(int tmax, int H, int I);
extern "C" int fcuda_v41_prefill_routed_layer(int slot, unsigned long long gen, int fmt, const float *dX,
                                              const float *dRowF, const float *dWtF, const int *hGroupOff,
                                              int U, int H, int I, int T, float limit, float *dOut);
extern "C" int fcuda_v41_routed_grouped_reserve(int tmax, int E, int H, int I, size_t slab_bytes);
extern "C" int fcuda_v41_prefill_routed_layer_grouped(int slot, unsigned long long gen, int fmt, const float *dX,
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

struct Routing {
  std::vector<float> rowF, wtF;   // P pairs grouped by used expert, ascending token within a group
  std::vector<int> off;           // U+1 group offsets
  int P = 0;
};

// Top-TOP distinct experts per token over U experts, uniform. Pairs are grouped by expert.
static Routing make_routing(int T, int U, int TOP) {
  Routing r;
  std::vector<std::vector<int>> tok(U);
  std::vector<std::vector<float>> wt(U);
  for (int t = 0; t < T; t++) {
    std::vector<int> pool(U);
    for (int u = 0; u < U; u++) pool[u] = u;
    for (int k = 0; k < TOP; k++) {
      const int j = k + (int)(rnd64() % (uint64_t)(U - k));
      std::swap(pool[k], pool[j]);
      tok[pool[k]].push_back(t);
      wt[pool[k]].push_back(0.05f + 0.45f * (0.5f + 0.5f * rndf()));
    }
  }
  r.off.assign(U + 1, 0);
  for (int u = 0; u < U; u++) {
    for (size_t q = 0; q < tok[u].size(); q++) { r.rowF.push_back((float)tok[u][q]); r.wtF.push_back(wt[u][q]); }
    r.off[u + 1] = (int)r.rowF.size();
  }
  r.P = (int)r.rowF.size();
  return r;
}

int main(int argc, char **argv) {
  char name[256] = {0};
  int sm = 0;
  size_t mem = 0;
  if (fcuda_init(name, sizeof(name), &sm, &mem) != 0) { fprintf(stderr, "fcuda_init failed\n"); return 2; }
  printf("device=%s sm=%d mem=%zu MiB\n", name, sm, mem >> 20);

  const int fmt = 0;                 // IQ2_XXS
  const int H = 5120;
  const int I = argc > 1 ? atoi(argv[1]) : 256;
  const int U = argc > 2 ? atoi(argv[2]) : 384;
  const int E = U;
  const int TOP = 6;
  const int TMAX = argc > 3 ? atoi(argv[3]) : 2048;  // rows of the scratch reservation; tiers above it are SKIPped
  const float LIMIT = 10.0f;
  const size_t gb = (size_t)I * (H / 256) * bytes_per_super(fmt);
  const size_t db = (size_t)H * (I / 256) * bytes_per_super(fmt);
  const size_t stride = 2 * gb + db;
  const size_t slab_bytes = (size_t)(argc > 4 ? atoi(argv[4]) : 32) << 20;  // fp16 slab budget in MiB
  printf("shape H=%d I=%d E=%d U=%d top=%d tmax=%d blob=%.1f MiB slab_budget=%zu MiB\n",
         H, I, E, U, TOP, TMAX, (double)(U * stride) / (1 << 20), slab_bytes >> 20);

  EXPECT(fcuda_v41_stage_reserve(U * stride, (size_t)I * H * sizeof(uint16_t)) == 0, "stage reserve");
  EXPECT(fcuda_v41_routed_reserve(TMAX, H, I) == 0, "per-expert routed reserve");
  EXPECT(fcuda_v41_routed_grouped_reserve(TMAX, E, H, I, slab_bytes) == 0, "grouped routed reserve");
  EXPECT(fcuda_v41_routed_grouped_reserve(TMAX, E, H, I, slab_bytes) == 0, "grouped reserve idempotent");
  EXPECT(fcuda_v41_routed_grouped_reserve(TMAX, E, H, I + 256, slab_bytes) == 1, "grouped refuses other geometry");
  if (g_fail) { printf("v41_prefill_routed_grouped_witness FAIL fail=%d\n", g_fail); return 1; }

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
  std::vector<uint8_t>().swap(blob);

  // Activations are shared across the two token counts; the first T rows of X2 are X.
  std::vector<float> X2((size_t)TMAX * H);
  for (auto &v : X2) v = 0.5f * rndf();

  auto run = [&](bool grouped, int T, const float *dX, const float *dRow, const float *dWt,
                 const std::vector<int> &off, float *dOut) -> int {
    if (grouped)
      return fcuda_v41_prefill_routed_layer_grouped(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut);
    return fcuda_v41_prefill_routed_layer(slot, gen, fmt, dX, dRow, dWt, off.data(), U, H, I, T, LIMIT, dOut);
  };

  float *dX = nullptr;
  CK(cudaMalloc(&dX, sizeof(float) * X2.size()));
  CK(cudaMemcpy(dX, X2.data(), sizeof(float) * X2.size(), cudaMemcpyHostToDevice));

  const int tiers[2] = {512, 2048};
  float *dRow = nullptr, *dWt = nullptr, *dOutRef = nullptr, *dOutGrp = nullptr;
  for (int ti = 0; ti < 2; ti++) {
    const int T = tiers[ti];
    if (T > TMAX) { printf("SKIP T=%d > tmax=%d (device VRAM headroom)\n", T, TMAX); continue; }
    Routing r = make_routing(T, U, TOP);
    const int P = r.P;
    int maxgroup = 0;
    for (int u = 0; u < U; u++) maxgroup = std::max(maxgroup, r.off[u + 1] - r.off[u]);
    if (dRow) CK(cudaFree(dRow));
    if (dWt) CK(cudaFree(dWt));
    if (dOutRef) CK(cudaFree(dOutRef));
    if (dOutGrp) CK(cudaFree(dOutGrp));
    CK(cudaMalloc(&dRow, sizeof(float) * (size_t)P));
    CK(cudaMalloc(&dWt, sizeof(float) * (size_t)P));
    CK(cudaMalloc(&dOutRef, sizeof(float) * (size_t)T * H));
    CK(cudaMalloc(&dOutGrp, sizeof(float) * (size_t)T * H));
    CK(cudaMemcpy(dRow, r.rowF.data(), sizeof(float) * P, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dWt, r.wtF.data(), sizeof(float) * P, cudaMemcpyHostToDevice));

    int rc_ref = run(false, T, dX, dRow, dWt, r.off, dOutRef);
    EXPECT(rc_ref == 0, "per-expert layer");
    CK(cudaDeviceSynchronize());
    int rc_grp = run(true, T, dX, dRow, dWt, r.off, dOutGrp);
    EXPECT(rc_grp == 0, "grouped layer");
    CK(cudaDeviceSynchronize());

    std::vector<float> ref((size_t)T * H), got((size_t)T * H);
    CK(cudaMemcpy(ref.data(), dOutRef, sizeof(float) * ref.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), dOutGrp, sizeof(float) * got.size(), cudaMemcpyDeviceToHost));
    double scale = 0.0, maxdiff = 0.0;
    for (size_t k = 0; k < ref.size(); k++) {
      scale = std::max(scale, (double)std::fabs(ref[k]));
      maxdiff = std::max(maxdiff, (double)std::fabs((double)got[k] - (double)ref[k]));
    }
    const double rel = maxdiff / (scale > 0 ? scale : 1.0);
    printf("T=%d P=%d used=%d mean_rows=%.1f max_rows=%d: grouped vs per-expert max|ref|=%.6g max|diff|=%.6g scale-normalized=%.3g\n",
           T, P, U, (double)P / U, maxgroup, scale, maxdiff, rel);
    EXPECT(rel < 2e-3, "grouped layer within tolerance of per-expert layer");
    EXPECT(scale > 0.0, "reference nonzero");

    // Timing: one warm-up, then the mean of 3 runs of each entry.
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int which = 0; which < 2; which++) {
      const bool grouped = which == 1;
      float *dO = grouped ? dOutGrp : dOutRef;
      run(grouped, T, dX, dRow, dWt, r.off, dO);
      CK(cudaDeviceSynchronize());
      const int reps = 3;
      CK(cudaEventRecord(e0, 0));
      for (int k = 0; k < reps; k++)
        EXPECT(run(grouped, T, dX, dRow, dWt, r.off, dO) == 0, "timing run");
      CK(cudaEventRecord(e1, 0));
      CK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      printf("timing T=%d U=%d P=%d %s: %.3f ms per layer (mean of %d)\n",
             T, U, P, grouped ? "grouped" : "per-expert", ms / reps, reps);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
  }

  // Refusal: a stale generation is refused by the grouped entry.
  {
    Routing r = make_routing(64, U, TOP);
    float *dR = nullptr, *dW = nullptr, *dO = nullptr;
    CK(cudaMalloc(&dR, sizeof(float) * (size_t)r.P));
    CK(cudaMalloc(&dW, sizeof(float) * (size_t)r.P));
    CK(cudaMalloc(&dO, sizeof(float) * (size_t)64 * H));
    CK(cudaMemcpy(dR, r.rowF.data(), sizeof(float) * r.P, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW, r.wtF.data(), sizeof(float) * r.P, cudaMemcpyHostToDevice));
    EXPECT(fcuda_v41_prefill_routed_layer_grouped(slot, gen - 1, fmt, dX, dR, dW, r.off.data(), U, H, I, 64, LIMIT, dO) != 0,
           "grouped: stale generation refused");
    EXPECT(fcuda_v41_prefill_routed_layer_grouped(slot, gen, fmt, dX, dR, dW, r.off.data(), U, H, I, 64, LIMIT, dO) == 0,
           "grouped: T=64 layer runs");
    // fp16 range guard: one X element above 60000 trips it (rc 5); restoring the input clears it.
    const float saved = X2[0];
    const float big = 70000.0f;
    CK(cudaMemcpy(dX, &big, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    EXPECT(fcuda_v41_prefill_routed_layer_grouped(slot, gen, fmt, dX, dR, dW, r.off.data(), U, H, I, 64, LIMIT, dO) == 5,
           "grouped: fp16 range guard trips on |x| > 60000");
    CK(cudaMemcpy(dX, &saved, sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    EXPECT(fcuda_v41_prefill_routed_layer_grouped(slot, gen, fmt, dX, dR, dW, r.off.data(), U, H, I, 64, LIMIT, dO) == 0,
           "grouped: guard clears after in-range input");
    CK(cudaFree(dR)); CK(cudaFree(dW)); CK(cudaFree(dO));
  }

  EXPECT(fcuda_v41_stage_release(slot, gen) == 0, "stage release");
  std::vector<int> refuse_off(U + 1, 0);
  EXPECT(fcuda_v41_prefill_routed_layer_grouped(slot, gen, fmt, dX, dRow, dWt, refuse_off.data(), U, H, I, 64, LIMIT, dOutGrp) != 0,
         "grouped: released ticket refused");
  cudaFree(dX); cudaFree(dRow); cudaFree(dWt); cudaFree(dOutRef); cudaFree(dOutGrp);
  if (g_fail) {
    printf("v41_prefill_routed_grouped_witness FAIL fail=%d\n", g_fail);
    return 1;
  }
  printf("v41_prefill_routed_grouped_witness PASS fail=0\n");
  return 0;
}
