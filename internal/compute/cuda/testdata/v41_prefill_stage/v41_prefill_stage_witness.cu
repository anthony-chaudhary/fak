// v41_prefill_stage_witness.cu - witness for cuda/v41_prefill_stage.cuh (ticket
// ds41-prefill-gemm-20261202, step 3: staged upload of host-resident routed experts).
//
// Build against the canonical TU object (compiled from cuda_kernels.cu for the same arch):
//   nvcc -O2 -arch=sm_120 v41_prefill_stage_witness.cu cuda_kernels.o -lcublas -o v41_prefill_stage_witness
// Run on a device. Exit 0 only if every state-machine refusal holds and every staged GEMM is
// bit-identical to the unstaged fcuda_v41_prefill_gemm_panel over the same raw bytes.
//
// Scenarios: two-slot busy refusal; idempotent compute wait; bounds refusal on an out-of-blob
// offset; release then round-robin reuse of slot 0 for layer 2 while layer 1 is in flight; device
// timing and counters after the flush.

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

extern "C" int fcuda_init(char *name, int namelen, int *sm, size_t *total_mem);
extern "C" int fcuda_v41_prefill_gemm_panel(int fmt, const unsigned char *dW, const float *dX, float *dY,
                                            int out, int in, int P);
extern "C" int fcuda_v41_stage_reserve(size_t slot_bytes, size_t fp16_bytes);
extern "C" int fcuda_v41_stage_upload(const void *h, size_t n, int *slot, unsigned long long *gen);
extern "C" int fcuda_v41_stage_compute_wait(int slot, unsigned long long gen);
extern "C" int fcuda_v41_stage_release(int slot, unsigned long long gen);
extern "C" void fcuda_v41_stage_flush_timing(void);
extern "C" void fcuda_v41_stage_counters(unsigned long long *uploads, unsigned long long *bytes, double *device_ms);
extern "C" int fcuda_v41_prefill_gemm_panel_staged(int slot, unsigned long long gen, size_t off, int fmt,
                                                   const float *dX, float *dY, int out, int in, int P);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static int g_fail = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL %s (line %d)\n", msg, __LINE__); g_fail++; } } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint8_t rnd8(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint8_t)rs; }
static const uint16_t kD[4] = {0x2c00, 0x3000, 0x3400, 0x3800};  // finite f16 super-scales

static size_t bytes_per_super(int fmt) { return fmt == 0 ? 66 : fmt == 1 ? 74 : 56; }
static size_t raw_bytes(int fmt, int out, int in) { return (size_t)out * (in / 256) * bytes_per_super(fmt); }

static std::vector<uint8_t> make_raw(int fmt, int out, int in, uint64_t seed) {
  rs = seed;
  std::vector<uint8_t> v(raw_bytes(fmt, out, in));
  for (auto &b : v) b = rnd8();
  const size_t bps = bytes_per_super(fmt);
  const size_t nsb = v.size() / bps;
  for (size_t sb = 0; sb < nsb; sb++) {
    const uint16_t d = kD[sb & 3];
    v[sb * bps + 0] = (uint8_t)d;
    v[sb * bps + 1] = (uint8_t)(d >> 8);
  }
  return v;
}

static std::vector<float> make_x(int P, int in, uint64_t seed) {
  rs = seed;
  std::vector<float> x((size_t)P * in);
  for (auto &f : x) f = ((float)rnd8() / 255.f) * 2.f - 1.f;
  return x;
}

// Returns the number of bit-different elements between device got and device ref.
static size_t diff_bits(const float *got, const float *ref, size_t n) {
  std::vector<float> h1(n), h2(n);
  CK(cudaMemcpy(h1.data(), got, n * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(h2.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost));
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) {
    uint32_t a, b;
    memcpy(&a, &h1[i], 4);
    memcpy(&b, &h2[i], 4);
    if (a != b) bad++;
  }
  return bad;
}

int main() {
  char name[64] = {0};
  int sm = 0;
  size_t total = 0;
  if (fcuda_init(name, (int)sizeof name, &sm, &total) != 0) { fprintf(stderr, "no device\n"); return 2; }
  printf("device %s sm_%d\n", name, sm);

  const int OUT1 = 64, OUT2 = 32, IN = 512, P = 5;
  const int FMT1 = 1 /* IQ2_XS gate-like */, FMT2 = 0 /* IQ2_XXS down-like */;
  const size_t raw1 = raw_bytes(FMT1, OUT1, IN), raw2 = raw_bytes(FMT2, OUT2, IN);
  const size_t blob = raw1 + raw2;
  const size_t fp16 = (size_t)(OUT1 > OUT2 ? OUT1 : OUT2) * IN * 2;

  // Three layers: distinct raw bytes per layer; one shared activation panel.
  std::vector<uint8_t> host[3];
  for (int l = 0; l < 3; l++) {
    host[l] = make_raw(FMT1, OUT1, IN, 0x1000 + l);
    std::vector<uint8_t> d = make_raw(FMT2, OUT2, IN, 0x2000 + l);
    host[l].insert(host[l].end(), d.begin(), d.end());
  }
  std::vector<float> x = make_x(P, IN, 0x3000);
  float *dX = nullptr;
  float *dRef[3][2], *dGot[3][2];
  CK(cudaMalloc(&dX, x.size() * sizeof(float)));
  CK(cudaMemcpy(dX, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
  for (int l = 0; l < 3; l++) {
    for (int k = 0; k < 2; k++) {
      const size_t n = (size_t)P * (k == 0 ? OUT1 : OUT2);
      CK(cudaMalloc(&dGot[l][k], n * sizeof(float)));
      CK(cudaMalloc(&dRef[l][k], n * sizeof(float)));
    }
  }

  // Unstaged reference: copy the raw bytes to a plain device buffer and run the panel directly.
  for (int l = 0; l < 3; l++) {
    unsigned char *dW = nullptr;
    CK(cudaMalloc(&dW, blob));
    CK(cudaMemcpy(dW, host[l].data(), blob, cudaMemcpyHostToDevice));
    EXPECT(fcuda_v41_prefill_gemm_panel(FMT1, dW, dX, dRef[l][0], OUT1, IN, P) == 0, "reference gate panel");
    EXPECT(fcuda_v41_prefill_gemm_panel(FMT2, dW + raw1, dX, dRef[l][1], OUT2, IN, P) == 0, "reference down panel");
    CK(cudaDeviceSynchronize());
    CK(cudaFree(dW));
  }

  // All-or-nothing reserve: an unallocatable fp16 scratch fails after the slots were attempted, rolls
  // back, and a retry with a sane request succeeds (a partial reserve used to make the retry a no-op).
  EXPECT(fcuda_v41_stage_reserve(blob, (size_t)1 << 40) != 0, "reserve with unallocatable fp16 scratch fails");
  {
    int sr = -9;
    unsigned long long gr = 99;
    EXPECT(fcuda_v41_stage_upload(host[0].data(), blob, &sr, &gr) == 1 && sr == -1 && gr == 0,
           "upload refused after a rolled-back reserve");
  }
  EXPECT(fcuda_v41_stage_reserve(blob, fp16) == 0, "reserve retry after rollback succeeds");
  EXPECT(fcuda_v41_stage_reserve(blob, fp16) == 0, "reserve is idempotent for a fitting request");
  EXPECT(fcuda_v41_stage_reserve(blob * 4, fp16) == 1, "reserve refuses a larger request");

  // Refusal: a blob larger than the slot is never enqueued.
  std::vector<uint8_t> big(blob + 1, 0);
  int s = -9;
  unsigned long long gbig = 0;
  EXPECT(fcuda_v41_stage_upload(big.data(), big.size(), &s, &gbig) == 1 && s == -1, "upload refuses oversize blob");

  // Two-slot ring: layer 0 and layer 1 both in flight; a third upload finds no FREE slot.
  int s0 = -1, s1 = -1, s2 = -1;
  unsigned long long g0 = 0, g1 = 0, g2 = 0;
  EXPECT(fcuda_v41_stage_upload(host[0].data(), blob, &s0, &g0) == 0 && s0 == 0 && g0 == 1, "upload layer 0 into slot 0");
  EXPECT(fcuda_v41_stage_upload(host[1].data(), blob, &s1, &g1) == 0 && s1 == 1 && g1 == 1, "prefetch layer 1 into slot 1");
  EXPECT(fcuda_v41_stage_upload(host[2].data(), blob, &s2, &g2) == 1 && s2 == -1, "third upload refused while both slots busy");

  EXPECT(fcuda_v41_stage_compute_wait(5, g0) == 1, "compute wait refuses bad slot index");
  EXPECT(fcuda_v41_stage_compute_wait(s0, g0 + 7) == 1, "compute wait refuses a wrong generation");
  EXPECT(fcuda_v41_stage_compute_wait(s0, g0) == 0, "compute wait layer 0");
  EXPECT(fcuda_v41_stage_compute_wait(s0, g0) == 0, "compute wait is idempotent while IN_USE");

  // Bounds: an offset whose projection runs past the uploaded blob is refused, nothing launched.
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s0, g0, raw1 + 1, FMT2, dX, dGot[0][1], OUT2, IN, P) == 1,
         "staged panel refuses out-of-blob projection");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s0, g0 + 7, 0, FMT1, dX, dGot[0][0], OUT1, IN, P) == 1,
         "staged panel refuses a wrong generation");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s0, g0, 0, FMT1, dX, dGot[0][0], OUT1, IN, P) == 0, "staged gate layer 0");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s0, g0, raw1, FMT2, dX, dGot[0][1], OUT2, IN, P) == 0, "staged down layer 0");
  EXPECT(fcuda_v41_stage_release(s0, g0) == 0, "release layer 0");
  EXPECT(fcuda_v41_stage_release(s0, g0) == 1, "second release of a FREE slot refused");
  EXPECT(fcuda_v41_stage_compute_wait(s0, g0) == 1, "stale ticket refused after release");

  // Round-robin: slot 0 is FREE, so layer 2 lands there while layer 1 is still in flight.
  EXPECT(fcuda_v41_stage_upload(host[2].data(), blob, &s2, &g2) == 0 && s2 == 0 && g2 == 2, "reuse slot 0 for layer 2");
  EXPECT(fcuda_v41_stage_compute_wait(s0, g0) == 1, "old generation refused against the re-uploaded slot");
  EXPECT(fcuda_v41_stage_release(s0, g0) == 1, "old generation cannot release the re-uploaded slot");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s0, g0, 0, FMT1, dX, dGot[0][0], OUT1, IN, P) == 1,
         "old generation cannot read the re-uploaded slot");
  EXPECT(fcuda_v41_stage_compute_wait(s1, g1) == 0, "compute wait layer 1");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s1, g1, 0, FMT1, dX, dGot[1][0], OUT1, IN, P) == 0, "staged gate layer 1");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s1, g1, raw1, FMT2, dX, dGot[1][1], OUT2, IN, P) == 0, "staged down layer 1");
  EXPECT(fcuda_v41_stage_release(s1, g1) == 0, "release layer 1");
  EXPECT(fcuda_v41_stage_compute_wait(s2, g2) == 0, "compute wait layer 2");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s2, g2, 0, FMT1, dX, dGot[2][0], OUT1, IN, P) == 0, "staged gate layer 2");
  EXPECT(fcuda_v41_prefill_gemm_panel_staged(s2, g2, raw1, FMT2, dX, dGot[2][1], OUT2, IN, P) == 0, "staged down layer 2");
  EXPECT(fcuda_v41_stage_release(s2, g2) == 0, "release layer 2");

  CK(cudaDeviceSynchronize());
  fcuda_v41_stage_flush_timing();
  unsigned long long uploads = 0, bytes = 0;
  double device_ms = -1.0;
  fcuda_v41_stage_counters(&uploads, &bytes, &device_ms);
  // Three accepted uploads (layer 0, 1, 2). The oversize, busy-slot and rolled-back-reserve attempts count nothing.
  EXPECT(uploads == 3 && bytes == 3 * (unsigned long long)blob, "counters: 3 accepted uploads, bytes = 3 blobs");
  EXPECT(device_ms >= 0.0, "device timing flushed");
  printf("counters uploads=%llu bytes=%llu device_ms=%.3f\n", uploads, bytes, device_ms);

  // Every staged projection, every layer, must equal the unstaged reference bit for bit.
  size_t bad_total = 0;
  for (int l = 0; l < 3; l++) {
    for (int k = 0; k < 2; k++) {
      const size_t n = (size_t)P * (k == 0 ? OUT1 : OUT2);
      const size_t bad = diff_bits(dGot[l][k], dRef[l][k], n);
      printf("layer %d proj %d staged vs unstaged bit-different: %zu\n", l, k, bad);
      bad_total += bad;
    }
  }
  EXPECT(bad_total == 0, "staged output bit-identical to unstaged reference");

  if (g_fail) {
    fprintf(stderr, "v41_prefill_stage_witness FAIL fail=%d\n", g_fail);
    return 1;
  }
  printf("v41_prefill_stage_witness PASS fail=0\n");
  return 0;
}
