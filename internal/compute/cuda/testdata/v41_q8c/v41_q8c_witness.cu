// v41_q8c_witness.cu - standalone witness for cuda/v41_q8c_mmid.cuh (ticket ds41-device-q8-contract-20261201).
//
// Build and run on Aegis (RTX 5080, sm_120) via testdata/v41_q8c/run_aegis_witness.sh, which also
// extracts the reference grid tables from the hostiq CPU lane. Compares, bit for bit:
//   1. device q8 quantizer vs a host mirror of hostiq.QuantizeQ8K (scales and quants);
//   2. device row dots (IQ2_XXS, IQ2_XS, IQ1_M) vs hostiq_q8k_rows at DS4.1 shape (hidden 5120);
//   3. device MMID fast path (gate/up+SwiGLU, H quantize, down+weighted sum): H (SwiGLU through the
//      q8c_expf contract, mirrored here by q8c_expf_host), the H quantize, and the down/combine
//      outputs, all bit for bit, vs the host reference built from the device H;
//   4. fast path vs the v1 kernels (fcuda_v41q8c_mmid_ref), bit for bit.
// Then times the MMID layer (1 row and 16 rows, 6 picks): fast, v1 ref, and the per-pick k_iq2xxs_gemv path.
//
// Build: nvcc -O2 -arch=sm_120 -ffp-contract=off (no fast-math), with hostiq.o and ref_tables.inc.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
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

#include "../../iq_gemv.cuh"
#include "../../v41_q8c_mmid.cuh"

extern "C" {
#include "hostiq.h"
}
#include "ref_tables.inc"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint8_t rnd8(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint8_t)rs; }
static float rndf(void) { return ((float)((rnd8() << 8) | rnd8()) / 65535.f) * 2.f - 1.f; }

static const uint16_t kD[4] = {0x2c00, 0x3000, 0x3400, 0x3800};

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static uint16_t get16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }

// Random raw super-blocks with a bounded f16 super-scale per block (finite weights).
static void fill_weights(int fmt, uint8_t *raw, size_t nblocks, int bb) {
  for (size_t i = 0; i < nblocks * (size_t)bb; ++i) raw[i] = rnd8();
  for (size_t b = 0; b < nblocks; ++b) {
    uint8_t *blk = raw + b * bb;
    const uint16_t S = kD[b % 4];
    if (fmt == 2) {
      // iq1m_scale_t: the 4 top nibbles of the scale words spell the f16 super-scale.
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

// Host mirror of hostiq.QuantizeQ8K: scale = -127/maxv (first maximum |v|), RNE, clamp, D = 1/scale.
static void host_quant(const float *x, int nblk, float *D, int8_t *Q) {
  for (int b = 0; b < nblk; ++b) {
    const float *xb = x + (size_t)b * 256;
    int8_t *qb = Q + (size_t)b * 256;
    float amax = 0.f, maxv = 0.f;
    for (int j = 0; j < 256; ++j) {
      float av = xb[j];
      if (av < 0) av = -av;
      if (av > amax) { amax = av; maxv = xb[j]; }
    }
    if (amax == 0.f) { D[b] = 0.f; memset(qb, 0, 256); continue; }
    volatile float iscale = -127.f / maxv;
    for (int j = 0; j < 256; ++j) {
      volatile float p = iscale * xb[j];
      double q = std::nearbyint((double)p);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      qb[j] = (int8_t)q;
    }
    volatile float dv = 1.0f / iscale;
    D[b] = dv;
  }
}

static int bits_eq(float a, float b) { uint32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return x == y; }

// Host mirror of the device q8c_expf contract (cuda/v41_q8c_mmid.cuh), op for op. Built with
// -ffp-contract=off so no multiply-add is fused.
static float q8c_expf_host(float x) {
  const float log2e = 1.44269504f;
  const float ln2hi = 0.693145751953125f;
  const float ln2lo = 1.42860682e-6f;
  if (x != x) return x;
  if (x >= 88.0f) { uint32_t inf = 0x7f800000u; float f; memcpy(&f, &inf, 4); return f; }
  if (x <= -87.0f) return 0.0f;
  const float n = nearbyintf(x * log2e);
  float r = x - n * ln2hi;
  r = r - n * ln2lo;
  float p = 1.98412698e-4f;
  p = p * r + 1.38888889e-3f;
  p = p * r + 8.33333333e-3f;
  p = p * r + 4.16666667e-2f;
  p = p * r + 1.66666667e-1f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int ni = (int)n;
  const int e1 = ni / 2, e2 = ni - e1;
  const uint32_t b1 = (uint32_t)(e1 + 127) << 23, b2 = (uint32_t)(e2 + 127) << 23;
  float s1, s2;
  memcpy(&s1, &b1, 4);
  memcpy(&s2, &b2, 4);
  return (p * s1) * s2;
}

static int ulp_dist(float a, float b) {
  int32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4);
  if (x < 0) x = INT32_MIN - x;
  if (y < 0) y = INT32_MIN - y;
  int64_t d = (int64_t)x - (int64_t)y;
  return (int)(d < 0 ? -d : d);
}

static int bytes_for(int fmt) { return fmt == 0 ? 66 : (fmt == 1 ? 74 : 56); }

static void pack_q8k(const float *D, const int8_t *Q, int nblk, hostiq_q8k *out) {
  for (int b = 0; b < nblk; ++b) {
    out[b].d = D[b];
    memcpy(out[b].qs, Q + (size_t)b * 256, 256);
  }
}

static int g_fail = 0;

static void check_quant(const char *tag, const float *X, int nblk) {
  std::vector<float> D(nblk), Dd(nblk);
  std::vector<int8_t> Q(nblk * 256), Qd(nblk * 256);
  host_quant(X, nblk, D.data(), Q.data());
  float *dX, *dQD; signed char *dQQ;
  CK(cudaMalloc(&dX, nblk * 256 * 4)); CK(cudaMalloc(&dQD, nblk * 4)); CK(cudaMalloc(&dQQ, nblk * 256));
  CK(cudaMemcpy(dX, X, nblk * 256 * 4, cudaMemcpyHostToDevice));
  if (fcuda_v41q8c_quantize(dX, nblk, dQD, dQQ)) { fprintf(stderr, "quantize launch failed\n"); exit(2); }
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(Dd.data(), dQD, nblk * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(Qd.data(), dQQ, nblk * 256, cudaMemcpyDeviceToHost));
  int bad_d = 0, bad_q = 0;
  for (int b = 0; b < nblk; ++b) bad_d += !bits_eq(D[b], Dd[b]);
  for (size_t i = 0; i < Q.size(); ++i) bad_q += (Q[i] != Qd[i]);
  printf("quantize[%s] blocks=%d scale_mismatch=%d quant_mismatch=%d\n", tag, nblk, bad_d, bad_q);
  g_fail += bad_d + bad_q;
  cudaFree(dX); cudaFree(dQD); cudaFree(dQQ);
}

// Row dots vs hostiq_q8k_rows at DS4.1 hidden=5120.
static void check_rowdot(int fmt, int T, int rows, int nb, int avx) {
  const int bb = bytes_for(fmt);
  const size_t wbytes = (size_t)rows * nb * bb;
  std::vector<uint8_t> W(wbytes);
  fill_weights(fmt, W.data(), (size_t)rows * nb, bb);
  const int cols = nb * 256;
  std::vector<float> X((size_t)T * cols);
  for (auto &v : X) v = rndf();
  for (size_t i = 0; i < X.size(); i += 97) X[i] = 0.f;  // exercise zero values
  // Device quantize, then compare against the host quantizer.
  uint8_t *dW; float *dX, *dQD, *dY; signed char *dQQ;
  CK(cudaMalloc(&dW, wbytes)); CK(cudaMalloc(&dX, X.size() * 4));
  CK(cudaMalloc(&dQD, T * nb * 4)); CK(cudaMalloc(&dQQ, T * cols)); CK(cudaMalloc(&dY, (size_t)T * rows * 4));
  CK(cudaMemcpy(dW, W.data(), wbytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX, X.data(), X.size() * 4, cudaMemcpyHostToDevice));
  if (fcuda_v41q8c_quantize(dX, T * nb, dQD, dQQ)) exit(2);
  if (fcuda_v41q8c_rowdot(fmt, dW, nb, rows, T, dQD, dQQ, dY)) exit(2);
  CK(cudaDeviceSynchronize());
  std::vector<float> D((size_t)T * nb), Yd((size_t)T * rows);
  std::vector<int8_t> Q((size_t)T * cols);
  CK(cudaMemcpy(D.data(), dQD, T * nb * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(Q.data(), dQQ, T * cols, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(Yd.data(), dY, (size_t)T * rows * 4, cudaMemcpyDeviceToHost));
  std::vector<hostiq_q8k> hq((size_t)T * nb);
  std::vector<float> Dh((size_t)T * nb);
  std::vector<int8_t> Qh((size_t)T * cols);
  host_quant(X.data(), T * nb, Dh.data(), Qh.data());
  int qmis = 0;
  for (size_t i = 0; i < Qh.size(); ++i) qmis += (Qh[i] != Q[i]);
  for (int b = 0; b < T * nb; ++b) qmis += !bits_eq(Dh[b], D[b]);
  pack_q8k(D.data(), Q.data(), T * nb, hq.data());
  int ymis = 0; float maxerr = 0.f;
  std::vector<float> Yh((size_t)rows);
  for (int t = 0; t < T; ++t) {
    hostiq_q8k_rows(fmt, avx, W.data(), (int64_t)nb * bb, nb, hq.data() + (size_t)t * nb, 0, rows, Yh.data());
    for (int o = 0; o < rows; ++o) {
      ymis += !bits_eq(Yh[o], Yd[(size_t)t * rows + o]);
      float e = fabsf(Yh[o] - Yd[(size_t)t * rows + o]);
      if (e > maxerr) maxerr = e;
    }
  }
  double sabs = 0.0;
  for (float v : Yd) sabs += fabs((double)v);
  printf("rowdot[fmt=%d T=%d rows=%d nb=%d] quant_mismatch=%d y_bit_mismatch=%d max_abs=%g sum_abs_y=%.6g\n",
         fmt, T, rows, nb, qmis, ymis, (double)maxerr, sabs);
  g_fail += qmis + ymis;
  cudaFree(dW); cudaFree(dX); cudaFree(dQD); cudaFree(dQQ); cudaFree(dY);
}

// One MMID layer: gate/up+SwiGLU, H quantize, down+weighted sum.
static void check_mmid(int fmt, int T, int hidden, int ff, int E, int K, int avx) {
  const int bb = bytes_for(fmt), nb = hidden / 256, nbf = ff / 256;
  const size_t gu_stride = (size_t)ff * nb * bb, d_stride = (size_t)hidden * nbf * bb;
  std::vector<uint8_t> Wg(E * gu_stride), Wu(E * gu_stride), Wd(E * d_stride);
  fill_weights(fmt, Wg.data(), (size_t)E * ff * nb, bb);
  fill_weights(fmt, Wu.data(), (size_t)E * ff * nb, bb);
  fill_weights(fmt, Wd.data(), (size_t)E * hidden * nbf, bb);
  std::vector<float> X((size_t)T * hidden), PW((size_t)T * K);
  for (auto &v : X) v = rndf();
  for (auto &v : PW) v = 0.5f * rndf() + 0.5f;
  std::vector<int32_t> ids((size_t)T * K);
  for (auto &e : ids) e = (int32_t)(rnd8() % E);
  if (ids.size() >= 2) { ids[0] = E + 1; ids[1] = -1; }  // out-of-range ids: must not fault, contribute zero
  uint8_t *dWg, *dWu, *dWd; float *dX, *dPW, *dScQD, *dH, *dHQD, *dOut; int *dIds; signed char *dScQQ, *dHQQ;
  CK(cudaMalloc(&dWg, E * gu_stride)); CK(cudaMalloc(&dWu, E * gu_stride)); CK(cudaMalloc(&dWd, E * d_stride));
  CK(cudaMalloc(&dX, X.size() * 4)); CK(cudaMalloc(&dPW, PW.size() * 4)); CK(cudaMalloc(&dIds, ids.size() * 4));
  CK(cudaMalloc(&dScQD, T * nb * 4)); CK(cudaMalloc(&dScQQ, T * hidden));
  CK(cudaMalloc(&dH, (size_t)T * K * ff * 4)); CK(cudaMalloc(&dHQD, (size_t)T * K * nbf * 4));
  CK(cudaMalloc(&dHQQ, (size_t)T * K * ff)); CK(cudaMalloc(&dOut, (size_t)T * hidden * 4));
  CK(cudaMemcpy(dWg, Wg.data(), E * gu_stride, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWu, Wu.data(), E * gu_stride, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dWd, Wd.data(), E * d_stride, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dX, X.data(), X.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPW, PW.data(), PW.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dIds, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
  int rc = fcuda_v41q8c_mmid(fmt, dWg, dWu, dWd, gu_stride, d_stride, hidden, ff, K, T, E, dX, dIds, dPW, 0.f,
                             dScQD, dScQQ, dH, dHQD, dHQQ, dOut);
  CK(cudaDeviceSynchronize());
  if (rc) { fprintf(stderr, "mmid rc=%d\n", rc); exit(2); }
  std::vector<float> H((size_t)T * K * ff), HQD((size_t)T * K * nbf), Out((size_t)T * hidden);
  std::vector<int8_t> HQQ((size_t)T * K * ff);
  CK(cudaMemcpy(H.data(), dH, H.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(HQD.data(), dHQD, HQD.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(HQQ.data(), dHQQ, HQQ.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(Out.data(), dOut, Out.size() * 4, cudaMemcpyDeviceToHost));
  // The v1 reference kernels must agree with the fast path bit for bit.
  int ref_mis = 0;
  {
    float *dHr, *dHQDr, *dOutr; signed char *dHQQr;
    CK(cudaMalloc(&dHr, H.size() * 4)); CK(cudaMalloc(&dHQDr, (size_t)T * K * nbf * 4));
    CK(cudaMalloc(&dHQQr, (size_t)T * K * ff)); CK(cudaMalloc(&dOutr, (size_t)T * hidden * 4));
    int rr = fcuda_v41q8c_mmid_ref(fmt, dWg, dWu, dWd, gu_stride, d_stride, hidden, ff, K, T, E, dX, dIds, dPW, 0.f,
                                   dScQD, dScQQ, dHr, dHQDr, dHQQr, dOutr);
    CK(cudaDeviceSynchronize());
    if (rr) { fprintf(stderr, "mmid_ref rc=%d\n", rr); exit(2); }
    std::vector<float> Hr(H.size()), Outr(Out.size());
    CK(cudaMemcpy(Hr.data(), dHr, H.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(Outr.data(), dOutr, Out.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < H.size(); ++i) ref_mis += !bits_eq(Hr[i], H[i]);
    for (size_t i = 0; i < Out.size(); ++i) ref_mis += !bits_eq(Outr[i], Out[i]);
    cudaFree(dHr); cudaFree(dHQDr); cudaFree(dHQQr); cudaFree(dOutr);
  }

  // Pointer-table path (ds41-q8c-expert-ptrs-20261202). Every expert gets its own allocation, so
  // the tables address non-contiguous residents as the ring holds them. Output must match the
  // fixed-stride path bit for bit.
  int pt_mis = 0;
  {
    std::vector<uint8_t *> pg(E), pu(E), pd(E);
    for (int e = 0; e < E; ++e) {
      CK(cudaMalloc(&pg[e], gu_stride)); CK(cudaMalloc(&pu[e], gu_stride)); CK(cudaMalloc(&pd[e], d_stride));
      CK(cudaMemcpy(pg[e], Wg.data() + (size_t)e * gu_stride, gu_stride, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(pu[e], Wu.data() + (size_t)e * gu_stride, gu_stride, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(pd[e], Wd.data() + (size_t)e * d_stride, d_stride, cudaMemcpyHostToDevice));
    }
    uint8_t **tg, **tu, **td;
    CK(cudaMalloc((void **)&tg, E * sizeof(uint8_t *))); CK(cudaMalloc((void **)&tu, E * sizeof(uint8_t *)));
    CK(cudaMalloc((void **)&td, E * sizeof(uint8_t *)));
    CK(cudaMemcpy(tg, pg.data(), E * sizeof(uint8_t *), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tu, pu.data(), E * sizeof(uint8_t *), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(td, pd.data(), E * sizeof(uint8_t *), cudaMemcpyHostToDevice));
    float *dHp, *dHQDp, *dOutp; signed char *dHQQp;
    CK(cudaMalloc(&dHp, H.size() * 4)); CK(cudaMalloc(&dHQDp, (size_t)T * K * nbf * 4));
    CK(cudaMalloc(&dHQQp, (size_t)T * K * ff)); CK(cudaMalloc(&dOutp, (size_t)T * hidden * 4));
    int rp = fcuda_v41q8c_mmid_pt(fmt, tg, tu, td, hidden, ff, K, T, E, dX, dIds, dPW, 0.f,
                                  dScQD, dScQQ, dHp, dHQDp, dHQQp, dOutp);
    CK(cudaDeviceSynchronize());
    if (rp) { fprintf(stderr, "mmid_pt rc=%d\n", rp); exit(2); }
    std::vector<float> Hp(H.size()), Outp(Out.size());
    CK(cudaMemcpy(Hp.data(), dHp, H.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(Outp.data(), dOutp, Out.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < H.size(); ++i) pt_mis += !bits_eq(Hp[i], H[i]);
    for (size_t i = 0; i < Out.size(); ++i) pt_mis += !bits_eq(Outp[i], Out[i]);
    for (int e = 0; e < E; ++e) { cudaFree(pg[e]); cudaFree(pu[e]); cudaFree(pd[e]); }
    cudaFree(tg); cudaFree(tu); cudaFree(td);
    cudaFree(dHp); cudaFree(dHQDp); cudaFree(dHQQp); cudaFree(dOutp);
  }

  // Host: q8 of X per token, gate/up dots, SwiGLU (host expf, ULP reported only).
  std::vector<float> Dx((size_t)T * nb); std::vector<int8_t> Qx((size_t)T * hidden);
  host_quant(X.data(), T * nb, Dx.data(), Qx.data());
  std::vector<hostiq_q8k> hx((size_t)T * nb);
  pack_q8k(Dx.data(), Qx.data(), T * nb, hx.data());
  std::vector<float> Href(H.size());
  std::vector<float> g(ff), u(ff);
  int h_mis = 0;
  for (int t = 0; t < T; ++t)
    for (int k = 0; k < K; ++k) {
      const int tk = t * K + k, e = ids[tk];
      if (e < 0 || e >= E) continue;  // out-of-range router id: zero contribution, as on device
      hostiq_q8k_rows(fmt, avx, Wg.data() + e * gu_stride, (int64_t)nb * bb, nb, hx.data() + (size_t)t * nb, 0, ff, g.data());
      hostiq_q8k_rows(fmt, avx, Wu.data() + e * gu_stride, (int64_t)nb * bb, nb, hx.data() + (size_t)t * nb, 0, ff, u.data());
      for (int o = 0; o < ff; ++o) {
        const float ge = g[o];
        const float den = 1.f + q8c_expf_host(-ge);
        const float sg = ge / den;
        Href[(size_t)tk * ff + o] = sg * u[o];
        h_mis += !bits_eq(Href[(size_t)tk * ff + o], H[(size_t)tk * ff + o]);
      }
    }
  // H quantize: device vs host quantizer applied to the device H.
  std::vector<float> HD((size_t)T * K * nbf); std::vector<int8_t> HQh((size_t)T * K * ff);
  host_quant(H.data(), T * K * nbf, HD.data(), HQh.data());
  int hq_mis = 0;
  for (size_t i = 0; i < HQh.size(); ++i) hq_mis += (HQh[i] != HQQ[i]);
  for (size_t i = 0; i < HD.size(); ++i) hq_mis += !bits_eq(HD[i], HQD[i]);
  std::vector<hostiq_q8k> hh((size_t)T * K * nbf);
  pack_q8k(HD.data(), HQh.data(), T * K * nbf, hh.data());
  // Down rows for each pick over the device-quantized H, then the k-ordered weighted sum.
  int out_mis = 0; float maxerr = 0.f;
  std::vector<float> dn(hidden);
  for (int t = 0; t < T; ++t) {
    std::vector<float> acc(hidden, 0.f);
    for (int k = 0; k < K; ++k) {
      const int tk = t * K + k, e = ids[tk];
      if (e < 0 || e >= E) continue;  // out-of-range router id: zero contribution, as on device
      hostiq_q8k_rows(fmt, avx, Wd.data() + e * d_stride, (int64_t)nbf * bb, nbf, hh.data() + (size_t)tk * nbf, 0, hidden, dn.data());
      for (int o = 0; o < hidden; ++o) {
        volatile float prod = PW[tk] * dn[o];
        acc[o] = acc[o] + prod;
      }
    }
    for (int o = 0; o < hidden; ++o) {
      out_mis += !bits_eq(acc[o], Out[(size_t)t * hidden + o]);
      float er = fabsf(acc[o] - Out[(size_t)t * hidden + o]);
      if (er > maxerr) maxerr = er;
    }
  }
  double oabs = 0.0, habs = 0.0;
  for (float v : Out) oabs += fabs((double)v);
  for (float v : H) habs += fabs((double)v);
  printf("mmid[fmt=%d T=%d K=%d hidden=%d ff=%d E=%d] h_swiglu_bit_mismatch=%d h_quant_mismatch=%d out_bit_mismatch=%d fast_vs_ref_mismatch=%d ptr_vs_stride_mismatch=%d out_max_abs=%g sum_abs_H=%.6g sum_abs_out=%.6g\n",
         fmt, T, K, hidden, ff, E, h_mis, hq_mis, out_mis, ref_mis, pt_mis, (double)maxerr, habs, oabs);
  g_fail += h_mis + hq_mis + out_mis + ref_mis + pt_mis;
  cudaFree(dWg); cudaFree(dWu); cudaFree(dWd); cudaFree(dX); cudaFree(dPW); cudaFree(dIds);
  cudaFree(dScQD); cudaFree(dScQQ); cudaFree(dH); cudaFree(dHQD); cudaFree(dHQQ); cudaFree(dOut);
}

// Per-layer timing with cudaEvents: fused MMID (one call) vs the per-pick k_iq2xxs_gemv path.
static float time_ms(void (*fn)(void *), void *ctx, int iters) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  for (int i = 0; i < 20; ++i) fn(ctx);
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(a));
  for (int i = 0; i < iters; ++i) fn(ctx);
  CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float ms = 0.f; CK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a); cudaEventDestroy(b);
  return ms * 1000.f / iters;  // us per layer
}

struct mmid_ctx { int fmt, T, hidden, ff, K, E; uint8_t *Wg, *Wu, *Wd; size_t gs, ds; float *X, *PW, *QD, *H, *HQD, *Out; int *ids; signed char *QQ, *HQQ; };
static void run_mmid(void *p) {
  mmid_ctx *c = (mmid_ctx *)p;
  fcuda_v41q8c_mmid(c->fmt, c->Wg, c->Wu, c->Wd, c->gs, c->ds, c->hidden, c->ff, c->K, c->T, c->E, c->X, c->ids, c->PW,
                    0.f, c->QD, c->QQ, c->H, c->HQD, c->HQQ, c->Out);
}
static void run_mmid_ref(void *p) {
  mmid_ctx *c = (mmid_ctx *)p;
  fcuda_v41q8c_mmid_ref(c->fmt, c->Wg, c->Wu, c->Wd, c->gs, c->ds, c->hidden, c->ff, c->K, c->T, c->E, c->X, c->ids,
                        c->PW, 0.f, c->QD, c->QQ, c->H, c->HQD, c->HQQ, c->Out);
}

struct base_ctx { uint8_t *Wg, *Wu, *Wd; size_t gs, ds; float *X, *Y; const int32_t *hids; int hidden, ff, K, T; };
static void run_baseline(void *p) {
  // Per-pick path, expert-correct: for every (token, pick) run k_iq2xxs_gemv on the routed expert's
  // gate, up and down matrices (f32 activations, one row per launch, 3*T*K launches).
  base_ctx *c = (base_ctx *)p;
  for (int t = 0; t < c->T; ++t)
    for (int k = 0; k < c->K; ++k) {
      const size_t e = (size_t)(uint32_t)c->hids[t * c->K + k];
      const float *xt = c->X + (size_t)t * c->hidden;
      fcuda_iq2xxs_gemv(c->Wg + e * c->gs, xt, c->Y, c->ff, c->hidden, 1);
      fcuda_iq2xxs_gemv(c->Wu + e * c->gs, xt, c->Y, c->ff, c->hidden, 1);
      fcuda_iq2xxs_gemv(c->Wd + e * c->ds, xt, c->Y, c->hidden, c->ff, 1);
    }
}

static void bench(int T, int hidden, int ff, int E, int K) {
  const int nb = hidden / 256, nbf = ff / 256, bb = 66;
  const size_t gs = (size_t)ff * nb * bb, ds = (size_t)hidden * nbf * bb;
  mmid_ctx m{};
  m.fmt = 0; m.T = T; m.hidden = hidden; m.ff = ff; m.K = K; m.E = E; m.gs = gs; m.ds = ds;
  CK(cudaMalloc(&m.Wg, E * gs)); CK(cudaMalloc(&m.Wu, E * gs)); CK(cudaMalloc(&m.Wd, E * ds));
  CK(cudaMemset(m.Wg, 0x11, E * gs)); CK(cudaMemset(m.Wu, 0x22, E * gs)); CK(cudaMemset(m.Wd, 0x33, E * ds));
  CK(cudaMalloc(&m.X, (size_t)T * hidden * 4)); CK(cudaMalloc(&m.PW, (size_t)T * K * 4));
  CK(cudaMalloc(&m.QD, T * nb * 4)); CK(cudaMalloc(&m.QQ, T * hidden));
  CK(cudaMalloc(&m.H, (size_t)T * K * ff * 4)); CK(cudaMalloc(&m.HQD, (size_t)T * K * nbf * 4));
  CK(cudaMalloc(&m.HQQ, (size_t)T * K * ff)); CK(cudaMalloc(&m.Out, (size_t)T * hidden * 4));
  CK(cudaMalloc(&m.ids, T * K * 4));
  std::vector<int32_t> ids((size_t)T * K);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t)(i % E);
  CK(cudaMemcpy(m.ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(m.X, 0, (size_t)T * hidden * 4)); CK(cudaMemset(m.PW, 0, (size_t)T * K * 4));
  base_ctx b{};
  b.Wg = m.Wg; b.Wu = m.Wu; b.Wd = m.Wd; b.gs = gs; b.ds = ds; b.X = m.X;
  CK(cudaMalloc(&b.Y, (size_t)T * ff * 4 + (size_t)T * hidden * 4));
  b.hids = ids.data();
  b.hidden = hidden; b.ff = ff; b.K = K; b.T = T;
  float us_fused = time_ms(run_mmid, &m, 200);
  float us_ref = time_ms(run_mmid_ref, &m, 200);
  float us_base = time_ms(run_baseline, &b, 200);
  printf("bench[T=%d K=%d hidden=%d ff=%d] fast_mmid_us_per_layer=%.2f v1_ref_mmid_us_per_layer=%.2f per_pick_iq2xxs_gemv_us_per_layer=%.2f (f32 act, 3*K launches)\n",
         T, K, hidden, ff, us_fused, us_ref, us_base);
  cudaFree(m.Wg); cudaFree(m.Wu); cudaFree(m.Wd); cudaFree(m.X); cudaFree(m.PW); cudaFree(m.QD); cudaFree(m.QQ);
  cudaFree(m.H); cudaFree(m.HQD); cudaFree(m.HQQ); cudaFree(m.Out); cudaFree(m.ids); cudaFree(b.Y);
}

int main(void) {
  const int hidden = 5120, ff = 2048, E = 8, K = 6;
  const int nb = hidden / 256;
  hostiq_load_tables(ref_iq2xxs, ref_iq2xs, ref_iq1s, ref_ksigns);
  const int avx = hostiq_have_avx2();
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("device=%s sm_%d%d host_avx2=%d\n", prop.name, prop.major, prop.minor, avx);
  {
    std::vector<float> X((size_t)4 * hidden);
    for (auto &v : X) v = rndf();
    for (size_t i = 0; i < X.size(); i += 211) X[i] = 0.f;  // zero values
    check_quant("random", X.data(), 4 * nb);
    std::vector<float> Z(hidden, 0.f);  // all-zero block
    check_quant("zero", Z.data(), nb);
    std::vector<float> Tie(hidden, 0.25f);  // first-max tie
    Tie[7] = -0.25f;
    check_quant("tie", Tie.data(), nb);
  }
  for (int fmt = 0; fmt < 3; ++fmt) {
    for (int T : {1, 16}) check_rowdot(fmt, T, 512, nb, avx);
    for (int T : {1, 16}) check_mmid(fmt, T, hidden, ff, E, K, avx);
  }
  // Expert pool sized to the free VRAM of a shared Aegis card (~800 MiB beside serving). T=1 uses
  // K distinct experts. T=16 would need 96 distinct sets (~780 MB), so it cycles a 24-set pool
  // (~195 MB, 4x reuse per expert); both the batched layer and the per-pick path stream weights
  // from device memory, but T=16 reuse can hit L2 more than a full distinct set would.
  bench(1, hidden, ff, 1 * K, K);
  bench(16, hidden, ff, 24, K);
  printf("WITNESS_RESULT %s mismatches=%d\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
