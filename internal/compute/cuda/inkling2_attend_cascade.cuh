// inkling2_attend_cascade.cuh: zero-copy shared-prefix + private-suffix online-softmax cascade attention.
#ifndef INK2_CASCADE_BQ
#define INK2_CASCADE_BQ 16
#endif
#define INK2_CASCADE_TILE_P 16
#define INK2_CASCADE_WARPS 8
#define INK2_CASCADE_SPLITS 16

template <class T>
__global__ void k_ink2_qkv_post_suffix(float *q, float *r, const float *k, const float *v, const float *qclip,
                                       const float *rclip, T *sufKC, T *sufVC, const float *meta, int heads,
                                       int kvHeads, int headDim, int relLen, float qkClip, float relClip, float eps,
                                       int global, float alpha, float floorTok, int prefLen, int sufCap,
                                       Ink2KVConv cv0, Ink2Seq sq) {
  ink2_pdl_enter();
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int seq = blockIdx.y;
  q = ink2_row(q, sq.q, seq);
  r = ink2_row(r, sq.r, seq);
  k = ink2_row(k, sq.k, seq);
  v = ink2_row(v, sq.v, seq);
  sufKC = ink2_row(sufKC, sq.kc, seq);
  sufVC = ink2_row(sufVC, sq.vc, seq);
  meta = ink2_row(meta, sq.meta, seq);
  Ink2KVConv cv = cv0;
  cv.dyn[0] = ink2_row(cv.dyn[0], sq.kdyn, seq);
  cv.dyn[1] = ink2_row(cv.dyn[1], sq.vdyn, seq);
  cv.hist[0] = ink2_row(cv.hist[0], sq.hist, seq);
  cv.hist[1] = ink2_row(cv.hist[1], sq.hist, seq);
  const int pos = ink2_pos(meta);
  if (b < heads) {
    float *qh = q + (size_t)b * headDim;
    float *rh = r + (size_t)b * relLen;
    ink2_clip_warp(qh, qclip + (size_t)b * headDim, qkClip, headDim);
    ink2_clip_warp(rh, rclip + (size_t)b * relLen, relClip, relLen);
    if (global) {
      const float tau = (float)(1.0 + (double)alpha * log(fmax(1.0, (double)(pos + 1) / (double)floorTok)));
      __syncwarp();
      for (int i = lane; i < headDim; i += 32) qh[i] = __fmul_rn(qh[i], tau);
      for (int i = lane; i < relLen; i += 32) rh[i] = __fmul_rn(rh[i], tau);
    }
    return;
  }
  if (pos < prefLen) return;
  const int idx = (pos - prefLen) % sufCap;
  const int kvDim = kvHeads * headDim;
  if (b < heads + kvHeads) {
    const int h = b - heads;
    ink2_put_k(sufKC + (size_t)idx * kvDim + (size_t)h * headDim, k, cv, h, headDim, kvHeads, qkClip);
    return;
  }
  const int h = b - heads - kvHeads;
  ink2_put_v(sufVC + (size_t)idx * kvDim + (size_t)h * headDim, v, cv, h, headDim, kvHeads, eps);
}

template <class T>
__global__ void __launch_bounds__(INK2_CASCADE_WARPS * 32)
    k_ink2_attend_cascade_split(const float *q, const float *r, const float *sinks, const float *relBias,
                                const T *prefKC, const T *prefVC, const T *sufKC, const T *sufVC, float *partOut,
                                float *partML, const float *meta, int heads, int kvHeads, int headDim, int relLen,
                                int extent, int window, int prefLen, int prefCap, int sufCap, float scale,
                                Ink2Seq sq, int C, int nSplits) {
  ink2_pdl_enter();
  const int h = blockIdx.x;
  const int qBase = blockIdx.y * INK2_CASCADE_BQ;
  const int sp = blockIdx.z;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int kvh = h / (heads / kvHeads);
  const int kvDim = kvHeads * headDim;
  const int regDims = (headDim + 31) >> 5;
  const int regRel = (relLen + 31) >> 5;

  const int seq0 = qBase + warp;
  const int seq1 = qBase + warp + INK2_CASCADE_WARPS;
  const bool act0 = seq0 < C;
  const bool act1 = seq1 < C;

  float q0[8], q1[8], r0[2], r1[2], acc0[8], acc1[8];
  int pos0 = -1, pos1 = -1;
  int first0 = 0, first1 = 0;
  float sink0 = 0.f, sink1 = 0.f;
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    acc0[u] = 0.f;
    acc1[u] = 0.f;
    const int d = lane + 32 * u;
    q0[u] = (act0 && d < headDim) ? ink2_row(q, sq.q, seq0)[(size_t)h * headDim + d] : 0.f;
    q1[u] = (act1 && d < headDim) ? ink2_row(q, sq.q, seq1)[(size_t)h * headDim + d] : 0.f;
  }
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int i = lane + 32 * u;
    r0[u] = (act0 && i < relLen) ? ink2_row(r, sq.r, seq0)[(size_t)h * relLen + i] : 0.f;
    r1[u] = (act1 && i < relLen) ? ink2_row(r, sq.r, seq1)[(size_t)h * relLen + i] : 0.f;
  }
  if (act0) {
    pos0 = ink2_pos(ink2_row(meta, sq.meta, seq0));
    first0 = (window > 0 && pos0 + 1 > window) ? (pos0 + 1 - window) : 0;
    sink0 = ink2_row(sinks, sq.sinks, seq0)[h];
  }
  if (act1) {
    pos1 = ink2_pos(ink2_row(meta, sq.meta, seq1));
    first1 = (window > 0 && pos1 + 1 > window) ? (pos1 + 1 - window) : 0;
    sink1 = ink2_row(sinks, sq.sinks, seq1)[h];
  }

  double m0 = (sp == 0) ? 0.0 : -1e30;
  double l0 = (sp == 0) ? 1.0 : 0.0;
  double m1 = (sp == 0) ? 0.0 : -1e30;
  double l1 = (sp == 0) ? 1.0 : 0.0;

  __shared__ float sK[INK2_CASCADE_TILE_P][256];
  __shared__ float sV[INK2_CASCADE_TILE_P][256];
  __shared__ int sFMin;
  if (threadIdx.x == 0) sFMin = prefLen;
  __syncthreads();
  if (window > 0 && lane == 0) {
    if (act0 && first0 < prefLen) atomicMin(&sFMin, first0);
    if (act1 && first1 < prefLen) atomicMin(&sFMin, first1);
  }
  __syncthreads();
  const int pBase = (window > 0) ? ((sFMin / INK2_CASCADE_TILE_P) * INK2_CASCADE_TILE_P) : 0;
  const int pRem = max(0, prefLen - pBase);
  const int perSplit = ((pRem + nSplits - 1) / nSplits + INK2_CASCADE_TILE_P - 1) / INK2_CASCADE_TILE_P * INK2_CASCADE_TILE_P;
  const int spStart = pBase + sp * perSplit;
  const int spEnd = min(prefLen, spStart + perSplit);

  for (int p0 = spStart; p0 < spEnd; p0 += INK2_CASCADE_TILE_P) {
    const int nTile = min(INK2_CASCADE_TILE_P, spEnd - p0);
    for (int idx = threadIdx.x; idx < nTile * headDim; idx += blockDim.x) {
      const int tk = idx / headDim;
      const int td = idx % headDim;
      const size_t pSlot = (size_t)((p0 + tk) % prefCap);
      const size_t off = pSlot * kvDim + (size_t)kvh * headDim + td;
      sK[tk][td] = ink2_kv_f(prefKC[off]);
      sV[tk][td] = ink2_kv_f(prefVC[off]);
    }
    __syncthreads();

    for (int k = 0; k < nTile; ++k) {
      const int p = p0 + k;
      float kv[8];
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u < regDims) {
          kv[u] = sK[k][lane + 32 * u];
          d0 = fmaf(q0[u], kv[u], d0);
          d1 = fmaf(q1[u], kv[u], d1);
        }
      }
      const int dist0 = pos0 - p;
      const int dist1 = pos1 - p;
      float rd0 = 0.f, rd1 = 0.f;
      if (act0 && p >= first0 && dist0 >= 0 && dist0 < extent) {
        const float *rb0 = relBias + (size_t)dist0 * relLen;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (u < regRel && lane + 32 * u < relLen) rd0 = fmaf(rb0[lane + 32 * u], r0[u], rd0);
        }
      }
      if (act1 && p >= first1 && dist1 >= 0 && dist1 < extent) {
        const float *rb1 = relBias + (size_t)dist1 * relLen;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          if (u < regRel && lane + 32 * u < relLen) rd1 = fmaf(rb1[lane + 32 * u], r1[u], rd1);
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffff, d0, o);
        d1 += __shfl_xor_sync(0xffffffff, d1, o);
        rd0 += __shfl_xor_sync(0xffffffff, rd0, o);
        rd1 += __shfl_xor_sync(0xffffffff, rd1, o);
      }
      float vv[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        if (u < regDims) vv[u] = sV[k][lane + 32 * u];
      }
      if (act0 && p >= first0 && p <= pos0) {
        float bias0 = -sink0;
        if (dist0 < extent) bias0 = __fadd_rn(bias0, rd0);
        const double s0 = (double)__fadd_rn(__fmul_rn(d0, scale), bias0);
        const double mn0 = fmax(m0, s0);
        const float a0 = (float)exp(m0 - mn0);
        const float b0 = (float)exp(s0 - mn0);
        l0 = l0 * (double)a0 + (double)b0;
        m0 = mn0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (u < regDims) acc0[u] = fmaf(b0, vv[u], acc0[u] * a0);
        }
      }
      if (act1 && p >= first1 && p <= pos1) {
        float bias1 = -sink1;
        if (dist1 < extent) bias1 = __fadd_rn(bias1, rd1);
        const double s1 = (double)__fadd_rn(__fmul_rn(d1, scale), bias1);
        const double mn1 = fmax(m1, s1);
        const float a1 = (float)exp(m1 - mn1);
        const float b1 = (float)exp(s1 - mn1);
        l1 = l1 * (double)a1 + (double)b1;
        m1 = mn1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (u < regDims) acc1[u] = fmaf(b1, vv[u], acc1[u] * a1);
        }
      }
    }
    __syncthreads();
  }

  if (sp == nSplits - 1) {
    if (act0 && pos0 >= prefLen) {
      const T *sk0 = ink2_row(sufKC, sq.kc, seq0);
      const T *sv0 = ink2_row(sufVC, sq.vc, seq0);
      const int sStart0 = max(prefLen, first0);
      for (int p = sStart0; p <= pos0; ++p) {
        const size_t slotIdx = (size_t)((p - prefLen) % sufCap);
        const T *kr = sk0 + slotIdx * kvDim + (size_t)kvh * headDim;
        const T *vr = sv0 + slotIdx * kvDim + (size_t)kvh * headDim;
        float d0 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < regDims && d < headDim) d0 = fmaf(q0[u], ink2_kv_f(kr[d]), d0);
        }
        const int dist0 = pos0 - p;
        float rd0 = 0.f;
        if (dist0 < extent) {
          const float *rb0 = relBias + (size_t)dist0 * relLen;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            if (u < regRel && lane + 32 * u < relLen) rd0 = fmaf(rb0[lane + 32 * u], r0[u], rd0);
          }
        }
        for (int o = 16; o > 0; o >>= 1) {
          d0 += __shfl_xor_sync(0xffffffff, d0, o);
          rd0 += __shfl_xor_sync(0xffffffff, rd0, o);
        }
        float bias0 = -sink0;
        if (dist0 < extent) bias0 = __fadd_rn(bias0, rd0);
        const double s0 = (double)__fadd_rn(__fmul_rn(d0, scale), bias0);
        const double mn0 = fmax(m0, s0);
        const float a0 = (float)exp(m0 - mn0);
        const float b0 = (float)exp(s0 - mn0);
        l0 = l0 * (double)a0 + (double)b0;
        m0 = mn0;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < regDims && d < headDim) acc0[u] = fmaf(b0, ink2_kv_f(vr[d]), acc0[u] * a0);
        }
      }
    }

    if (act1 && pos1 >= prefLen) {
      const T *sk1 = ink2_row(sufKC, sq.kc, seq1);
      const T *sv1 = ink2_row(sufVC, sq.vc, seq1);
      const int sStart1 = max(prefLen, first1);
      for (int p = sStart1; p <= pos1; ++p) {
        const size_t slotIdx = (size_t)((p - prefLen) % sufCap);
        const T *kr = sk1 + slotIdx * kvDim + (size_t)kvh * headDim;
        const T *vr = sv1 + slotIdx * kvDim + (size_t)kvh * headDim;
        float d1 = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < regDims && d < headDim) d1 = fmaf(q1[u], ink2_kv_f(kr[d]), d1);
        }
        const int dist1 = pos1 - p;
        float rd1 = 0.f;
        if (dist1 < extent) {
          const float *rb1 = relBias + (size_t)dist1 * relLen;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            if (u < regRel && lane + 32 * u < relLen) rd1 = fmaf(rb1[lane + 32 * u], r1[u], rd1);
          }
        }
        for (int o = 16; o > 0; o >>= 1) {
          d1 += __shfl_xor_sync(0xffffffff, d1, o);
          rd1 += __shfl_xor_sync(0xffffffff, rd1, o);
        }
        float bias1 = -sink1;
        if (dist1 < extent) bias1 = __fadd_rn(bias1, rd1);
        const double s1 = (double)__fadd_rn(__fmul_rn(d1, scale), bias1);
        const double mn1 = fmax(m1, s1);
        const float a1 = (float)exp(m1 - mn1);
        const float b1 = (float)exp(s1 - mn1);
        l1 = l1 * (double)a1 + (double)b1;
        m1 = mn1;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + 32 * u;
          if (u < regDims && d < headDim) acc1[u] = fmaf(b1, ink2_kv_f(vr[d]), acc1[u] * a1);
        }
      }
    }
  }

  if (act0) {
    const size_t base0 = ((size_t)seq0 * heads + h) * nSplits + sp;
    float *po0 = partOut + base0 * headDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < regDims && d < headDim) po0[d] = acc0[u];
    }
    if (lane == 0) {
      partML[base0 * 2 + 0] = (float)m0;
      partML[base0 * 2 + 1] = (float)l0;
    }
  }
  if (act1) {
    const size_t base1 = ((size_t)seq1 * heads + h) * nSplits + sp;
    float *po1 = partOut + base1 * headDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + 32 * u;
      if (u < regDims && d < headDim) po1[d] = acc1[u];
    }
    if (lane == 0) {
      partML[base1 * 2 + 0] = (float)m1;
      partML[base1 * 2 + 1] = (float)l1;
    }
  }
}

__global__ void k_ink2_attend_cascade_reduce(const float *partOut, const float *partML, float *out, int heads,
                                             int headDim, int nSplits, long long outStride, int C) {
  ink2_pdl_enter();
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int d = threadIdx.x;
  if (seq >= C || d >= headDim) return;
  const size_t base = ((size_t)seq * heads + h) * nSplits;
  float m = -1e30f;
  for (int sp = 0; sp < nSplits; ++sp) {
    const float l = partML[(base + sp) * 2 + 1];
    if (l > 0.f) m = fmaxf(m, partML[(base + sp) * 2 + 0]);
  }
  float lsum = 0.f;
  float acc = 0.f;
  for (int sp = 0; sp < nSplits; ++sp) {
    const float l = partML[(base + sp) * 2 + 1];
    if (l > 0.f) {
      const float ms = partML[(base + sp) * 2 + 0];
      const float w = __expf(ms - m);
      lsum += l * w;
      acc = fmaf(w, partOut[(base + sp) * headDim + d], acc);
    }
  }
  float *o = ink2_row(out, outStride, seq) + (size_t)h * headDim;
  o[d] = acc / lsum;
}
