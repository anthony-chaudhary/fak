#ifndef INK2_CASCADE_BQ
#define INK2_CASCADE_BQ 16
#endif
#define INK2_CASCADE_TILE_P 8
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
static __device__ __forceinline__ float4 ink2_casc_load_x4(const T *p, int vidx) {
  if constexpr (sizeof(T) == 2) {
    uint2 raw = ((const uint2 *)p)[vidx];
    float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    return ((const float4 *)p)[vidx];
  }
}

static __device__ __forceinline__ float ink2_casc_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

static __device__ __forceinline__ float ink2_casc_rel_dot(
    const float *__restrict__ relBias,
    const float *__restrict__ rRow,
    float r0,
    float r1,
    int lane,
    int relLen,
    int dist) {
  const float *rb = relBias + (size_t)dist * (size_t)relLen;
  float rDot = 0.0f;
  if (relLen <= 32) {
    if (lane < relLen) rDot = rb[lane] * r0;
  } else if (relLen <= 64) {
    rDot = rb[lane] * r0;
    int i1 = lane + 32;
    if (i1 < relLen) rDot = fmaf(rb[i1], r1, rDot);
  } else {
    for (int i = lane; i < relLen; i += 32) {
      rDot = fmaf(rb[i], rRow[i], rDot);
    }
  }
  return ink2_casc_warp_sum(rDot);
}

static __device__ __forceinline__ void ink2_casc_online_f4(
    float s, float4 vv, float &m, float &l, float4 &acc0) {
  if (l == 0.0f) {
    m = s;
    l = 1.0f;
    acc0 = vv;
  } else if (s > m) {
    float a = __expf(m - s);
    m = s;
    l = fmaf(l, a, 1.0f);
    acc0.x = fmaf(acc0.x, a, vv.x);
    acc0.y = fmaf(acc0.y, a, vv.y);
    acc0.z = fmaf(acc0.z, a, vv.z);
    acc0.w = fmaf(acc0.w, a, vv.w);
  } else {
    float b = __expf(s - m);
    l += b;
    acc0.x = fmaf(b, vv.x, acc0.x);
    acc0.y = fmaf(b, vv.y, acc0.y);
    acc0.z = fmaf(b, vv.z, acc0.z);
    acc0.w = fmaf(b, vv.w, acc0.w);
  }
}

static __device__ __forceinline__ void ink2_casc_online_f4x2(
    float s, float4 vv0, float4 vv1, float &m, float &l, float4 &acc0, float4 &acc1) {
  if (l == 0.0f) {
    m = s;
    l = 1.0f;
    acc0 = vv0;
    acc1 = vv1;
  } else if (s > m) {
    float a = __expf(m - s);
    m = s;
    l = fmaf(l, a, 1.0f);
    acc0.x = fmaf(acc0.x, a, vv0.x);
    acc0.y = fmaf(acc0.y, a, vv0.y);
    acc0.z = fmaf(acc0.z, a, vv0.z);
    acc0.w = fmaf(acc0.w, a, vv0.w);
    acc1.x = fmaf(acc1.x, a, vv1.x);
    acc1.y = fmaf(acc1.y, a, vv1.y);
    acc1.z = fmaf(acc1.z, a, vv1.z);
    acc1.w = fmaf(acc1.w, a, vv1.w);
  } else {
    float b = __expf(s - m);
    l += b;
    acc0.x = fmaf(b, vv0.x, acc0.x);
    acc0.y = fmaf(b, vv0.y, acc0.y);
    acc0.z = fmaf(b, vv0.z, acc0.z);
    acc0.w = fmaf(b, vv0.w, acc0.w);
    acc1.x = fmaf(b, vv1.x, acc1.x);
    acc1.y = fmaf(b, vv1.y, acc1.y);
    acc1.z = fmaf(b, vv1.z, acc1.z);
    acc1.w = fmaf(b, vv1.w, acc1.w);
  }
}

static __device__ __forceinline__ void ink2_casc_online_gen(
    float s, const float vv[8], int regDims, float &m, float &l, float acc[8]) {
  if (l == 0.0f) {
    m = s;
    l = 1.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < regDims) acc[u] = vv[u];
    }
  } else if (s > m) {
    float a = __expf(m - s);
    m = s;
    l = fmaf(l, a, 1.0f);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < regDims) acc[u] = fmaf(acc[u], a, vv[u]);
    }
  } else {
    float b = __expf(s - m);
    l += b;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < regDims) acc[u] = fmaf(b, vv[u], acc[u]);
    }
  }
}

template <class T>
static __device__ __forceinline__ void ink2_casc_span_hd128(
    const T *__restrict__ kSrc,
    const T *__restrict__ vSrc,
    const float *__restrict__ relBias,
    const float *__restrict__ rRow,
    float4 q0,
    float r0,
    float r1,
    int lane,
    int kvh,
    int kvDim,
    int relLen,
    int extent,
    int pos,
    float scale,
    float sink,
    bool hasRel,
    int pStart,
    int pEnd,
    int cap,
    int initSlot,
    float &m,
    float &l,
    float4 &acc0) {
  if (pStart >= pEnd || cap <= 0 || !kSrc || !vSrc) return;
  int slot = initSlot;
  size_t kvhOff = (size_t)kvh * 128u;
  for (int p = pStart; p < pEnd; ++p) {
    size_t kvBase = (size_t)slot * (size_t)kvDim + kvhOff;
    float4 kv = ink2_casc_load_x4(kSrc + kvBase, lane);
    float4 vv = ink2_casc_load_x4(vSrc + kvBase, lane);
    float dot = fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)));
    dot = ink2_casc_warp_sum(dot);
    int dist = pos - p;
    float bias = -sink;
    if (hasRel && dist >= 0 && dist < extent) {
      bias = __fadd_rn(bias, ink2_casc_rel_dot(relBias, rRow, r0, r1, lane, relLen, dist));
    }
    float s = __fadd_rn(__fmul_rn(dot, scale), bias);
    ink2_casc_online_f4(s, vv, m, l, acc0);
    if (++slot == cap) slot = 0;
  }
}

template <class T>
static __device__ __forceinline__ void ink2_casc_span_hd256(
    const T *__restrict__ kSrc,
    const T *__restrict__ vSrc,
    const float *__restrict__ relBias,
    const float *__restrict__ rRow,
    float4 q0,
    float4 q1,
    float r0,
    float r1,
    int lane,
    int kvh,
    int kvDim,
    int relLen,
    int extent,
    int pos,
    float scale,
    float sink,
    bool hasRel,
    int pStart,
    int pEnd,
    int cap,
    int initSlot,
    float &m,
    float &l,
    float4 &acc0,
    float4 &acc1) {
  if (pStart >= pEnd || cap <= 0 || !kSrc || !vSrc) return;
  int slot = initSlot;
  size_t kvhOff = (size_t)kvh * 256u;
  for (int p = pStart; p < pEnd; ++p) {
    size_t kvBase = (size_t)slot * (size_t)kvDim + kvhOff;
    const T *kp = kSrc + kvBase;
    const T *vp = vSrc + kvBase;
    float4 kv0 = ink2_casc_load_x4(kp, lane);
    float4 kv1 = ink2_casc_load_x4(kp, lane + 32);
    float4 vv0 = ink2_casc_load_x4(vp, lane);
    float4 vv1 = ink2_casc_load_x4(vp, lane + 32);
    float dot = fmaf(q0.x, kv0.x, fmaf(q0.y, kv0.y, fmaf(q0.z, kv0.z, q0.w * kv0.w)));
    dot = fmaf(q1.x, kv1.x, fmaf(q1.y, kv1.y, fmaf(q1.z, kv1.z, fmaf(q1.w, kv1.w, dot))));
    dot = ink2_casc_warp_sum(dot);
    int dist = pos - p;
    float bias = -sink;
    if (hasRel && dist >= 0 && dist < extent) {
      bias = __fadd_rn(bias, ink2_casc_rel_dot(relBias, rRow, r0, r1, lane, relLen, dist));
    }
    float s = __fadd_rn(__fmul_rn(dot, scale), bias);
    ink2_casc_online_f4x2(s, vv0, vv1, m, l, acc0, acc1);
    if (++slot == cap) slot = 0;
  }
}

template <class T>
static __device__ __forceinline__ void ink2_casc_span_general(
    const T *__restrict__ kSrc,
    const T *__restrict__ vSrc,
    const float *__restrict__ relBias,
    const float *__restrict__ rRow,
    const float qReg[8],
    float r0,
    float r1,
    int lane,
    int kvh,
    int kvDim,
    int headDim,
    int regDims,
    int relLen,
    int extent,
    int pos,
    float scale,
    float sink,
    bool hasRel,
    int pStart,
    int pEnd,
    int cap,
    int initSlot,
    float &m,
    float &l,
    float acc[8]) {
  if (pStart >= pEnd || cap <= 0 || !kSrc || !vSrc) return;
  int slot = initSlot;
  size_t kvhOff = (size_t)kvh * (size_t)headDim;
  for (int p = pStart; p < pEnd; ++p) {
    size_t kvBase = (size_t)slot * (size_t)kvDim + kvhOff;
    float dot = 0.0f;
    float vv[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      int d = lane + (u << 5);
      if (u < regDims && d < headDim) {
        float kv = ink2_kv_f(kSrc[kvBase + (size_t)d]);
        vv[u] = ink2_kv_f(vSrc[kvBase + (size_t)d]);
        dot = fmaf(qReg[u], kv, dot);
      } else {
        vv[u] = 0.0f;
      }
    }
    dot = ink2_casc_warp_sum(dot);
    int dist = pos - p;
    float bias = -sink;
    if (hasRel && dist >= 0 && dist < extent) {
      bias = __fadd_rn(bias, ink2_casc_rel_dot(relBias, rRow, r0, r1, lane, relLen, dist));
    }
    float s = __fadd_rn(__fmul_rn(dot, scale), bias);
    ink2_casc_online_gen(s, vv, regDims, m, l, acc);
    if (++slot == cap) slot = 0;
  }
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
  if (h >= heads || qBase >= C || kvHeads <= 0 || headDim <= 0 || headDim > 256 || prefLen < 0 || nSplits <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = heads / kvHeads;
  int kvh = h / (grp > 0 ? grp : 1);
  if (kvh >= kvHeads) kvh = kvHeads - 1;
  const int kvDim = kvHeads * headDim;
  const int qRem = min(INK2_CASCADE_BQ, C - qBase);

  union Ink2CascadeSmem {
    struct {
      float4 sK4[INK2_CASCADE_TILE_P][64];
      float4 sV4[INK2_CASCADE_TILE_P][64];
    } tile;
    float4 acc4[INK2_CASCADE_WARPS][64];
  };
  __shared__ Ink2CascadeSmem sm;
  __shared__ float sm_m[INK2_CASCADE_WARPS];
  __shared__ float sm_l[INK2_CASCADE_WARPS];
  __shared__ int sFMin;

  constexpr uintptr_t kvAlignMask = (sizeof(T) == 2) ? 7u : 15u;
  const bool alignedVec =
      ((((uintptr_t)q | (uintptr_t)partOut) & 15u) == 0u) && ((sq.q & 3LL) == 0LL) &&
      ((((uintptr_t)prefKC | (uintptr_t)prefVC | (uintptr_t)sufKC | (uintptr_t)sufVC) & kvAlignMask) == 0u) &&
      ((sq.kc & 3LL) == 0LL) && ((sq.vc & 3LL) == 0LL);

  if (qRem <= 4) {
    const int warpsPerSeq = (qRem == 1) ? 8 : (qRem == 2) ? 4 : 2;
    const int seqLocal = warp / warpsPerSeq;
    const int lw = warp - seqLocal * warpsPerSeq;
    const bool activeWarp = (seqLocal < qRem);

    if (activeWarp) {
      const int seq = qBase + seqLocal;
      const float *qRow = ink2_row(q, sq.q, seq) + (size_t)h * (size_t)headDim;
      const float *rRow = (r && relLen > 0) ? (ink2_row(r, sq.r, seq) + (size_t)h * (size_t)relLen) : nullptr;
      const int pos = ink2_pos(ink2_row(meta, sq.meta, seq));
      const int first = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
      const float sink = sinks ? ink2_row(sinks, sq.sinks, seq)[h] : 0.0f;
      const bool hasRel = (relBias != nullptr) && (rRow != nullptr) && (relLen > 0) && (extent > 0);
      const float r0 = (hasRel && lane < relLen) ? rRow[lane] : 0.0f;
      const float r1 = (hasRel && lane + 32 < relLen) ? rRow[lane + 32] : 0.0f;
      const T *seqSufK = ink2_row(sufKC, sq.kc, seq);
      const T *seqSufV = ink2_row(sufVC, sq.vc, seq);

      const int prefEnd = (pos + 1 < prefLen) ? (pos + 1) : prefLen;
      const int prefTot = (prefEnd > first) ? (prefEnd - first) : 0;
      const int spPChunk = (prefTot + nSplits - 1) / nSplits;
      const int spPStart = first + sp * spPChunk;
      const int spPEnd = min(prefEnd, spPStart + spPChunk);
      const int spPrefN = (spPEnd > spPStart) ? (spPEnd - spPStart) : 0;
      const int wPChunk = (spPrefN + warpsPerSeq - 1) / warpsPerSeq;
      const int ps = spPStart + lw * wPChunk;
      const int pe = min(spPEnd, ps + wPChunk);
      const int pSlot = (ps < pe && prefCap > 0) ? (ps % prefCap) : 0;

      const int sufStart = (first > prefLen) ? first : prefLen;
      const int sufTot = (pos + 1 > sufStart) ? (pos + 1 - sufStart) : 0;
      const int spSChunk = (sufTot + nSplits - 1) / nSplits;
      const int spSStart = sufStart + sp * spSChunk;
      const int spSEnd = min(pos + 1, spSStart + spSChunk);
      const int spSufN = (spSEnd > spSStart) ? (spSEnd - spSStart) : 0;
      const int wSChunk = (spSufN + warpsPerSeq - 1) / warpsPerSeq;
      const int ss = spSStart + lw * wSChunk;
      const int se = min(spSEnd, ss + wSChunk);
      const int sSlot = (ss < se && sufCap > 0) ? ((ss - prefLen) % sufCap) : 0;

      float m = (sp == 0 && lw == 0) ? 0.0f : -3.402823466e+38f;
      float l = (sp == 0 && lw == 0) ? 1.0f : 0.0f;

      if (headDim == 128 && alignedVec) {
        float4 q0 = ((const float4 *)qRow)[lane];
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ink2_casc_span_hd128(prefKC, prefVC, relBias, rRow, q0, r0, r1, lane, kvh, kvDim, relLen, extent,
                             pos, scale, sink, hasRel, ps, pe, prefCap, pSlot, m, l, acc0);
        ink2_casc_span_hd128(seqSufK, seqSufV, relBias, rRow, q0, r0, r1, lane, kvh, kvDim, relLen, extent,
                             pos, scale, sink, hasRel, ss, se, sufCap, sSlot, m, l, acc0);
        sm.acc4[warp][lane] = acc0;
      } else if (headDim == 256 && alignedVec) {
        const float4 *q4 = (const float4 *)qRow;
        float4 q0 = q4[lane];
        float4 q1 = q4[lane + 32];
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ink2_casc_span_hd256(prefKC, prefVC, relBias, rRow, q0, q1, r0, r1, lane, kvh, kvDim, relLen, extent,
                             pos, scale, sink, hasRel, ps, pe, prefCap, pSlot, m, l, acc0, acc1);
        ink2_casc_span_hd256(seqSufK, seqSufV, relBias, rRow, q0, q1, r0, r1, lane, kvh, kvDim, relLen, extent,
                             pos, scale, sink, hasRel, ss, se, sufCap, sSlot, m, l, acc0, acc1);
        sm.acc4[warp][lane] = acc0;
        sm.acc4[warp][lane + 32] = acc1;
      } else {
        const int regDims = (headDim + 31) >> 5;
        float qReg[8], acc[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          int d = lane + (u << 5);
          qReg[u] = (u < regDims && d < headDim) ? qRow[d] : 0.0f;
          acc[u] = 0.0f;
        }
        ink2_casc_span_general(prefKC, prefVC, relBias, rRow, qReg, r0, r1, lane, kvh, kvDim, headDim, regDims,
                               relLen, extent, pos, scale, sink, hasRel, ps, pe, prefCap, pSlot, m, l, acc);
        ink2_casc_span_general(seqSufK, seqSufV, relBias, rRow, qReg, r0, r1, lane, kvh, kvDim, headDim, regDims,
                               relLen, extent, pos, scale, sink, hasRel, ss, se, sufCap, sSlot, m, l, acc);
        float *dstAcc = (float *)sm.acc4[warp];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          int d = lane + (u << 5);
          if (u < regDims && d < headDim) dstAcc[d] = acc[u];
        }
      }
      if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
      }
    }

    __syncthreads();

    if (activeWarp) {
      const int seq = qBase + seqLocal;
      const int w0 = seqLocal * warpsPerSeq;
      const int localTid = lw * 32 + lane;
      const int localBdim = warpsPerSeq * 32;
      float g_m = -3.402823466e+38f;
      for (int k = 0; k < warpsPerSeq; ++k) {
        if (sm_l[w0 + k] > 0.0f) g_m = fmaxf(g_m, sm_m[w0 + k]);
      }
      float w_scale[8];
      float g_l = 0.0f;
      for (int k = 0; k < warpsPerSeq; ++k) {
        float lwk = sm_l[w0 + k];
        if (lwk > 0.0f) {
          float ws = __expf(sm_m[w0 + k] - g_m);
          w_scale[k] = ws;
          g_l = fmaf(lwk, ws, g_l);
        } else {
          w_scale[k] = 0.0f;
        }
      }
      const size_t base = ((size_t)seq * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
      float *po = partOut + base * (size_t)headDim;
      for (int d = localTid; d < headDim; d += localBdim) {
        float g_acc = 0.0f;
        for (int k = 0; k < warpsPerSeq; ++k) {
          float ws = w_scale[k];
          if (ws != 0.0f) {
            g_acc = fmaf(ws, ((const float *)sm.acc4[w0 + k])[d], g_acc);
          }
        }
        po[d] = g_acc;
      }
      if (localTid == 0) {
        partML[base * 2 + 0] = g_m;
        partML[base * 2 + 1] = g_l;
      }
    }
    return;
  }

  const int seq0 = qBase + warp;
  const int seq1 = qBase + warp + INK2_CASCADE_WARPS;
  const bool act0 = seq0 < C;
  const bool act1 = seq1 < C;

  const float *qRow0 = act0 ? (ink2_row(q, sq.q, seq0) + (size_t)h * (size_t)headDim) : nullptr;
  const float *qRow1 = act1 ? (ink2_row(q, sq.q, seq1) + (size_t)h * (size_t)headDim) : nullptr;
  const float *rRow0 = (act0 && r && relLen > 0) ? (ink2_row(r, sq.r, seq0) + (size_t)h * (size_t)relLen) : nullptr;
  const float *rRow1 = (act1 && r && relLen > 0) ? (ink2_row(r, sq.r, seq1) + (size_t)h * (size_t)relLen) : nullptr;
  const bool hasRel0 = (relBias != nullptr) && (rRow0 != nullptr) && (relLen > 0) && (extent > 0);
  const bool hasRel1 = (relBias != nullptr) && (rRow1 != nullptr) && (relLen > 0) && (extent > 0);
  const float r0a = (hasRel0 && lane < relLen) ? rRow0[lane] : 0.0f;
  const float r0b = (hasRel0 && lane + 32 < relLen) ? rRow0[lane + 32] : 0.0f;
  const float r1a = (hasRel1 && lane < relLen) ? rRow1[lane] : 0.0f;
  const float r1b = (hasRel1 && lane + 32 < relLen) ? rRow1[lane + 32] : 0.0f;

  int pos0 = -1, pos1 = -1;
  int first0 = 0, first1 = 0;
  float sink0 = 0.0f, sink1 = 0.0f;
  if (act0) {
    pos0 = ink2_pos(ink2_row(meta, sq.meta, seq0));
    first0 = (window > 0 && pos0 + 1 > window) ? (pos0 + 1 - window) : 0;
    sink0 = sinks ? ink2_row(sinks, sq.sinks, seq0)[h] : 0.0f;
  }
  if (act1) {
    pos1 = ink2_pos(ink2_row(meta, sq.meta, seq1));
    first1 = (window > 0 && pos1 + 1 > window) ? (pos1 + 1 - window) : 0;
    sink1 = sinks ? ink2_row(sinks, sq.sinks, seq1)[h] : 0.0f;
  }

  float m0 = (sp == 0) ? 0.0f : -3.402823466e+38f;
  float l0 = (sp == 0) ? 1.0f : 0.0f;
  float m1 = (sp == 0) ? 0.0f : -3.402823466e+38f;
  float l1 = (sp == 0) ? 1.0f : 0.0f;

  if (tid == 0) sFMin = prefLen;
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

  if (headDim == 128 && alignedVec) {
    float4 q0v = act0 ? ((const float4 *)qRow0)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1v = act1 ? ((const float4 *)qRow1)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (prefCap > 0 && prefKC && prefVC) {
      for (int p0 = spStart; p0 < spEnd; p0 += INK2_CASCADE_TILE_P) {
        const int nTile = min(INK2_CASCADE_TILE_P, spEnd - p0);
        for (int idx = tid; idx < nTile * 32; idx += blockDim.x) {
          const int tk = idx >> 5;
          const int td4 = idx & 31;
          const size_t pSlot = (size_t)((p0 + tk) % prefCap);
          const size_t off = pSlot * (size_t)kvDim + (size_t)kvh * 128u;
          sm.tile.sK4[tk][td4] = ink2_casc_load_x4(prefKC + off, td4);
          sm.tile.sV4[tk][td4] = ink2_casc_load_x4(prefVC + off, td4);
        }
        __syncthreads();

        for (int k = 0; k < nTile; ++k) {
          const int p = p0 + k;
          const float4 kv = sm.tile.sK4[k][lane];
          const float4 vv = sm.tile.sV4[k][lane];
          float d0 = fmaf(q0v.x, kv.x, fmaf(q0v.y, kv.y, fmaf(q0v.z, kv.z, q0v.w * kv.w)));
          float d1 = fmaf(q1v.x, kv.x, fmaf(q1v.y, kv.y, fmaf(q1v.z, kv.z, q1v.w * kv.w)));
          d0 = ink2_casc_warp_sum(d0);
          d1 = ink2_casc_warp_sum(d1);

          if (act0 && p >= first0 && p <= pos0) {
            const int dist0 = pos0 - p;
            float bias0 = -sink0;
            if (hasRel0 && dist0 >= 0 && dist0 < extent) {
              bias0 = __fadd_rn(bias0, ink2_casc_rel_dot(relBias, rRow0, r0a, r0b, lane, relLen, dist0));
            }
            const float s0 = __fadd_rn(__fmul_rn(d0, scale), bias0);
            ink2_casc_online_f4(s0, vv, m0, l0, acc0);
          }
          if (act1 && p >= first1 && p <= pos1) {
            const int dist1 = pos1 - p;
            float bias1 = -sink1;
            if (hasRel1 && dist1 >= 0 && dist1 < extent) {
              bias1 = __fadd_rn(bias1, ink2_casc_rel_dot(relBias, rRow1, r1a, r1b, lane, relLen, dist1));
            }
            const float s1 = __fadd_rn(__fmul_rn(d1, scale), bias1);
            ink2_casc_online_f4(s1, vv, m1, l1, acc1);
          }
        }
        __syncthreads();
      }
    }

    if (act0 && pos0 >= prefLen && sufCap > 0) {
      const int sStart0 = max(prefLen, first0);
      const int sTot0 = pos0 + 1 - sStart0;
      const int sChunk0 = (sTot0 + nSplits - 1) / nSplits;
      const int ss0 = sStart0 + sp * sChunk0;
      const int se0 = min(pos0 + 1, ss0 + sChunk0);
      const int sSlot0 = (ss0 < se0) ? ((ss0 - prefLen) % sufCap) : 0;
      ink2_casc_span_hd128(ink2_row(sufKC, sq.kc, seq0), ink2_row(sufVC, sq.vc, seq0),
                           relBias, rRow0, q0v, r0a, r0b, lane, kvh, kvDim, relLen, extent,
                           pos0, scale, sink0, hasRel0, ss0, se0, sufCap, sSlot0, m0, l0, acc0);
    }
    if (act1 && pos1 >= prefLen && sufCap > 0) {
      const int sStart1 = max(prefLen, first1);
      const int sTot1 = pos1 + 1 - sStart1;
      const int sChunk1 = (sTot1 + nSplits - 1) / nSplits;
      const int ss1 = sStart1 + sp * sChunk1;
      const int se1 = min(pos1 + 1, ss1 + sChunk1);
      const int sSlot1 = (ss1 < se1) ? ((ss1 - prefLen) % sufCap) : 0;
      ink2_casc_span_hd128(ink2_row(sufKC, sq.kc, seq1), ink2_row(sufVC, sq.vc, seq1),
                           relBias, rRow1, q1v, r1a, r1b, lane, kvh, kvDim, relLen, extent,
                           pos1, scale, sink1, hasRel1, ss1, se1, sufCap, sSlot1, m1, l1, acc1);
    }

    if (act0) {
      const size_t base0 = ((size_t)seq0 * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
      ((float4 *)(partOut + base0 * 128u))[lane] = acc0;
      if (lane == 0) {
        partML[base0 * 2 + 0] = m0;
        partML[base0 * 2 + 1] = l0;
      }
    }
    if (act1) {
      const size_t base1 = ((size_t)seq1 * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
      ((float4 *)(partOut + base1 * 128u))[lane] = acc1;
      if (lane == 0) {
        partML[base1 * 2 + 0] = m1;
        partML[base1 * 2 + 1] = l1;
      }
    }
    return;
  }

  if (headDim == 256 && alignedVec) {
    float4 q0a = act0 ? ((const float4 *)qRow0)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q0b = act0 ? ((const float4 *)qRow0)[lane + 32] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1a = act1 ? ((const float4 *)qRow1)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 q1b = act1 ? ((const float4 *)qRow1)[lane + 32] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc0a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc0b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (prefCap > 0 && prefKC && prefVC) {
      for (int p0 = spStart; p0 < spEnd; p0 += INK2_CASCADE_TILE_P) {
        const int nTile = min(INK2_CASCADE_TILE_P, spEnd - p0);
        for (int idx = tid; idx < nTile * 64; idx += blockDim.x) {
          const int tk = idx >> 6;
          const int td4 = idx & 63;
          const size_t pSlot = (size_t)((p0 + tk) % prefCap);
          const size_t off = pSlot * (size_t)kvDim + (size_t)kvh * 256u;
          sm.tile.sK4[tk][td4] = ink2_casc_load_x4(prefKC + off, td4);
          sm.tile.sV4[tk][td4] = ink2_casc_load_x4(prefVC + off, td4);
        }
        __syncthreads();

        for (int k = 0; k < nTile; ++k) {
          const int p = p0 + k;
          const float4 kv0 = sm.tile.sK4[k][lane];
          const float4 kv1 = sm.tile.sK4[k][lane + 32];
          const float4 vv0 = sm.tile.sV4[k][lane];
          const float4 vv1 = sm.tile.sV4[k][lane + 32];
          float d0 = fmaf(q0a.x, kv0.x, fmaf(q0a.y, kv0.y, fmaf(q0a.z, kv0.z, q0a.w * kv0.w)));
          d0 = fmaf(q0b.x, kv1.x, fmaf(q0b.y, kv1.y, fmaf(q0b.z, kv1.z, fmaf(q0b.w, kv1.w, d0))));
          float d1 = fmaf(q1a.x, kv0.x, fmaf(q1a.y, kv0.y, fmaf(q1a.z, kv0.z, q1a.w * kv0.w)));
          d1 = fmaf(q1b.x, kv1.x, fmaf(q1b.y, kv1.y, fmaf(q1b.z, kv1.z, fmaf(q1b.w, kv1.w, d1))));
          d0 = ink2_casc_warp_sum(d0);
          d1 = ink2_casc_warp_sum(d1);

          if (act0 && p >= first0 && p <= pos0) {
            const int dist0 = pos0 - p;
            float bias0 = -sink0;
            if (hasRel0 && dist0 >= 0 && dist0 < extent) {
              bias0 = __fadd_rn(bias0, ink2_casc_rel_dot(relBias, rRow0, r0a, r0b, lane, relLen, dist0));
            }
            const float s0 = __fadd_rn(__fmul_rn(d0, scale), bias0);
            ink2_casc_online_f4x2(s0, vv0, vv1, m0, l0, acc0a, acc0b);
          }
          if (act1 && p >= first1 && p <= pos1) {
            const int dist1 = pos1 - p;
            float bias1 = -sink1;
            if (hasRel1 && dist1 >= 0 && dist1 < extent) {
              bias1 = __fadd_rn(bias1, ink2_casc_rel_dot(relBias, rRow1, r1a, r1b, lane, relLen, dist1));
            }
            const float s1 = __fadd_rn(__fmul_rn(d1, scale), bias1);
            ink2_casc_online_f4x2(s1, vv0, vv1, m1, l1, acc1a, acc1b);
          }
        }
        __syncthreads();
      }
    }

    if (act0 && pos0 >= prefLen && sufCap > 0) {
      const int sStart0 = max(prefLen, first0);
      const int sTot0 = pos0 + 1 - sStart0;
      const int sChunk0 = (sTot0 + nSplits - 1) / nSplits;
      const int ss0 = sStart0 + sp * sChunk0;
      const int se0 = min(pos0 + 1, ss0 + sChunk0);
      const int sSlot0 = (ss0 < se0) ? ((ss0 - prefLen) % sufCap) : 0;
      ink2_casc_span_hd256(ink2_row(sufKC, sq.kc, seq0), ink2_row(sufVC, sq.vc, seq0),
                           relBias, rRow0, q0a, q0b, r0a, r0b, lane, kvh, kvDim, relLen, extent,
                           pos0, scale, sink0, hasRel0, ss0, se0, sufCap, sSlot0, m0, l0, acc0a, acc0b);
    }
    if (act1 && pos1 >= prefLen && sufCap > 0) {
      const int sStart1 = max(prefLen, first1);
      const int sTot1 = pos1 + 1 - sStart1;
      const int sChunk1 = (sTot1 + nSplits - 1) / nSplits;
      const int ss1 = sStart1 + sp * sChunk1;
      const int se1 = min(pos1 + 1, ss1 + sChunk1);
      const int sSlot1 = (ss1 < se1) ? ((ss1 - prefLen) % sufCap) : 0;
      ink2_casc_span_hd256(ink2_row(sufKC, sq.kc, seq1), ink2_row(sufVC, sq.vc, seq1),
                           relBias, rRow1, q1a, q1b, r1a, r1b, lane, kvh, kvDim, relLen, extent,
                           pos1, scale, sink1, hasRel1, ss1, se1, sufCap, sSlot1, m1, l1, acc1a, acc1b);
    }

    if (act0) {
      const size_t base0 = ((size_t)seq0 * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
      float4 *po0 = (float4 *)(partOut + base0 * 256u);
      po0[lane] = acc0a;
      po0[lane + 32] = acc0b;
      if (lane == 0) {
        partML[base0 * 2 + 0] = m0;
        partML[base0 * 2 + 1] = l0;
      }
    }
    if (act1) {
      const size_t base1 = ((size_t)seq1 * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
      float4 *po1 = (float4 *)(partOut + base1 * 256u);
      po1[lane] = acc1a;
      po1[lane + 32] = acc1b;
      if (lane == 0) {
        partML[base1 * 2 + 0] = m1;
        partML[base1 * 2 + 1] = l1;
      }
    }
    return;
  }

  const int regDims = (headDim + 31) >> 5;
  float q0[8], q1[8], acc0[8], acc1[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    acc0[u] = 0.0f;
    acc1[u] = 0.0f;
    const int d = lane + (u << 5);
    q0[u] = (act0 && d < headDim) ? qRow0[d] : 0.0f;
    q1[u] = (act1 && d < headDim) ? qRow1[d] : 0.0f;
  }

  if (prefCap > 0 && prefKC && prefVC) {
    for (int p0 = spStart; p0 < spEnd; p0 += INK2_CASCADE_TILE_P) {
      const int nTile = min(INK2_CASCADE_TILE_P, spEnd - p0);
      for (int idx = tid; idx < nTile * headDim; idx += blockDim.x) {
        const int tk = idx / headDim;
        const int td = idx - tk * headDim;
        const size_t pSlot = (size_t)((p0 + tk) % prefCap);
        const size_t off = pSlot * (size_t)kvDim + (size_t)kvh * (size_t)headDim + (size_t)td;
        ((float *)sm.tile.sK4[tk])[td] = ink2_kv_f(prefKC[off]);
        ((float *)sm.tile.sV4[tk])[td] = ink2_kv_f(prefVC[off]);
      }
      __syncthreads();

      for (int k = 0; k < nTile; ++k) {
        const int p = p0 + k;
        const float *skRow = (const float *)sm.tile.sK4[k];
        const float *svRow = (const float *)sm.tile.sV4[k];
        float d0 = 0.0f, d1 = 0.0f;
        float vv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int d = lane + (u << 5);
          if (u < regDims && d < headDim) {
            const float kv = skRow[d];
            vv[u] = svRow[d];
            d0 = fmaf(q0[u], kv, d0);
            d1 = fmaf(q1[u], kv, d1);
          } else {
            vv[u] = 0.0f;
          }
        }
        d0 = ink2_casc_warp_sum(d0);
        d1 = ink2_casc_warp_sum(d1);

        if (act0 && p >= first0 && p <= pos0) {
          const int dist0 = pos0 - p;
          float bias0 = -sink0;
          if (hasRel0 && dist0 >= 0 && dist0 < extent) {
            bias0 = __fadd_rn(bias0, ink2_casc_rel_dot(relBias, rRow0, r0a, r0b, lane, relLen, dist0));
          }
          const float s0 = __fadd_rn(__fmul_rn(d0, scale), bias0);
          ink2_casc_online_gen(s0, vv, regDims, m0, l0, acc0);
        }
        if (act1 && p >= first1 && p <= pos1) {
          const int dist1 = pos1 - p;
          float bias1 = -sink1;
          if (hasRel1 && dist1 >= 0 && dist1 < extent) {
            bias1 = __fadd_rn(bias1, ink2_casc_rel_dot(relBias, rRow1, r1a, r1b, lane, relLen, dist1));
          }
          const float s1 = __fadd_rn(__fmul_rn(d1, scale), bias1);
          ink2_casc_online_gen(s1, vv, regDims, m1, l1, acc1);
        }
      }
      __syncthreads();
    }
  }

  if (act0 && pos0 >= prefLen && sufCap > 0) {
    const int sStart0 = max(prefLen, first0);
    const int sTot0 = pos0 + 1 - sStart0;
    const int sChunk0 = (sTot0 + nSplits - 1) / nSplits;
    const int ss0 = sStart0 + sp * sChunk0;
    const int se0 = min(pos0 + 1, ss0 + sChunk0);
    const int sSlot0 = (ss0 < se0) ? ((ss0 - prefLen) % sufCap) : 0;
    ink2_casc_span_general(ink2_row(sufKC, sq.kc, seq0), ink2_row(sufVC, sq.vc, seq0),
                           relBias, rRow0, q0, r0a, r0b, lane, kvh, kvDim, headDim, regDims,
                           relLen, extent, pos0, scale, sink0, hasRel0, ss0, se0, sufCap, sSlot0, m0, l0, acc0);
  }
  if (act1 && pos1 >= prefLen && sufCap > 0) {
    const int sStart1 = max(prefLen, first1);
    const int sTot1 = pos1 + 1 - sStart1;
    const int sChunk1 = (sTot1 + nSplits - 1) / nSplits;
    const int ss1 = sStart1 + sp * sChunk1;
    const int se1 = min(pos1 + 1, ss1 + sChunk1);
    const int sSlot1 = (ss1 < se1) ? ((ss1 - prefLen) % sufCap) : 0;
    ink2_casc_span_general(ink2_row(sufKC, sq.kc, seq1), ink2_row(sufVC, sq.vc, seq1),
                           relBias, rRow1, q1, r1a, r1b, lane, kvh, kvDim, headDim, regDims,
                           relLen, extent, pos1, scale, sink1, hasRel1, ss1, se1, sufCap, sSlot1, m1, l1, acc1);
  }

  if (act0) {
    const size_t base0 = ((size_t)seq0 * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
    float *po0 = partOut + base0 * (size_t)headDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + (u << 5);
      if (u < regDims && d < headDim) po0[d] = acc0[u];
    }
    if (lane == 0) {
      partML[base0 * 2 + 0] = m0;
      partML[base0 * 2 + 1] = l0;
    }
  }
  if (act1) {
    const size_t base1 = ((size_t)seq1 * (size_t)heads + (size_t)h) * (size_t)nSplits + (size_t)sp;
    float *po1 = partOut + base1 * (size_t)headDim;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int d = lane + (u << 5);
      if (u < regDims && d < headDim) po1[d] = acc1[u];
    }
    if (lane == 0) {
      partML[base1 * 2 + 0] = m1;
      partML[base1 * 2 + 1] = l1;
    }
  }
}

__global__ void k_ink2_attend_cascade_reduce(const float *partOut, const float *partML, float *out, int heads,
                                             int headDim, int nSplits, long long outStride, int C) {
  ink2_pdl_enter();
  const int h = blockIdx.x;
  const int seq = blockIdx.y;
  const int d = threadIdx.x;
  if (h >= heads || seq >= C || d >= headDim || nSplits <= 0) return;
  const size_t base = ((size_t)seq * (size_t)heads + (size_t)h) * (size_t)nSplits;
  float *o = ink2_row(out, outStride, seq) + (size_t)h * (size_t)headDim;
  if (nSplits == 1) {
    const float l = partML[base * 2 + 1];
    o[d] = (l > 0.0f) ? (partOut[base * (size_t)headDim + (size_t)d] / l) : 0.0f;
    return;
  }
  float m = -3.402823466e+38f;
  for (int sp = 0; sp < nSplits; ++sp) {
    const float l = partML[(base + (size_t)sp) * 2 + 1];
    if (l > 0.0f) m = fmaxf(m, partML[(base + (size_t)sp) * 2 + 0]);
  }
  float lsum = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < nSplits; ++sp) {
    const float l = partML[(base + (size_t)sp) * 2 + 1];
    if (l > 0.0f) {
      const float ms = partML[(base + (size_t)sp) * 2 + 0];
      const float w = __expf(ms - m);
      lsum = fmaf(l, w, lsum);
      acc = fmaf(w, partOut[(base + (size_t)sp) * (size_t)headDim + (size_t)d], acc);
    }
  }
  o[d] = (lsum > 0.0f) ? (acc / lsum) : 0.0f;
}
