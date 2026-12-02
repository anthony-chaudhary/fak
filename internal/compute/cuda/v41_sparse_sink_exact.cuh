// SPDX-License-Identifier: Apache-2.0
// Exact V4.1 sparse sink attention on CUDA (ds41-g4-device-sparse-attn-20261201,
// position batching ds41-g4-device-sparse-attn-prefill-batch-20261201).
// Device form of internal/compute/v41_sparse_sink_exact.go (V41SparseSinkExactReference),
// the V41SharedAttentionBackend three-pass contract. Every product, sum and
// quotient is an explicit round-to-nearest intrinsic (never contracted to FMA);
// every reduction whose result depends on order (dot, denominator, value
// accumulation) runs sequentially in one thread in slot/element order. Only the
// max is a tree, and max is order-free on finite inputs. exp is evaluated in
// double and rounded once, as the host does. The default nvcc flags (no
// --ftz, IEEE division) are assumed; --ftz would flush subnormal intermediates.

#define FAK_V41S_TILE_ROWS 32
#define FAK_V41S_TILE_D 32
#define FAK_V41S_HEADS 16
#define FAK_V41S_SOFTMAX_THREADS 256
#define FAK_V41S_VALUE_THREADS 128
#define FAK_V41S_HEAD_WORDS 8

/* Batching: blockIdx.z (softmax: blockIdx.y) is the position p. Position p reads
 * q[p], contracts the cnt = counts ? counts[p] : k rows rowidx[p*k + r] (or r
 * when rowidx is null) of the shared kv bank in slot order, and writes out[p].
 * Per (p, head) the arithmetic is the single-position contraction exactly.
 * Per-head scratch words: [0] weight limit, [1] weight fault slot+1,
 * [2] weight fault bits, [4..5] u64 first value fault key
 * ((r*D+d) << 32 | bits), ~0 when none. */

__device__ static __forceinline__ bool v41s_finite(float v) {
  return (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u;
}

/* score[h,r] = (sequential sum_d q[h,d]*kv[r,d]) * scale. Block: 32 rows x 16 heads. */
__global__ void k_v41s_score(const float *__restrict__ q, const float *__restrict__ kv,
                             const int *__restrict__ rowidx, const int *__restrict__ counts,
                             float *__restrict__ scores, int heads, int dim, int k, float scale) {
  __shared__ float kvs[FAK_V41S_TILE_ROWS][FAK_V41S_TILE_D + 1];
  __shared__ float qs[FAK_V41S_HEADS][FAK_V41S_TILE_D + 1];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * FAK_V41S_TILE_ROWS + tx;
  const int r0 = blockIdx.x * FAK_V41S_TILE_ROWS, h0 = blockIdx.y * FAK_V41S_HEADS, p = blockIdx.z;
  const int nthreads = FAK_V41S_TILE_ROWS * FAK_V41S_HEADS;
  const int rows = counts ? counts[p] : k;
  if (r0 >= rows) return; /* block-uniform: no barrier is skipped by part of a block */
  q += (long long)p * heads * dim;
  float dot = 0.0f;
  for (int d0 = 0; d0 < dim; d0 += FAK_V41S_TILE_D) {
    for (int t = tid; t < FAK_V41S_TILE_ROWS * FAK_V41S_TILE_D; t += nthreads) {
      int i = t / FAK_V41S_TILE_D, j = t - i * FAK_V41S_TILE_D;
      int rr = r0 + i, dd = d0 + j;
      int br = rr < rows ? (rowidx ? rowidx[(long long)p * k + rr] : rr) : 0;
      kvs[i][j] = (rr < rows && dd < dim) ? kv[(long long)br * dim + dd] : 0.0f;
    }
    for (int t = tid; t < FAK_V41S_HEADS * FAK_V41S_TILE_D; t += nthreads) {
      int i = t / FAK_V41S_TILE_D, j = t - i * FAK_V41S_TILE_D;
      int hh = h0 + i, dd = d0 + j;
      qs[i][j] = (hh < heads && dd < dim) ? q[(long long)hh * dim + dd] : 0.0f;
    }
    __syncthreads();
    int lim = dim - d0 < FAK_V41S_TILE_D ? dim - d0 : FAK_V41S_TILE_D;
    for (int j = 0; j < lim; ++j) dot = __fadd_rn(dot, __fmul_rn(qs[ty][j], kvs[tx][j]));
    __syncthreads();
  }
  int r = r0 + tx, h = h0 + ty;
  if (r < rows && h < heads) scores[((long long)p * heads + h) * k + r] = __fmul_rn(dot, scale);
}

/* One block per head: score faults, max, exp terms, sequential denominator,
 * weights. scores is rewritten in place to terms, then to weights. */
__global__ void k_v41s_softmax(float *__restrict__ scores, const float *__restrict__ sink,
                               const int *__restrict__ counts, unsigned *__restrict__ headw,
                               unsigned *__restrict__ status, int heads, int k, int mode, int has_sink) {
  __shared__ float red[FAK_V41S_SOFTMAX_THREADS];
  __shared__ int first_score, first_exp, first_weight;
  __shared__ float s_max, s_den;
  __shared__ int s_skip;
  const int h = blockIdx.x, p = blockIdx.y, tid = threadIdx.x;
  const int rows = counts ? counts[p] : k;
  const long long ph = (long long)p * heads + h;
  float *s = scores + ph * k;
  unsigned *st = status + ph * 4;
  unsigned *hw = headw + ph * FAK_V41S_HEAD_WORDS;
  const float seed = mode == 1 ? -FLT_MAX : -INFINITY;
  if (tid == 0) {
    first_score = rows; first_exp = rows; first_weight = rows;
    st[0] = st[1] = st[2] = st[3] = 0u;
    hw[0] = 0u; hw[1] = 0u; hw[2] = 0u; hw[3] = 0u;
    *(unsigned long long *)(hw + 4) = ~0ull;
  }
  __syncthreads();
  float local = -INFINITY;
  for (int r = tid; r < rows; r += blockDim.x) {
    float v = s[r];
    if (!v41s_finite(v)) atomicMin(&first_score, r);
    else if (v > local) local = v;
  }
  red[tid] = local;
  __syncthreads();
  for (int w = blockDim.x / 2; w > 0; w >>= 1) {
    if (tid < w) { float o = red[tid + w]; if (o > red[tid]) red[tid] = o; }
    __syncthreads();
  }
  if (tid == 0) {
    s_skip = 0;
    if (first_score < rows) {
      st[0] = 1u; st[1] = (unsigned)first_score + 1u; st[3] = __float_as_uint(s[first_score]);
      s_skip = 1;
    } else {
      float m = has_sink ? sink[h] : seed;
      if (red[0] > m) m = red[0];
      s_max = m;
      if (m == seed) s_skip = 1;
      else if (has_sink) {
        float t = (float)exp((double)__fsub_rn(sink[h], m));
        if (!v41s_finite(t)) { st[0] = 2u; st[3] = __float_as_uint(t); s_skip = 1; }
        s_den = t;
      } else {
        s_den = 0.0f;
      }
    }
  }
  __syncthreads();
  if (s_skip) return; /* limit stays 0: the value pass writes zeros */
  const float m = s_max;
  for (int r = tid; r < rows; r += blockDim.x) {
    float t = (float)exp((double)__fsub_rn(s[r], m));
    s[r] = t;
    if (!v41s_finite(t)) atomicMin(&first_exp, r);
  }
  __syncthreads();
  if (tid == 0) {
    if (first_exp < rows) {
      st[0] = 2u; st[1] = (unsigned)first_exp + 1u; st[3] = __float_as_uint(s[first_exp]);
      s_skip = 1;
    } else {
      float den = s_den;
      int r = 0;
      for (; r + 8 <= rows; r += 8) {
        float v0 = s[r], v1 = s[r + 1], v2 = s[r + 2], v3 = s[r + 3];
        float v4 = s[r + 4], v5 = s[r + 5], v6 = s[r + 6], v7 = s[r + 7];
        den = __fadd_rn(den, v0); den = __fadd_rn(den, v1); den = __fadd_rn(den, v2); den = __fadd_rn(den, v3);
        den = __fadd_rn(den, v4); den = __fadd_rn(den, v5); den = __fadd_rn(den, v6); den = __fadd_rn(den, v7);
      }
      for (; r < rows; ++r) den = __fadd_rn(den, s[r]);
      if (!v41s_finite(den)) { st[0] = 3u; st[3] = __float_as_uint(den); s_skip = 1; }
      else if (den == 0.0f) s_skip = 1;
      s_den = den;
    }
  }
  __syncthreads();
  if (s_skip) return;
  const float den = s_den;
  for (int r = tid; r < rows; r += blockDim.x) {
    float w = __fdiv_rn(s[r], den);
    s[r] = w;
    if (!v41s_finite(w)) atomicMin(&first_weight, r);
  }
  __syncthreads();
  if (tid == 0) {
    hw[0] = (unsigned)first_weight;
    if (first_weight < rows) { hw[1] = (unsigned)first_weight + 1u; hw[2] = __float_as_uint(s[first_weight]); }
  }
}

/* out[h,d] = sequential sum_{r < limit[h]} weight[h,r]*kv[r,d]. Block: 128 elements x 16 heads. */
__global__ void k_v41s_value(const float *__restrict__ weights, const float *__restrict__ kv,
                             const int *__restrict__ rowidx, unsigned *__restrict__ headw,
                             float *__restrict__ out, int heads, int dim, int kslots) {
  __shared__ float ws[FAK_V41S_HEADS][FAK_V41S_TILE_ROWS];
  __shared__ int lims[FAK_V41S_HEADS];
  __shared__ int maxlim;
  const int tid = threadIdx.x, d = blockIdx.x * FAK_V41S_VALUE_THREADS + tid;
  const int h0 = blockIdx.y * FAK_V41S_HEADS, p = blockIdx.z;
  const int nh = heads - h0 < FAK_V41S_HEADS ? heads - h0 : FAK_V41S_HEADS;
  const long long ph0 = (long long)p * heads + h0;
  if (tid == 0) maxlim = 0;
  __syncthreads();
  if (tid < nh) {
    int l = (int)headw[(ph0 + tid) * FAK_V41S_HEAD_WORDS];
    lims[tid] = l;
    atomicMax(&maxlim, l);
  }
  __syncthreads();
  float acc[FAK_V41S_HEADS];
  bool bad[FAK_V41S_HEADS];
#pragma unroll
  for (int k = 0; k < FAK_V41S_HEADS; ++k) { acc[k] = 0.0f; bad[k] = false; }
  const int limit = maxlim;
  for (int r0 = 0; r0 < limit; r0 += FAK_V41S_TILE_ROWS) {
    for (int t = tid; t < FAK_V41S_HEADS * FAK_V41S_TILE_ROWS; t += blockDim.x) {
      int k = t / FAK_V41S_TILE_ROWS, i = t - k * FAK_V41S_TILE_ROWS;
      ws[k][i] = (k < nh && r0 + i < lims[k]) ? weights[(ph0 + k) * kslots + r0 + i] : 0.0f;
    }
    __syncthreads();
    if (d < dim) {
      int rend = limit - r0 < FAK_V41S_TILE_ROWS ? limit - r0 : FAK_V41S_TILE_ROWS;
      for (int i = 0; i < rend; ++i) {
        const int r = r0 + i;
        const int br = rowidx ? rowidx[(long long)p * kslots + r] : r;
        const float v = kv[(long long)br * dim + d];
#pragma unroll
        for (int k = 0; k < FAK_V41S_HEADS; ++k) {
          if (k < nh && r < lims[k] && !bad[k]) {
            float a = __fadd_rn(acc[k], __fmul_rn(ws[k][i], v));
            acc[k] = a;
            if (!v41s_finite(a)) {
              bad[k] = true;
              unsigned long long key = ((unsigned long long)((long long)r * dim + d) << 32) | __float_as_uint(a);
              atomicMin((unsigned long long *)(headw + (ph0 + k) * FAK_V41S_HEAD_WORDS + 4), key);
            }
          }
        }
      }
    }
    __syncthreads();
  }
  if (d < dim) {
#pragma unroll
    for (int k = 0; k < FAK_V41S_HEADS; ++k)
      if (k < nh) out[(ph0 + k) * dim + d] = acc[k];
  }
}

/* Compose the per-head status record from the value/weight scratch. */
__global__ void k_v41s_status(const unsigned *__restrict__ headw, unsigned *__restrict__ status,
                              int records, int dim) {
  long long h = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= records) return;
  unsigned *st = status + h * 4;
  if (st[0] != 0u) return;
  const unsigned *hw = headw + h * FAK_V41S_HEAD_WORDS;
  unsigned long long key = *(const unsigned long long *)(hw + 4);
  if (key != ~0ull) {
    unsigned long long pos = key >> 32;
    st[0] = 5u;
    st[1] = (unsigned)(pos / (unsigned long long)dim) + 1u;
    st[2] = (unsigned)(pos % (unsigned long long)dim) + 1u;
    st[3] = (unsigned)(key & 0xffffffffull);
  } else if (hw[1] != 0u) {
    st[0] = 4u; st[1] = hw[1]; st[2] = 0u; st[3] = hw[2];
  }
}

/* Launch the exact contraction for positions positions of k slots each on
 * g_stream; no host wait. scratch holds positions*heads*k floats, headw
 * positions*heads*8 words, dstatus positions*heads*4 words. rowidx/counts are
 * null for the single-position identity selection. Returns 0, -1 (bad
 * arguments) or 30000+e (launch). */
extern "C" int fak_v41s_sink_exact_launch(const float *q, const float *kv, const float *sink, float *out,
                                          float *scratch, unsigned *headw, unsigned *dstatus,
                                          const int *rowidx, const int *counts, int heads, int dim,
                                          int k, int positions, int mode, int has_sink, float scale) {
  if (!q || !kv || !sink || !out || !scratch || !headw || !dstatus || heads <= 0 || dim <= 0 ||
      k < 0 || positions <= 0 || positions > 65535 || (k == 0 && !counts) || (mode != 0 && mode != 1) ||
      (!rowidx && !counts && positions != 1))
    return -1;
  cudaError_t e;
  if (k > 0) {
    dim3 sgrid((unsigned)((k + FAK_V41S_TILE_ROWS - 1) / FAK_V41S_TILE_ROWS),
               (unsigned)((heads + FAK_V41S_HEADS - 1) / FAK_V41S_HEADS), (unsigned)positions);
    dim3 sblock(FAK_V41S_TILE_ROWS, FAK_V41S_HEADS);
    FCUDA_TS("k_v41s_score", sgrid,
             k_v41s_score<<<sgrid, sblock, 0, g_stream>>>(q, kv, rowidx, counts, scratch, heads, dim, k, scale));
    e = cudaGetLastError();
    if (e != cudaSuccess) return 30000 + (int)e;
  }
  dim3 mgrid((unsigned)heads, (unsigned)positions);
  FCUDA_TS("k_v41s_softmax", mgrid,
           k_v41s_softmax<<<mgrid, FAK_V41S_SOFTMAX_THREADS, 0, g_stream>>>(scratch, sink, counts, headw, dstatus, heads, k, mode, has_sink));
  e = cudaGetLastError();
  if (e != cudaSuccess) return 30000 + (int)e;
  dim3 vgrid((unsigned)((dim + FAK_V41S_VALUE_THREADS - 1) / FAK_V41S_VALUE_THREADS),
             (unsigned)((heads + FAK_V41S_HEADS - 1) / FAK_V41S_HEADS), (unsigned)positions);
  FCUDA_TS("k_v41s_value", vgrid,
           k_v41s_value<<<vgrid, FAK_V41S_VALUE_THREADS, 0, g_stream>>>(scratch, kv, rowidx, headw, out, heads, dim, k));
  e = cudaGetLastError();
  if (e != cudaSuccess) return 30000 + (int)e;
  long long records = (long long)heads * positions;
  unsigned sblocks = (unsigned)((records + 127) / 128);
  FCUDA_TS("k_v41s_status", sblocks,
           k_v41s_status<<<sblocks, 128, 0, g_stream>>>(headw, dstatus, (int)records, dim));
  e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 30000 + (int)e;
}

/* Blocking status readback ordered on g_stream after every launched chunk.
 * Returns 0 or 40000+e (execution/readback: output may be in flight). */
extern "C" int fak_v41s_status_readback(unsigned *hstatus, const unsigned *dstatus, size_t bytes) {
  cudaError_t e;
  FCUDA_TS("readback", dim3(0, 0), e = cudaMemcpyAsync(hstatus, dstatus, bytes, cudaMemcpyDeviceToHost, g_stream));
  if (e == cudaSuccess) e = cudaStreamSynchronize(g_stream);
  return e == cudaSuccess ? 0 : 40000 + (int)e;
}
