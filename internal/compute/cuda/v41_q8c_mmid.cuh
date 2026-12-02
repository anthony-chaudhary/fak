// v41_q8c_mmid.cuh - DS4.1 routed-expert device kernels for the q8 integer-exact contract
// (ticket ds41-device-q8-contract-20261201, default-off behind FAK_V41_Q8_CONTRACT=1).
//
// Mirrors the CPU reference in internal/compute/hostiq (QuantizeQ8K, RefQ8KRow, and the
// C hostiq_q8k_rows) operation for operation:
//   quantize  q8_K per 256 values: scale = float(-127)/maxv (maxv = signed value of the first
//             maximum |v|), q = clamp(rne(scale*v), -127, 127), D = 1/scale; zero block -> D=0.
//   dot       per super-block integer sums (exact in int32), then the float combine
//             acc += (dw*D)*0.125*float(isum) (IQ2 families) or
//             acc += (dw*D)*(float(isum1) + 0.125*float(isum2)) (IQ1_M), block order.
//   combine   out[t][o] = sum over picks k = 0..K-1 of w[t,k] * down[t,k][o], k order.
// Every float operation in the contract path is an explicit __fmul_rn / __fadd_rn /
// __fdiv_rn, so nvcc cannot contract a multiply into an add (no FMA), matching the CPU
// build which sets no -mfma. Integer sums are order-independent, so the warp reduction is exact.
//
// Not covered by the bit-identity contract: the SwiGLU activation uses device expf (the CPU
// side uses Go math.Exp); the witness reports its ULP distance separately.
//
// Layout (all device pointers, caller-owned scratch):
//   activations  f32 [T][cols]; q8 scale f32 [T*nblk]; q8 quants i8 [T*nblk*256].
//   weights      raw GGUF super-blocks; expert e starts at e*estride bytes, row o at o*row_bytes.
// Tables fcuda_iq2xxs_grid / fcuda_iq2xs_grid / fcuda_ksigns_iq2xs / fcuda_iq1s_grid_gpu come
// from iq_gemv.cuh and must be visible in the same translation unit (cuda_kernels.cu).
// Fragment included by cuda_kernels.cu; not compiled standalone.

#define V41Q8C_IQ2XXS 0
#define V41Q8C_IQ2XS 1
#define V41Q8C_IQ1M 2
#define V41Q8C_MAX_K 8

__device__ static __forceinline__ int v41q8c_block_bytes(int fmt) {
  return fmt == V41Q8C_IQ2XXS ? 66 : (fmt == V41Q8C_IQ2XS ? 74 : 56);
}

__device__ static __forceinline__ float v41q8c_f16(const unsigned char *p) {
  return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

__device__ static __forceinline__ unsigned v41q8c_u16(const unsigned char *p) {
  return (unsigned)(p[0] | (p[1] << 8));
}

__device__ static __forceinline__ unsigned v41q8c_u32(const unsigned char *p) {
  return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}

// groupSum of hostiq: 8 grid magnitudes with sign bits against 8 q8 values.
__device__ static __forceinline__ int v41q8c_groupsum(unsigned long long mag, unsigned signs, const signed char *q) {
  int s = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int v = (int)((mag >> (8 * j)) & 0xffull);
    if (signs & (1u << j)) v = -v;
    s += v * (int)q[j];
  }
  return s;
}

__device__ static __forceinline__ int v41q8c_warp_sum(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// One warp quantizes one 256-value block. Lane L owns x[8L .. 8L+7]. The argmax keeps the first
// occurrence of the largest |v| (strict > in index order, ties to the smaller index), like QuantizeQ8K.
__global__ void k_v41q8c_quantize(const float *__restrict__ X, int nblk, float *__restrict__ QD,
                                  signed char *__restrict__ QQ) {
  const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  if (warp >= nblk) return;
  const float *xb = X + (size_t)warp * 256 + lane * 8;
  float v[8];
  float bav = -1.f;
  int bidx = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = xb[j];
    const float av = fabsf(v[j]);
    if (av > bav) {
      bav = av;
      bidx = lane * 8 + j;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float oav = __shfl_xor_sync(0xffffffffu, bav, off);
    const int oidx = __shfl_xor_sync(0xffffffffu, bidx, off);
    if (oav > bav || (oav == bav && oidx < bidx)) {
      bav = oav;
      bidx = oidx;
    }
  }
  float cand = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (bidx == lane * 8 + j) cand = v[j];
  float maxv = cand;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) maxv += __shfl_xor_sync(0xffffffffu, maxv, off);
  const bool zero = !(bav > 0.f);
  const float iscale = zero ? 0.f : __fdiv_rn(-127.f, maxv);
  const float dval = zero ? 0.f : __fdiv_rn(1.f, iscale);
  if (lane == 0) QD[warp] = dval;
  signed char *qo = QQ + (size_t)warp * 256 + lane * 8;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int qv = 0;
    if (!zero) {
      qv = __float2int_rn(__fmul_rn(iscale, v[j]));
      qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
    }
    qo[j] = (signed char)qv;
  }
}

// Lane-cooperative contract dot of one weight row against nb q8 blocks. Lane L owns group
// L (ib32 = L>>2, l = L&3) of each super-block. Integer partials are warp-summed (exact) and the
// float combine runs per block in block order. All lanes return the identical float.
__device__ static float v41q8c_row_dot(int fmt, const unsigned char *wrow, int nb, const float *qd,
                                       const signed char *qq) {
  const int lane = threadIdx.x & 31;
  const int ib32 = lane >> 2, l = lane & 3;
  const int bb = v41q8c_block_bytes(fmt);
  float acc = 0.f;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *blk = wrow + (size_t)b * bb;
    const signed char *q = qq + (size_t)b * 256 + ib32 * 32 + l * 8;
    const float ad = qd[b];
    int s1 = 0, s2 = 0;
    float dw = 0.f;
    if (fmt == V41Q8C_IQ2XXS) {
      dw = v41q8c_f16(blk);
      const unsigned char *qs = blk + 2;
      const unsigned aux0 = v41q8c_u32(qs + 8 * ib32);
      const unsigned aux1 = v41q8c_u32(qs + 8 * ib32 + 4);
      const int sub = v41q8c_groupsum(fcuda_iq2xxs_grid[(aux0 >> (8 * l)) & 0xffu],
                                      fcuda_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u], q);
      s1 = (int)(2u * (aux1 >> 28) + 1u) * sub;
    } else if (fmt == V41Q8C_IQ2XS) {
      dw = v41q8c_f16(blk);
      const unsigned qv = v41q8c_u16(blk + 2 + 2 * (4 * ib32 + l));
      const int sub = v41q8c_groupsum(fcuda_iq2xs_grid[qv & 511u], fcuda_ksigns_iq2xs[qv >> 9], q);
      const unsigned sc = blk[66 + ib32];
      const int wgt = (l < 2) ? (2 * (int)(sc & 0x0fu) + 1) : (2 * (int)(sc >> 4) + 1);
      s1 = wgt * sub;
    } else {
      const unsigned sc0 = v41q8c_u16(blk + 48), sc1 = v41q8c_u16(blk + 50);
      const unsigned sc2 = v41q8c_u16(blk + 52), sc3 = v41q8c_u16(blk + 54);
      const unsigned scaleBits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
      dw = __half2float(__ushort_as_half((unsigned short)scaleBits));
      const unsigned scw = (ib32 >> 1) == 0 ? sc0 : ((ib32 >> 1) == 1 ? sc1 : ((ib32 >> 1) == 2 ? sc2 : sc3));
      const unsigned shift = 6u * (ib32 & 1) + 3u * (l >> 1);
      const int wsel = 2 * (int)((scw >> shift) & 7u) + 1;
      const unsigned hb = (l < 2) ? blk[32 + 2 * ib32] : blk[32 + 2 * ib32 + 1];
      const unsigned index = (unsigned)blk[4 * ib32 + l] | ((hb << ((l & 1) == 0 ? 8u : 4u)) & 0x700u);
      const unsigned negmask = (l & 1) == 0 ? 0x08u : 0x80u;
      const int dsign = (hb & negmask) ? -1 : 1;
      const unsigned gw = fcuda_iq1s_grid_gpu[index];
      int g = 0, qsum = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        // Packed grid: weight j is nibble (8*(j&3) + 4*(j>>2)) holding value+1 in {0,1,2}.
        const int wv = (int)((gw >> (8 * (j & 3) + 4 * (j >> 2))) & 0xfu) - 1;
        g += wv * (int)q[j];
        qsum += (int)q[j];
      }
      s1 = wsel * g;
      s2 = wsel * dsign * qsum;
    }
    s1 = v41q8c_warp_sum(s1);
    if (fmt == V41Q8C_IQ1M) {
      s2 = v41q8c_warp_sum(s2);
      acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(dw, ad), __fadd_rn((float)s1, __fmul_rn(0.125f, (float)s2))));
    } else {
      acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(__fmul_rn(dw, ad), 0.125f), (float)s1));
    }
  }
  return acc;
}

// Raw row dots for T tokens: out[t*rows + o] = dot(row o of W, q_t). grid = (ceil(rows/8), T).
__global__ void k_v41q8c_rowdot(int fmt, const unsigned char *__restrict__ W, int nb, int rows,
                                const float *__restrict__ QD, const signed char *__restrict__ QQ,
                                float *__restrict__ out) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + warp, t = blockIdx.y;
  if (o >= rows) return;
  const unsigned char *wrow = W + (size_t)o * nb * v41q8c_block_bytes(fmt);
  const float v = v41q8c_row_dot(fmt, wrow, nb, QD + (size_t)t * nb, QQ + (size_t)t * nb * 256);
  if (lane == 0) out[(size_t)t * rows + o] = v;
}

// Gate and up dots for all K picks of all T tokens in one launch, fused with SwiGLU.
// grid = (ceil(ff/8), K, T). H[(t*K+k)*ff + o] = silu(g) * u, optional clamp when swiglu_limit > 0.
__global__ void k_v41q8c_gate_up(int fmt, const unsigned char *__restrict__ Wg, const unsigned char *__restrict__ Wu,
                                 size_t estride, int ff, int nb, int K, int n_expert, const int *__restrict__ ids,
                                 const float *__restrict__ QD, const signed char *__restrict__ QQ,
                                 float swiglu_limit, float *__restrict__ H) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + warp;
  const int k = blockIdx.y, t = blockIdx.z;
  if (o >= ff) return;
  const int tk = t * K + k;
  // Out-of-range router id: the whole warp shares tk, so it exits uniformly. H is zeroed so
  // the down stage contributes nothing for this pick. No weight address is formed.
  const size_t e = (size_t)(unsigned)ids[tk];
  if (e >= (size_t)n_expert) {
    if (lane == 0) H[(size_t)tk * ff + o] = 0.f;
    return;
  }
  const size_t row_bytes = (size_t)nb * v41q8c_block_bytes(fmt);
  const unsigned char *wg = Wg + e * estride + (size_t)o * row_bytes;
  const unsigned char *wu = Wu + e * estride + (size_t)o * row_bytes;
  const float *qd = QD + (size_t)t * nb;
  const signed char *qq = QQ + (size_t)t * nb * 256;
  float g = v41q8c_row_dot(fmt, wg, nb, qd, qq);
  float u = v41q8c_row_dot(fmt, wu, nb, qd, qq);
  if (swiglu_limit > 0.f) {
    g = fminf(g, swiglu_limit);
    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
  }
  if (lane == 0) H[(size_t)tk * ff + o] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u);
}

// Down projection of all K picks with the weighted sum in fixed k order.
// grid = (ceil(hidden/8), T). out[t*hidden + o] = sum_k w[t,k] * dot(down[ids[t,k]] row o, Hq[t,k]).
__global__ void k_v41q8c_down(int fmt, const unsigned char *__restrict__ Wd, size_t estride, int hidden, int nbf,
                              int K, int n_expert, const int *__restrict__ ids, const float *__restrict__ pw,
                              const float *__restrict__ HQD, const signed char *__restrict__ HQQ,
                              float *__restrict__ out) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + warp, t = blockIdx.y;
  if (o >= hidden) return;
  const size_t row_bytes = (size_t)nbf * v41q8c_block_bytes(fmt);
  float acc = 0.f;
  for (int k = 0; k < K; ++k) {
    const int tk = t * K + k;
    const size_t e = (size_t)(unsigned)ids[tk];
    if (e >= (size_t)n_expert) continue;  // invalid id contributes nothing (matches gate_up zeroing H)
    const float dot = v41q8c_row_dot(fmt, Wd + e * estride + (size_t)o * row_bytes, nbf,
                                     HQD + (size_t)tk * nbf, HQQ + (size_t)tk * nbf * 256);
    acc = __fadd_rn(acc, __fmul_rn(pw[tk], dot));
  }
  if (lane == 0) out[(size_t)t * hidden + o] = acc;
}

// Host entry points. All launches go to g_stream with no host synchronization. Returns 0 on
// success, 1 for invalid geometry, otherwise the cudaError_t of the failing launch.
extern "C" int fcuda_v41q8c_quantize(const float *dX, int nblk, float *dQD, signed char *dQQ) {
  if (nblk <= 0) return 1;
  const int threads = 256;
  const int warps_per_block = threads / 32;
  const int grid = (nblk + warps_per_block - 1) / warps_per_block;
  FCUDA_TS("k_v41q8c_quantize", grid, k_v41q8c_quantize<<<grid, threads, 0, g_stream>>>(dX, nblk, dQD, dQQ));
  return (int)cudaGetLastError();
}

extern "C" int fcuda_v41q8c_rowdot(int fmt, const uint8_t *dW, int nb, int rows, int T, const float *dQD,
                                   const signed char *dQQ, float *dOut) {
  if (fmt < 0 || fmt > V41Q8C_IQ1M || nb <= 0 || rows <= 0 || T <= 0 || T > 65535) return 1;
  FCUDA_TS("k_v41q8c_rowdot", dim3((rows + 7) / 8, T),
           k_v41q8c_rowdot<<<dim3((rows + 7) / 8, T), 256, 0, g_stream>>>(fmt, dW, nb, rows, dQD, dQQ, dOut));
  return (int)cudaGetLastError();
}

// One routed MoE layer for T rows and K picks. hidden and ff must be multiples of 256.
//   dX [T*hidden] f32 activations; dIds [T*K] expert ids; dPW [T*K] routing weights.
//   dScratchQD/QQ: q8 of dX, sized T*(hidden/256) scales and T*hidden quants.
//   dH [T*K*ff] f32; dHQD/dHQQ: q8 of H, sized T*K*(ff/256) and T*K*ff.
//   dOut [T*hidden] f32. Three launches, no synchronization between them.
extern "C" int fcuda_v41q8c_mmid(int fmt, const uint8_t *dWg, const uint8_t *dWu, const uint8_t *dWd,
                                 size_t estride_gu, size_t estride_d, int hidden, int ff, int K, int T, int n_expert,
                                 const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
                                 float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD,
                                 signed char *dHQQ, float *dOut) {
  if (fmt < 0 || fmt > V41Q8C_IQ1M || hidden <= 0 || ff <= 0 || (hidden % 256) || (ff % 256)) return 1;
  if (K < 1 || K > V41Q8C_MAX_K || T < 1 || T > 65535 || n_expert < 1) return 1;
  const int nb = hidden / 256, nbf = ff / 256;
  int rc = fcuda_v41q8c_quantize(dX, T * nb, dScratchQD, dScratchQQ);
  if (rc) return rc;
  FCUDA_TS("k_v41q8c_gate_up", dim3((ff + 7) / 8, K, T),
           k_v41q8c_gate_up<<<dim3((ff + 7) / 8, K, T), 256, 0, g_stream>>>(fmt, dWg, dWu, estride_gu, ff, nb, K,
                                                                            n_expert, dIds, dScratchQD, dScratchQQ,
                                                                            swiglu_limit, dH));
  rc = (int)cudaGetLastError();
  if (rc) return rc;
  rc = fcuda_v41q8c_quantize(dH, T * K * nbf, dHQD, dHQQ);
  if (rc) return rc;
  FCUDA_TS("k_v41q8c_down", dim3((hidden + 7) / 8, T),
           k_v41q8c_down<<<dim3((hidden + 7) / 8, T), 256, 0, g_stream>>>(fmt, dWd, estride_d, hidden, nbf, K,
                                                                          n_expert, dIds, dPW, dHQD, dHQQ, dOut));
  return (int)cudaGetLastError();
}
