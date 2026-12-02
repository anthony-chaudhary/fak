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
// The SwiGLU activation uses v41q8c_expf (above), the same operations as hostiq.SwiGLU on the CPU,
// so expert outputs are bit-identical. Unwitnessed on GPU until built with nvcc (no nvcc on the
// lane workstation); the Go/C side is pinned by swiglu_q8c_test.go.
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

// q8c expf (bit-identical to hostiq.SwiGLU / q8c_expf in internal/compute/hostiq): range
// reduction n = rintf(x*log2e), r = x - n*ln2 (hi/lo split), degree-7 Horner in f32 with
// __fmul_rn/__fadd_rn (no FMA), then exact scaling by 2^n. Domain (-87, 88); saturates outside.
__device__ static __forceinline__ float v41q8c_expf(float x) {
  if (x != x) return x;
  if (x >= 88.0f) return __int_as_float(0x7f800000);
  if (x <= -87.0f) return 0.f;
  const float n = rintf(__fmul_rn(x, 1.44269504f));
  float r = __fsub_rn(x, __fmul_rn(n, 0.693145751953125f));
  r = __fsub_rn(r, __fmul_rn(n, 1.42860682e-6f));
  float p = 1.98412698e-4f;
  p = __fadd_rn(__fmul_rn(p, r), 1.38888889e-3f);
  p = __fadd_rn(__fmul_rn(p, r), 8.33333333e-3f);
  p = __fadd_rn(__fmul_rn(p, r), 4.16666667e-2f);
  p = __fadd_rn(__fmul_rn(p, r), 1.66666667e-1f);
  p = __fadd_rn(__fmul_rn(p, r), 0.5f);
  p = __fadd_rn(__fmul_rn(p, r), 1.f);
  p = __fadd_rn(__fmul_rn(p, r), 1.f);
  const int ni = (int)n;
  const int e1 = ni / 2, e2 = ni - e1;
  const float s1 = __int_as_float((e1 + 127) << 23), s2 = __int_as_float((e2 + 127) << 23);
  return __fmul_rn(__fmul_rn(p, s1), s2);
}

// Little-endian u32 from a 2-byte-aligned address: two aligned 16-bit loads.
__device__ static __forceinline__ unsigned v41f_u32e(const unsigned char *p) {
  return (unsigned)(*(const unsigned short *)p) | ((unsigned)(*(const unsigned short *)(p + 2)) << 16);
}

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
  if (lane == 0) H[(size_t)tk * ff + o] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, v41q8c_expf(-g))), u);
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


// ---------------------------------------------------------------------------------------------
// ds41-device-q8-speed-20261202: batched fast path (default fcuda_v41q8c_mmid). The v1 kernels
// above stay as the witness baseline (fcuda_v41q8c_mmid_ref); both use the same float order, so
// they agree bit for bit. Lane b owns whole 256-value block b (nb <= 32). Integer dots use __dp4a
// on q8 activations staged in shared memory; signs are applied with a per-sign 64-bit byte-mask
// table and __vsub4 (negation of each byte), IQ1 weights unpack with a mask and __vsub4; weight
// rows are staged per warp with 8-byte coalesced loads; IQ grid and sign tables live in shared
// memory per format; block terms are added in block order by shuffle.

#define V41F_RPW 4          // rows per warp per block: block covers 8 warps * 4 rows = 32 output rows
#define V41F_MAXNB 32       // nb <= 32 so one lane owns one block
#define V41F_QSTRIDE 260    // smem bytes per q8 block: 256 quants + 4 pad (conflict-free word reads)
#define V41F_ROWMAX (32 * 74)

// Byte-mask for a 7-bit IQ2 sign index: the 8-bit pattern ks = ksigns[idx] makes byte j 0xff
// exactly when bit j of ks is set. Low 32 bits cover bytes 0..3, high 32 bits cover bytes 4..7.
__host__ __device__ static __forceinline__ unsigned long long v41f_signmask(unsigned ks) {
  unsigned long long lo = 0ull, hi = 0ull;
  for (int j = 0; j < 4; ++j) {
    if ((ks >> j) & 1u) lo |= 0xffull << (8 * j);
    if ((ks >> (j + 4)) & 1u) hi |= 0xffull << (8 * j);
  }
  return lo | (hi << 32);
}

// Contract float term of one block. Integer sums are exact; the float expression matches v41q8c_row_dot.
template <int FMT>
__device__ static __forceinline__ float v41f_block_term(const unsigned char *blk, const unsigned char *sq, float ad,
                                                        const unsigned long long *g64,
                                                        const unsigned long long *smask,
                                                        const unsigned int *g32) {
  if (FMT == V41Q8C_IQ2XXS) {
    const float dw = v41q8c_f16(blk);
    const unsigned char *qs = blk + 2;  // even offset: 2-byte loads are aligned
    int isum = 0;
#pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const unsigned aux0 = v41f_u32e(qs + 8 * ib32);
      const unsigned aux1 = v41f_u32e(qs + 8 * ib32 + 4);
      int sub = 0;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const unsigned long long gv = g64[(aux0 >> (8 * l)) & 0xffu];
        const unsigned long long sm = smask[(aux1 >> (7 * l)) & 127u];
        const int *qw = (const int *)(sq + ib32 * 32 + l * 8);
        const unsigned slo = (unsigned)sm, shi = (unsigned)(sm >> 32);
        sub = __dp4a((int)__vsub4((unsigned)gv ^ slo, slo), qw[0], sub);
        sub = __dp4a((int)__vsub4((unsigned)(gv >> 32) ^ shi, shi), qw[1], sub);
      }
      isum += (int)(2u * (aux1 >> 28) + 1u) * sub;
    }
    return __fmul_rn(__fmul_rn(__fmul_rn(dw, ad), 0.125f), (float)isum);
  } else if (FMT == V41Q8C_IQ2XS) {
    const float dw = v41q8c_f16(blk);
    int isum = 0;
#pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const unsigned sc = blk[66 + ib32];
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const unsigned qv = v41q8c_u16(blk + 2 + 2 * (4 * ib32 + l));
        const unsigned long long gv = g64[qv & 511u];
        const unsigned long long sm = smask[qv >> 9];
        const int wgt = (l < 2) ? (2 * (int)(sc & 0x0fu) + 1) : (2 * (int)(sc >> 4) + 1);
        const int *qw = (const int *)(sq + ib32 * 32 + l * 8);
        const unsigned slo = (unsigned)sm, shi = (unsigned)(sm >> 32);
        int sub = __dp4a((int)__vsub4((unsigned)gv ^ slo, slo), qw[0], 0);
        sub = __dp4a((int)__vsub4((unsigned)(gv >> 32) ^ shi, shi), qw[1], sub);
        isum += wgt * sub;
      }
    }
    return __fmul_rn(__fmul_rn(__fmul_rn(dw, ad), 0.125f), (float)isum);
  } else {
    const unsigned sc0 = v41q8c_u16(blk + 48), sc1 = v41q8c_u16(blk + 50);
    const unsigned sc2 = v41q8c_u16(blk + 52), sc3 = v41q8c_u16(blk + 54);
    const unsigned scaleBits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
    const float dw = __half2float(__ushort_as_half((unsigned short)scaleBits));
    int isum1 = 0, isum2 = 0;
#pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const unsigned scw = (ib32 >> 1) == 0 ? sc0 : ((ib32 >> 1) == 1 ? sc1 : ((ib32 >> 1) == 2 ? sc2 : sc3));
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const unsigned shift = 6u * (ib32 & 1) + 3u * (l >> 1);
        const int wsel = 2 * (int)((scw >> shift) & 7u) + 1;
        const unsigned hb = (l < 2) ? blk[32 + 2 * ib32] : blk[32 + 2 * ib32 + 1];
        const unsigned index = (unsigned)blk[4 * ib32 + l] | ((hb << ((l & 1) == 0 ? 8u : 4u)) & 0x700u);
        const int dsign = (hb & ((l & 1) == 0 ? 0x08u : 0x80u)) ? -1 : 1;
        const unsigned gw = g32[index];
        // Nibble j (value+1 in {0,1,2}) sits at bits 8*(j&3) + 4*(j>>2): masking gives one value per byte.
        const int w0 = (int)__vsub4(gw & 0x0f0f0f0fu, 0x01010101u);
        const int w1 = (int)__vsub4((gw >> 4) & 0x0f0f0f0fu, 0x01010101u);
        const int *qw = (const int *)(sq + ib32 * 32 + l * 8);
        const int g = __dp4a(w1, qw[1], __dp4a(w0, qw[0], 0));
        const int qsum = __dp4a(0x01010101, qw[1], __dp4a(0x01010101, qw[0], 0));
        isum1 += wsel * g;
        isum2 += wsel * dsign * qsum;
      }
    }
    return __fmul_rn(__fmul_rn(dw, ad), __fadd_rn((float)isum1, __fmul_rn(0.125f, (float)isum2)));
  }
}

// One row dot: lane b computes block b's term; terms are added in block order (v1 float order).
template <int FMT>
__device__ static __forceinline__ float v41f_row_dot(const unsigned char *rowb, int nb, const float *sqd,
                                                     const unsigned char *sq, const unsigned long long *g64,
                                                     const unsigned long long *smask, const unsigned int *g32) {
  const int lane = threadIdx.x & 31;
  float term = 0.f;
  if (lane < nb)
    term = v41f_block_term<FMT>(rowb + lane * v41q8c_block_bytes(FMT), sq + lane * V41F_QSTRIDE, sqd[lane], g64,
                                smask, g32);
  float acc = 0.f;
  for (int b = 0; b < nb; ++b) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, term, b));
  return acc;
}

// Coalesced stage of one weight row into the warp's shared buffer. The 8-byte path issues every
// load before the first store (a row costs about one memory latency); it needs 8-byte alignment,
// which holds for DS4.1 rows (block bytes are even and nb*bb is a multiple of 8 at these shapes).
__device__ static __forceinline__ void v41f_stage_row(const unsigned char *g, int nbytes, unsigned char *dst, int lane) {
  if ((((uintptr_t)g | (uintptr_t)dst) & 7u) == 0 && (nbytes & 7) == 0) {
    const uint2 *s = (const uint2 *)g;
    uint2 *d = (uint2 *)dst;
    const int n = nbytes >> 3;
    uint2 v[10];  // ceil(V41F_ROWMAX / 8 / 32) = 10
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      const int i = lane + 32 * j;
      if (i < n) v[j] = s[i];
    }
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      const int i = lane + 32 * j;
      if (i < n) d[i] = v[j];
    }
    return;
  }
  const unsigned short *s = (const unsigned short *)g;
  unsigned short *d = (unsigned short *)dst;
  for (int i = lane; i < (nbytes >> 1); i += 32) d[i] = s[i];
}

// Stage nb q8 blocks (block-major quants, one scale per block) for one token into shared memory.
__device__ static __forceinline__ void v41f_stage_q8(const float *QD, const signed char *QQ, int nb, unsigned char *sq,
                                                     float *sqd, int tid) {
  const int *src = (const int *)QQ;
  for (int w = tid; w < nb * 64; w += blockDim.x) {
    const int b = w >> 6, i = w & 63;
    *(int *)(sq + b * V41F_QSTRIDE + 4 * i) = src[w];
  }
  for (int b = tid; b < nb; b += blockDim.x) sqd[b] = QD[b];
}

template <int FMT>
__device__ static __forceinline__ void v41f_load_tables(unsigned long long *g64, unsigned long long *smask,
                                                        unsigned int *g32, int tid) {
  if (FMT == V41Q8C_IQ2XXS)
    for (int i = tid; i < 256; i += blockDim.x) g64[i] = fcuda_iq2xxs_grid[i];
  if (FMT == V41Q8C_IQ2XS)
    for (int i = tid; i < 512; i += blockDim.x) g64[i] = fcuda_iq2xs_grid[i];
  if (FMT == V41Q8C_IQ1M)
    for (int i = tid; i < 2048; i += blockDim.x) g32[i] = fcuda_iq1s_grid_gpu[i];
  if (FMT != V41Q8C_IQ1M)
    for (int i = tid; i < 128; i += blockDim.x) smask[i] = v41f_signmask(fcuda_ksigns_iq2xs[i]);
}

// Expert base address. PT=false: the contiguous stack W + e*estride (fixed-stride layout).
// PT=true: T[e], the device base pointer of expert e's own allocation (pointer-table layout,
// ds41-q8c-expert-ptrs-20261202). Only the address source differs; every product and sum is the same.
template <bool PT>
__device__ static __forceinline__ const unsigned char *v41f_expert_base(const unsigned char *W,
                                                                        const unsigned char *const *T, size_t e,
                                                                        size_t estride) {
  return PT ? T[e] : W + e * estride;
}

// Gate and up for all K picks and T rows in one launch, fused with SwiGLU.
// grid = (ceil(ff/32), K, T), block = 256 (8 warps). Warp w owns rows (bx*RPW + r)*8 + w.
template <int FMT, bool PT>
__global__ void __launch_bounds__(256) k_v41f_gate_up(const unsigned char *__restrict__ Wg,
                                                      const unsigned char *__restrict__ Wu,
                                                      const unsigned char *const *__restrict__ TG,
                                                      const unsigned char *const *__restrict__ TU, size_t estride,
                                                      int ff, int nb, int K, int n_expert, const int *__restrict__ ids,
                                                      const float *__restrict__ QD, const signed char *__restrict__ QQ,
                                                      float swiglu_limit, float *__restrict__ H) {
  __shared__ unsigned long long s_g64[FMT == V41Q8C_IQ2XS ? 512 : (FMT == V41Q8C_IQ2XXS ? 256 : 1)];
  __shared__ unsigned long long s_smask[128];
  __shared__ unsigned int s_g32[FMT == V41Q8C_IQ1M ? 2048 : 1];
  __shared__ __align__(16) unsigned char s_q[V41F_MAXNB * V41F_QSTRIDE];
  __shared__ float s_qd[V41F_MAXNB];
  __shared__ __align__(8) unsigned char s_row[8][V41F_ROWMAX];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int k = blockIdx.y, t = blockIdx.z, tk = t * K + k;
  const int bb = v41q8c_block_bytes(FMT);
  v41f_load_tables<FMT>(s_g64, s_smask, s_g32, tid);
  v41f_stage_q8(QD + (size_t)t * nb, QQ + (size_t)t * nb * 256, nb, s_q, s_qd, tid);
  __syncthreads();
  const size_t e = (size_t)(unsigned)ids[tk];
  const bool valid = e < (size_t)n_expert;  // router id out of range: H is zeroed, no weight address formed
  const size_t row_bytes = (size_t)nb * bb;
#pragma unroll
  for (int r = 0; r < V41F_RPW; ++r) {
    const int o = (blockIdx.x * V41F_RPW + r) * 8 + warp;
    if (o >= ff) continue;
    if (!valid) {
      if (lane == 0) H[(size_t)tk * ff + o] = 0.f;
      continue;
    }
    v41f_stage_row(v41f_expert_base<PT>(Wg, TG, e, estride) + (size_t)o * row_bytes, (int)row_bytes, s_row[warp], lane);
    __syncwarp();
    float g = v41f_row_dot<FMT>(s_row[warp], nb, s_qd, s_q, s_g64, s_smask, s_g32);
    __syncwarp();
    v41f_stage_row(v41f_expert_base<PT>(Wu, TU, e, estride) + (size_t)o * row_bytes, (int)row_bytes, s_row[warp], lane);
    __syncwarp();
    float u = v41f_row_dot<FMT>(s_row[warp], nb, s_qd, s_q, s_g64, s_smask, s_g32);
    __syncwarp();
    if (swiglu_limit > 0.f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    if (lane == 0) H[(size_t)tk * ff + o] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, v41q8c_expf(-g))), u);
  }
}

// Down projection for all K picks with the k-ordered weighted sum, one launch per layer.
// grid = (ceil(hidden/32), T), block = 256. Picks are staged one at a time into shared memory.
template <int FMT, bool PT>
__global__ void __launch_bounds__(256) k_v41f_down(const unsigned char *__restrict__ Wd,
                                                   const unsigned char *const *__restrict__ TD, size_t estride,
                                                   int hidden, int nbf, int K, int n_expert, const int *__restrict__ ids,
                                                   const float *__restrict__ pw, const float *__restrict__ HQD,
                                                   const signed char *__restrict__ HQQ, float *__restrict__ out) {
  __shared__ unsigned long long s_g64[FMT == V41Q8C_IQ2XS ? 512 : (FMT == V41Q8C_IQ2XXS ? 256 : 1)];
  __shared__ unsigned long long s_smask[128];
  __shared__ unsigned int s_g32[FMT == V41Q8C_IQ1M ? 2048 : 1];
  __shared__ __align__(16) unsigned char s_q[V41F_MAXNB * V41F_QSTRIDE];
  __shared__ float s_qd[V41F_MAXNB];
  __shared__ __align__(8) unsigned char s_row[8][V41F_ROWMAX];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = blockIdx.y;
  const int bb = v41q8c_block_bytes(FMT);
  v41f_load_tables<FMT>(s_g64, s_smask, s_g32, tid);
  float acc[V41F_RPW] = {0.f, 0.f, 0.f, 0.f};
  const size_t row_bytes = (size_t)nbf * bb;
  for (int k = 0; k < K; ++k) {
    const int tk = t * K + k;
    const size_t e = (size_t)(unsigned)ids[tk];
    const bool valid = e < (size_t)n_expert;  // block-uniform: an invalid pick adds nothing
    __syncthreads();
    if (valid) v41f_stage_q8(HQD + (size_t)tk * nbf, HQQ + (size_t)tk * nbf * 256, nbf, s_q, s_qd, tid);
    __syncthreads();
    if (!valid) continue;
#pragma unroll
    for (int r = 0; r < V41F_RPW; ++r) {
      const int o = (blockIdx.x * V41F_RPW + r) * 8 + warp;
      if (o >= hidden) continue;
      v41f_stage_row(v41f_expert_base<PT>(Wd, TD, e, estride) + (size_t)o * row_bytes, (int)row_bytes, s_row[warp], lane);
      __syncwarp();
      const float dot = v41f_row_dot<FMT>(s_row[warp], nbf, s_qd, s_q, s_g64, s_smask, s_g32);
      __syncwarp();
      acc[r] = __fadd_rn(acc[r], __fmul_rn(pw[tk], dot));
    }
  }
#pragma unroll
  for (int r = 0; r < V41F_RPW; ++r) {
    const int o = (blockIdx.x * V41F_RPW + r) * 8 + warp;
    if (o < hidden && lane == 0) out[(size_t)t * hidden + o] = acc[r];
  }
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
extern "C" int fcuda_v41q8c_mmid_ref(int fmt, const uint8_t *dWg, const uint8_t *dWu, const uint8_t *dWd,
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

// Shared body of the fast batched routed layer. PT=false takes the fixed-stride expert stacks
// (Wg/Wu/Wd + e*estride); PT=true takes the per-expert device pointer tables (TG/TU/TD[e]).
// Both run the same kernels with the same float order, so their outputs agree bit for bit.
template <bool PT>
static int v41f_mmid_launch(int fmt, const uint8_t *dWg, const uint8_t *dWu, const uint8_t *dWd,
                            const uint8_t *const *dTg, const uint8_t *const *dTu, const uint8_t *const *dTd,
                            size_t estride_gu, size_t estride_d, int hidden, int ff, int K, int T, int n_expert,
                            const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
                            float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD, signed char *dHQQ,
                            float *dOut) {
  if (fmt < 0 || fmt > V41Q8C_IQ1M || hidden <= 0 || ff <= 0 || (hidden % 256) || (ff % 256)) return 1;
  if (K < 1 || K > V41Q8C_MAX_K || T < 1 || T > 65535 || n_expert < 1) return 1;
  // Stage-row fallback copies 2-byte units, so expert strides must keep 2-byte alignment.
  if (!PT && ((estride_gu & 1) || (estride_d & 1))) return 1;
  const int nb = hidden / 256, nbf = ff / 256;
  if (nb > V41F_MAXNB || nbf > V41F_MAXNB) return 1;
  int rc = fcuda_v41q8c_quantize(dX, T * nb, dScratchQD, dScratchQQ);
  if (rc) return rc;
  const dim3 gu_grid((ff + V41F_RPW * 8 - 1) / (V41F_RPW * 8), K, T);
  const unsigned char *const *tg = reinterpret_cast<const unsigned char *const *>(dTg);
  const unsigned char *const *tu = reinterpret_cast<const unsigned char *const *>(dTu);
  const unsigned char *const *td = reinterpret_cast<const unsigned char *const *>(dTd);
  if (fmt == V41Q8C_IQ2XXS)
    FCUDA_TS("k_v41f_gate_up", gu_grid, k_v41f_gate_up<V41Q8C_IQ2XXS, PT><<<gu_grid, 256, 0, g_stream>>>(dWg, dWu, tg, tu, estride_gu, ff, nb, K, n_expert,
                                                                     dIds, dScratchQD, dScratchQQ, swiglu_limit, dH));
  else if (fmt == V41Q8C_IQ2XS)
    FCUDA_TS("k_v41f_gate_up", gu_grid, k_v41f_gate_up<V41Q8C_IQ2XS, PT><<<gu_grid, 256, 0, g_stream>>>(dWg, dWu, tg, tu, estride_gu, ff, nb, K, n_expert,
                                                                    dIds, dScratchQD, dScratchQQ, swiglu_limit, dH));
  else
    FCUDA_TS("k_v41f_gate_up", gu_grid, k_v41f_gate_up<V41Q8C_IQ1M, PT><<<gu_grid, 256, 0, g_stream>>>(dWg, dWu, tg, tu, estride_gu, ff, nb, K, n_expert,
                                                                   dIds, dScratchQD, dScratchQQ, swiglu_limit, dH));
  rc = (int)cudaGetLastError();
  if (rc) return rc;
  rc = fcuda_v41q8c_quantize(dH, T * K * nbf, dHQD, dHQQ);
  if (rc) return rc;
  const dim3 d_grid((hidden + V41F_RPW * 8 - 1) / (V41F_RPW * 8), T);
  if (fmt == V41Q8C_IQ2XXS)
    FCUDA_TS("k_v41f_down", d_grid, k_v41f_down<V41Q8C_IQ2XXS, PT><<<d_grid, 256, 0, g_stream>>>(dWd, td, estride_d, hidden, nbf, K, n_expert, dIds,
                                                                 dPW, dHQD, dHQQ, dOut));
  else if (fmt == V41Q8C_IQ2XS)
    FCUDA_TS("k_v41f_down", d_grid, k_v41f_down<V41Q8C_IQ2XS, PT><<<d_grid, 256, 0, g_stream>>>(dWd, td, estride_d, hidden, nbf, K, n_expert, dIds,
                                                                dPW, dHQD, dHQQ, dOut));
  else
    FCUDA_TS("k_v41f_down", d_grid, k_v41f_down<V41Q8C_IQ1M, PT><<<d_grid, 256, 0, g_stream>>>(dWd, td, estride_d, hidden, nbf, K, n_expert, dIds,
                                                               dPW, dHQD, dHQQ, dOut));
  return (int)cudaGetLastError();
}

// Fast batched routed layer (default entry, same contract and arguments as fcuda_v41q8c_mmid_ref).
extern "C" int fcuda_v41q8c_mmid(int fmt, const uint8_t *dWg, const uint8_t *dWu, const uint8_t *dWd,
                                 size_t estride_gu, size_t estride_d, int hidden, int ff, int K, int T, int n_expert,
                                 const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
                                 float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD,
                                 signed char *dHQQ, float *dOut) {
  return v41f_mmid_launch<false>(fmt, dWg, dWu, dWd, nullptr, nullptr, nullptr, estride_gu, estride_d, hidden, ff, K,
                                 T, n_expert, dX, dIds, dPW, swiglu_limit, dScratchQD, dScratchQQ, dH, dHQD, dHQQ,
                                 dOut);
}

// Pointer-table routed layer (ds41-q8c-expert-ptrs-20261202). Same contract as fcuda_v41q8c_mmid, but
// expert e's gate, up and down weights are read from dTg[e], dTu[e], dTd[e]: device pointers to the
// expert's own rows, held in device arrays of n_expert entries that the caller uploads once per layer.
// Each table entry must address a whole expert projection of the same format and shape.
extern "C" int fcuda_v41q8c_mmid_pt(int fmt, const uint8_t *const *dTg, const uint8_t *const *dTu,
                                    const uint8_t *const *dTd, int hidden, int ff, int K, int T, int n_expert,
                                    const float *dX, const int *dIds, const float *dPW, float swiglu_limit,
                                    float *dScratchQD, signed char *dScratchQQ, float *dH, float *dHQD,
                                    signed char *dHQQ, float *dOut) {
  if (!dTg || !dTu || !dTd) return 1;
  return v41f_mmid_launch<true>(fmt, nullptr, nullptr, nullptr, dTg, dTu, dTd, 0, 0, hidden, ff, K, T, n_expert, dX,
                                dIds, dPW, swiglu_limit, dScratchQD, dScratchQQ, dH, dHQD, dHQQ, dOut);
}
