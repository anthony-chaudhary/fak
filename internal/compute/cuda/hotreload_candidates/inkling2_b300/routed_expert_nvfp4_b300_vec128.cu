static __device__ __forceinline__ float b300_nv4_e2m1(unsigned int nib) {
  const float mag = (nib & 7u) == 0 ? 0.f :
      ((nib & 7u) == 1 ? 0.5f :
      ((nib & 7u) == 2 ? 1.0f :
      ((nib & 7u) == 3 ? 1.5f :
      ((nib & 7u) == 4 ? 2.0f :
      ((nib & 7u) == 5 ? 3.0f :
      ((nib & 7u) == 6 ? 4.0f : 6.0f))))));
  return (nib & 8u) ? -mag : mag;
}

static __device__ __forceinline__ float b300_nv4_e4m3(unsigned int b) {
  const unsigned int s = (b & 0x80u) << 24;
  const unsigned int e = (b >> 3) & 0xfu;
  const unsigned int m = b & 0x7u;
  if (e == 0) {
    if (m == 0) return __uint_as_float(s);
    return __uint_as_float(s) + (b & 0x80u ? -1.f : 1.f) * ((float)m * (1.0f / 512.0f));
  }
  if (e == 15 && m == 7) return 0.f;
  return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

static __device__ __forceinline__ float b300_nv4_bf16_rne(float v) {
  unsigned int u = __float_as_uint(v);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xffff0000u);
}

static __device__ __forceinline__ float b300_nv4_stage(const float *x, int i, int situW, double beta, double lb) {
  if (situW == 0) return x[i];
  if (i >= situW) return 0.f;
  const double g = (double)x[i];
  double u = (double)x[situW + i];
  const double a = beta * tanh(g / beta) * (1.0 / (1.0 + exp(-g)));
  if (u > lb) u = lb;
  if (u < -lb) u = -lb;
  return (float)(a * u);
}

extern "C" __global__ void __launch_bounds__(256)
k_routed_expert_gemv(const unsigned char *__restrict__ Packed, const unsigned char *__restrict__ Scales,
                     const int *__restrict__ ids, const float *__restrict__ X, int xStride,
                     float *__restrict__ Y, int rows, int in, const float *__restrict__ escale,
                     int situW, double beta, double lb) {
  extern __shared__ float xs[];
  __shared__ float lut[16];
  const int slot = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int o = blockIdx.x * (blockDim.x >> 5) + warp;
  const float *xg = X + (size_t)slot * xStride;
  for (int i = threadIdx.x; i < in; i += blockDim.x) {
    xs[i] = b300_nv4_bf16_rne(b300_nv4_stage(xg, i, situW, beta, lb));
  }
  if (threadIdx.x < 16) lut[threadIdx.x] = b300_nv4_e2m1(threadIdx.x);
  __syncthreads();
  if (o >= rows) return;

  const int nb = in >> 4;
  const size_t prow = (size_t)(in >> 1);
  const size_t row = (size_t)ids[slot] * rows + (size_t)o;
  const unsigned char *wrow = Packed + row * prow;
  const unsigned char *srow = Scales + row * (size_t)nb;
  float sum = 0.f;

  int b = lane * 2;
  for (; b + 1 < nb; b += 64) {
    const uint4 pk128 = __ldcs((const uint4 *)(wrow + (size_t)b * 8));
    const unsigned short sc16 = __ldcs((const unsigned short *)(srow + b));
    const unsigned int words[4] = {pk128.x, pk128.y, pk128.z, pk128.w};
    const float *xb0 = xs + b * 16;
    const float sc0 = b300_nv4_e4m3(sc16 & 0xffu);
    float acc0 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned int w = j < 4 ? words[0] : words[1];
      const unsigned int byte = (w >> (8 * (j & 3))) & 0xffu;
      acc0 = fmaf(lut[byte & 0xfu], xb0[j * 2], acc0);
      acc0 = fmaf(lut[byte >> 4], xb0[j * 2 + 1], acc0);
    }
    sum = fmaf(acc0, sc0, sum);

    const float *xb1 = xs + (b + 1) * 16;
    const float sc1 = b300_nv4_e4m3(sc16 >> 8);
    float acc1 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned int w = j < 4 ? words[2] : words[3];
      const unsigned int byte = (w >> (8 * (j & 3))) & 0xffu;
      acc1 = fmaf(lut[byte & 0xfu], xb1[j * 2], acc1);
      acc1 = fmaf(lut[byte >> 4], xb1[j * 2 + 1], acc1);
    }
    sum = fmaf(acc1, sc1, sum);
  }
  if (b < nb) {
    const uint2 pk = __ldcs((const uint2 *)(wrow + (size_t)b * 8));
    const float sc = b300_nv4_e4m3((unsigned int)__ldcs(srow + b));
    const float *xb = xs + b * 16;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned int w = j < 4 ? pk.x : pk.y;
      const unsigned int byte = (w >> (8 * (j & 3))) & 0xffu;
      acc = fmaf(lut[byte & 0xfu], xb[j * 2], acc);
      acc = fmaf(lut[byte >> 4], xb[j * 2 + 1], acc);
    }
    sum = fmaf(acc, sc, sum);
  }

#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
  if (lane == 0) {
    const float es = escale ? escale[ids[slot]] : 0.f;
    Y[(size_t)slot * rows + o] = escale ? __fmul_rn(sum, es) : sum;
  }
}
