// v41_prefill_dequant.cuh - whole-matrix IQ1_M / IQ2_XXS / IQ2_XS dequant to fp16 for the
// DS4.1 batched prefill GEMM (ticket ds41-prefill-gemm-20261202).
//
// Included after iq_gemv.cuh in the canonical CUDA TU (cuda_kernels.cu): the grid and sign
// tables (fcuda_iq2xxs_grid, fcuda_iq2xs_grid, fcuda_ksigns_iq2xs, fcuda_iq1s_grid_gpu) and
// FCUDA_IQ1M_DELTA are shared with the decode GEMVs, not duplicated here. Each lane decode is
// the same arithmetic as the lane of k_iq2xxs_gemv / k_iq2xs_gemv / k_iq1m_gemv, in the same
// order, so every dequantized weight is the f32 value the GEMV multiplies by x, rounded once
// to fp16 with round-to-nearest-even. No FMA appears on the decode path.
//
// Layout: W is the verbatim GGUF super-block stream of a [out, in] matrix (in % 256 == 0),
// row-major by output row, nsb = in / 256 super-blocks per row. Y is [out, in] fp16, row-major.
// One warp per super-block; lane L writes weights 8*L .. 8*L+7 of its super-block, the same
// lane-to-weight split as the GEMV kernels.
//
// fmt: 0 = IQ2_XXS (66 B / 256), 1 = IQ2_XS (74 B / 256), 2 = IQ1_M (56 B / 256).

#ifndef FAK_V41_PREFILL_DEQUANT_CUH
#define FAK_V41_PREFILL_DEQUANT_CUH

#include <cuda_fp16.h>

// Per-lane decode: writes 8 fp16 weights of one super-block (lane*8 .. lane*8+7).
__device__ __forceinline__ void fcuda_v41pd_iq2xxs_lane(const unsigned char *blk, int lane, __half *dst) {
  const int ib32 = lane >> 2, l = lane & 3;
  const unsigned short *qs = (const unsigned short *)(blk + 2);
  const float d = __half2float(*(const __half *)blk);
  const unsigned char gidx = blk[2 + 8 * ib32 + l];
  const unsigned int aux1 = (unsigned int)qs[4 * ib32 + 2] | ((unsigned int)qs[4 * ib32 + 3] << 16);
  const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
  const unsigned char signs = fcuda_ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
  const unsigned long long grid = fcuda_iq2xxs_grid[gidx];
  const unsigned int lo = (unsigned int)grid, hi = (unsigned int)(grid >> 32);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned int byte = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xffu;
    float v = (float)byte;
    v = (signs & (1u << j)) ? -v : v;
    dst[j] = __float2half_rn(db * v);
  }
}

__device__ __forceinline__ void fcuda_v41pd_iq2xs_lane(const unsigned char *blk, int lane, __half *dst) {
  const int ib32 = lane >> 2, l = lane & 3;
  const float d = __half2float(*(const __half *)blk);
  const unsigned short q = ((const unsigned short *)(blk + 2))[4 * ib32 + l];
  const unsigned char sc = blk[66 + ib32];
  const float db = d * (0.5f + (float)(l < 2 ? (sc & 0x0f) : (sc >> 4))) * 0.25f;
  const unsigned long long grid = fcuda_iq2xs_grid[q & 511];
  const unsigned char signs = fcuda_ksigns_iq2xs[q >> 9];
  const unsigned int lo = (unsigned int)grid, hi = (unsigned int)(grid >> 32);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned int byte = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 0xffu;
    float v = (float)byte;
    v = (signs & (1u << j)) ? -v : v;
    dst[j] = __float2half_rn(db * v);
  }
}

__device__ __forceinline__ void fcuda_v41pd_iq1m_lane(const unsigned char *blk, int lane, __half *dst) {
  const int ib = lane >> 2, il = lane & 3;
  const unsigned char *qs = blk, *qh = blk + 32;
  const unsigned short *sc = (const unsigned short *)(blk + 48);
  const unsigned short scale = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
  const int ib16 = 2 * ib + il / 2;
  const float d = __half2float(__ushort_as_half(scale)) * (float)(2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
  const float delta = qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1.f - FCUDA_IQ1M_DELTA : -1.f + FCUDA_IQ1M_DELTA;
  unsigned int grid32[2];
  grid32[0] = fcuda_iq1s_grid_gpu[qs[4 * ib + il] | (((qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
  grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
  grid32[0] &= 0x0f0f0f0f;
  const signed char *q = (const signed char *)grid32;
#pragma unroll
  for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(d * ((float)q[j] + delta));
}

// One warp per super-block. warp index = row * nsb + sb, so the output of a super-block is the
// contiguous 256-element run Y[warp * 256 ..].
template <int FMT>
__global__ void k_v41pd_dequant(const unsigned char *W, __half *Y, long long nsb_total) {
  const long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= nsb_total) return;
  const unsigned char *blk = W + (size_t)warp * (FMT == 0 ? 66 : (FMT == 1 ? 74 : 56));
  __half *dst = Y + (size_t)warp * 256 + 8 * lane;
  if (FMT == 0) fcuda_v41pd_iq2xxs_lane(blk, lane, dst);
  else if (FMT == 1) fcuda_v41pd_iq2xs_lane(blk, lane, dst);
  else fcuda_v41pd_iq1m_lane(blk, lane, dst);
}

// fcuda_v41_prefill_dequant_fp16: dequantize a resident [out, in] IQ matrix into the fp16
// scratch dY ([out, in] row-major). Returns 0 on launch, 1 when the geometry or fmt is refused
// (nothing launched), else the cudaGetLastError() code of the launch.
extern "C" int fcuda_v41_prefill_dequant_fp16(int fmt, const unsigned char *dW, unsigned short *dY, int out, int in) {
  if (!dW || !dY || out <= 0 || in <= 0 || in % 256 != 0 || fmt < 0 || fmt > 2) return 1;
  const long long nsb_total = (long long)out * (in / 256);
  const int threads = 256;  // 8 warps per block, one super-block per warp
  const long long blocks = (nsb_total * 32 + threads - 1) / threads;
  __half *hY = (__half *)dY;
  if (fmt == 0) {
    FCUDA_TS("k_v41pd_dequant", (unsigned int)blocks, k_v41pd_dequant<0><<<(unsigned int)blocks, threads, 0, g_stream>>>(dW, hY, nsb_total));
  } else if (fmt == 1) {
    FCUDA_TS("k_v41pd_dequant", (unsigned int)blocks, k_v41pd_dequant<1><<<(unsigned int)blocks, threads, 0, g_stream>>>(dW, hY, nsb_total));
  } else {
    FCUDA_TS("k_v41pd_dequant", (unsigned int)blocks, k_v41pd_dequant<2><<<(unsigned int)blocks, threads, 0, g_stream>>>(dW, hY, nsb_total));
  }
  return (int)cudaGetLastError();
}

// fcuda_v41_prefill_gemm_panel: one projection of the batched routed-expert prefill panel.
// Y[P,out] (f32) = X[P,in] (f32) @ W[out,in]^T, with W the resident IQ matrix. W is dequantized to
// a fp16 scratch (fcuda_v41_prefill_dequant_fp16), then fcuda_matmul_f16 (quant_matmul.cuh) runs
// the row-major HGEMM: X is narrowed to fp16, cublasGemmEx accumulates in F32 and writes f32 Y.
// Included after quant_matmul.cuh in the canonical TU, so fcuda_matmul_f16 is already defined.
// Returns 0 on success, 1 for refused arguments (nothing launched), 2 when the scratch allocation
// fails, 3 + the dequant launch error code, else 100 + the cublasStatus_t of a failed HGEMM (Y is
// then NOT written and must not be consumed). The scratch is released before return; cudaFree
// synchronizes with the stream, so the GEMM has finished reading it.
extern "C" int fcuda_v41_prefill_gemm_panel(int fmt, const unsigned char *dW, const float *dX, float *dY,
                                            int out, int in, int P) {
  if (!dW || !dX || !dY || out <= 0 || in <= 0 || P <= 0 || in % 256 != 0 || fmt < 0 || fmt > 2) return 1;
  __half *dWh = (__half *)fcuda_malloc((size_t)out * (size_t)in * sizeof(__half));
  if (!dWh) return 2;
  const int rc = fcuda_v41_prefill_dequant_fp16(fmt, dW, (unsigned short *)dWh, out, in);
  if (rc != 0) {
    fcuda_free(dWh);
    return 3 + rc;
  }
  const int gs = fcuda_matmul_f16_status(dWh, dX, dY, out, in, P, 0);
  fcuda_free(dWh);
  return gs == 0 ? 0 : 100 + gs;
}

#endif  // FAK_V41_PREFILL_DEQUANT_CUH
