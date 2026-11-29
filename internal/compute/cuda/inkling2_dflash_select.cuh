// Included after inkling2_dspark_markov.cuh. DFlash2 keeps k entries per
// slice, so the merged top k is exact even when all winners share a slice.

static __device__ __forceinline__ float ink2df_select_bf16(unsigned short word) {
  return __uint_as_float((unsigned int)word << 16);
}

__global__ void __launch_bounds__(256) k_ink2df_select_chain(
    const float *logits, int rows, int rowStride, int vocab, int k,
    const int *shortlist, const int *badSlices, const float *proj,
    const unsigned short *pred, const unsigned short *succ, int rank,
    const int *anchor, float softcap, int *path, int *cand) {
  ink2_pdl_enter();
  const int lane = threadIdx.x;
  __shared__ int predecessor;
  __shared__ float edge[256], scores[16];
  if (lane == 0) predecessor = (int)min((unsigned int)*anchor, (unsigned int)(vocab - 1));
  __syncthreads();

  for (int row = 0; row < rows; ++row) {
    const size_t listAt = (size_t)row * k;
    const int token = lane < k ? shortlist[listAt + lane] : 0;
    bool bad = lane < INK2D_TOPM_SLICES && badSlices[(size_t)row * INK2D_TOPM_SLICES + lane] != 0;
    if (lane < rank) {
      const float p = ink2df_select_bf16(pred[(size_t)predecessor * rank + lane]);
      edge[lane] = __fmul_rn(p, proj[(size_t)row * rank + lane]);
    }
    __syncthreads();
    if (lane < k) {
      const unsigned short *q = succ + (size_t)token * rank;
      float correction = 0.0f;
      // Match the Go reference: accumulate correction before adding the unary.
      for (int i = 0; i < rank; ++i) {
        correction = __fadd_rn(correction, __fmul_rn(edge[i], ink2df_select_bf16(q[i])));
      }
      const float score = __fadd_rn(logits[(size_t)row * rowStride + token], correction);
      bad = bad || !isfinite(score);
      scores[lane] = softcap > 0.0f
          ? __fmul_rn(softcap, (float)tanh((double)__fdiv_rn(score, softcap))) : score;
    }
    if (__syncthreads_or(bad)) {
      for (int remaining = row; remaining < rows; ++remaining) {
        if (lane == 0) path[remaining] = -1;
        if (cand && lane < k) cand[(size_t)remaining * k + lane] = -1;
      }
      return;
    }

    if (cand && lane < k) cand[listAt + lane] = token;
    if (lane == 0) {
      int best = 0;
      for (int i = 1; i < k; ++i) {
        if (scores[i] > scores[best]) best = i;
      }
      predecessor = shortlist[listAt + best];
      path[row] = predecessor;
    }
    __syncthreads();
  }
}

extern "C" int fcuda_ink2df_select(
    const float *logits, int rows, int rowStride, int vocab, int k, const float *proj,
    const unsigned short *pred, const unsigned short *succ, int rank, const int *anchor,
    float softcap, float *scratch, int *path, int *cand) {
  if (!logits || !proj || !pred || !succ || !anchor || !scratch || !path || rows < 1 || rows > 7 ||
      k < 1 || k > 16 || vocab < k || rowStride < vocab || vocab > INK2D_TOPM_SLICES * 64 * 256 ||
      rank < 1 || rank > 256 || !isfinite(softcap) || softcap < 0.0f) {
    return (int)cudaErrorInvalidValue;
  }
  const size_t part = (size_t)rows * INK2D_TOPM_SLICES * k;
  float *values = scratch;
  int *ids = reinterpret_cast<int *>(scratch + part);
  int *shortlist = ids + part;
  int *badSlices = shortlist + rows * k;
  const dim3 grid(INK2D_TOPM_SLICES, rows);
  FCUDA_TS("k_ink2d_topm_slice", grid,
           k_ink2d_topm_slice<true><<<grid, 256, 0, g_stream>>>(logits, rowStride, vocab, k, values, ids, badSlices));
  FCUDA_TS("k_ink2d_topm_merge", rows,
           k_ink2d_topm_merge<<<rows, 256, 0, g_stream>>>(values, ids, k, k, shortlist));
  FCUDA_TS("k_ink2df_select_chain", 1,
           k_ink2df_select_chain<<<1, 256, 0, g_stream>>>(logits, rows, rowStride, vocab, k,
               shortlist, badSlices, proj, pred, succ, rank, anchor, softcap, path, cand));
  return ink2_last_error();
}

