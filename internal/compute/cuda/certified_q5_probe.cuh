// Include after q56k_mmq.cuh in the compiler-only diagnostic.
extern "C" int fcuda_certified_q5_dump_q8_1(const float *x, void *out, int in, int p) {
  using namespace fak_q56k_mmq;
  if (!x || !out || in < QK_K || in % QK_K || p < FAK_Q56K_MMQ_MIN_COLS) return -1;
  const int64_t padded = FAK_Q56K_MMQ_PAD((int64_t)in, MATRIX_ROW_PADDING);
  const dim3 grid(p, padded / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ), 1);
  FCUDA_TS("k_ink2_cert_q5_quantize", grid,
      quantize_mmq_q8_1<5><<<grid, CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 0, g_stream>>>(x, out, in, in, padded, p));
  return (int)cudaGetLastError();
}
