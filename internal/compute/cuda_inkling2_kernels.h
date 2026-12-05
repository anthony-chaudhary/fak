#ifndef FAK_CUDA_INKLING2_KERNELS_H
#define FAK_CUDA_INKLING2_KERNELS_H
/* ABI prototypes for the certified Q5_K head, the DFlash2 draft/verify kernels and the
 * packed verify GEMVs. Their extern "C" definitions live in the device units under
 * internal/compute/cuda/ (certified_q5_*.cuh, inkling2_dflash_*.cuh, inkling2_verify_*.cuh,
 * inkling2_q8_packed.cuh, inkling2_kquant_packed.cuh, inkling2_loop.cuh,
 * inkling2_conv_fast_log_batch.cuh), which cuda_kernels.cu includes. tools/cuda_abi_parity.py
 * enrolls this header so every exported seam symbol is declared in an ABI header. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "cuda/certified_q5_prepared.h"
#ifdef __cplusplus
extern "C" {
#endif

/* certified Q5_K head (cuda/certified_q5_*.cuh) */
int fcuda_certified_q5_dense_fallback(const unsigned char *w, const float *x, const int *winner, int *plan,
    unsigned long long *partial, int *dst, float *raw, int in, int vocab_stride, int active, int rows, float cap);
int fcuda_certified_q5_dump_q8_1(const float *x, void *out, int in, int p);
int fcuda_certified_q5_filter(const float *x, const void *ds4, const float *approx, const float *w, float *xn,
    unsigned int *best, unsigned int *cut, int *ids, int *counts, int rows, int capacity, float cap);
int fcuda_certified_q5_filter_tiled(const float *x, const void *ds4, const float *approx, const float *w, float *xn,
    unsigned int *best, unsigned int *cut, unsigned int *tileMax, int *ids, int *counts, int rows, int capacity,
    float cap);
int fcuda_certified_q5_rescore(const unsigned char *w, const float *x, const int *ids, const int *counts,
    int *winners, float *raw, int in, int rows, int stride, int active_vocab, float cap);
int fcuda_certified_q5_weight_norms(const unsigned char *w, float *out);

/* inkling2 loop attention (cuda/inkling2_loop.cuh) */
int fcuda_ink2_attend_packed(const float *q, const float *r, const float *sinks, const float *relBias,
    const float *kcache, const float *vcache, double *scores, float *out, const float *meta, int heads, int kvHeads,
    int headDim, int relLen, int extent, int window, int cap, float scale, const long long *st, int n, int packed_tree);
int fcuda_ink2_combine_conv_seq(const float *down, const float *wts, int k, const float *w, float *hist,
    float *out, const float *resid, int n, int kn, float norm, const long long *st, int C);
int fcuda_ink2_qkv_post_fp8_seq(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, float *kscale, float *vscale, int *overflow,
    const float *meta, int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip,
    float eps, int global, float alpha, float floorTok, int cap, const float *const *conv,
    float kNorm, float vNorm, int kn, const long long *st, int C);
int fcuda_ink2_attend_fp8_seq(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const float *kscale, const float *vscale,
    double *scores, float *out, const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale, const long long *st, int C);
int fcuda_ink2_qkv_post_nvfp4_seq(float *q, float *r, const float *k, const float *v, const float *qclip,
    const float *rclip, uint8_t *kcache, uint8_t *vcache, uint8_t *kscale, uint8_t *vscale, int *overflow,
    const float *meta, int heads, int kvHeads, int headDim, int relLen, float qkClip, float relClip,
    float eps, int global, float alpha, float floorTok, int cap, const float *const *conv,
    float kNorm, float vNorm, int kn, const long long *st, int C);
int fcuda_ink2_attend_nvfp4_seq(const float *q, const float *r, const float *sinks, const float *relBias,
    const uint8_t *kcache, const uint8_t *vcache, const uint8_t *kscale, const uint8_t *vscale,
    double *scores, float *out, const float *meta, int heads, int kvHeads, int headDim, int relLen,
    int extent, int window, int cap, float scale, const long long *st, int C);

/* inkling2 batched conv journal (cuda/inkling2_conv_fast_log_batch.cuh) */
int fcuda_ink2p_conv_fast_log_batch(const float *x, const float *w, const float *dyn, float *hist, float *journal,
    float *out, const float *resid, int n, int heads, int kn, float norm, int T, int C, size_t hist_stride,
    size_t log_stride);

/* DFlash2 draft ops (cuda/inkling2_dflash_*.cuh) */
int fcuda_ink2df_conv_two(const float *x, const float *dyn, const uint16_t *base, const float *resid, float *out,
    int rows, int hidden, int group, int side);
int fcuda_ink2df_linear_batch_tc(const float *const *x, const uint16_t *weights, float *const *y, int lanes,
    int rows_per_lane, int out_rows, int in_cols);
int fcuda_ink2df_linear_pair(const float *xa, const float *xb, const uint16_t *weights, float *ya, float *yb,
    int rows, int cols, int na, int nb);
int fcuda_ink2df_linear_quad(const float *x0, const float *x1, const float *x2, const float *x3,
    const uint16_t *weights, float *y0, float *y1, float *y2, float *y3, int rows, int cols);
int fcuda_ink2df_linear_rows(const float *x0, const float *x1, const float *x2, const float *x3,
    const uint16_t *weights, float *out, int rows, int cols, int n, int segments);
int fcuda_ink2df_pack_paths(const int32_t *const *src, const int *depths, int lanes, int32_t *dst);
int fcuda_ink2df_pack_rows(const float *const *src, const int *row_cnt, int lanes, float *dst, int cols);
int fcuda_ink2df_select(const float *logits, int rows, int rowStride, int vocab, int k, const float *proj,
    const unsigned short *pred, const unsigned short *succ, int rank, const int *anchor, float softcap,
    float *scratch, int *path, int *cand);

/* packed verify GEMVs (cuda/inkling2_verify_f32_packed.cuh, inkling2_kquant_packed.cuh, inkling2_q8_packed.cuh) */
int fcuda_ink2v_f32_cublas(const float *W, const float *X, float *Y, int rows, int cols, int T);
int fcuda_ink2v_f32_packed(const float *W, const float *X, float *Y, int rows, int cols, int T);
int fcuda_ink2v_kquant_packed(const uint8_t *w, const float *x, float *y, int out, int in, int rows, int kind,
    int wide);
int fcuda_ink2v_q8_packed(const int8_t *W, const float *Wscale, const float *X, void *q, int quantize, float *Y,
    int out, int in, int rows, int block);

int fcuda_ink2_k2v1_prefetch_score(const float *q, const uint32_t *kcache, const float *kscale, float *scores,
    const float *meta, int heads, int kvHeads, int headDim, int extent, int cap, float scale);
int fcuda_ink2_k2v1_attend(const float *q, const float *sinks, const uint32_t *kcache, const uint32_t *vcache,
    const float *kscale, const float *vscale, float *out, const float *meta, int heads, int kvHeads, int headDim,
    int extent, int cap, float scale);

#ifdef __cplusplus
}
#endif
#endif
