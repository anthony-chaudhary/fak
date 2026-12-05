#ifndef FAK_CUDA_CASCADE_CGO_H
#define FAK_CUDA_CASCADE_CGO_H

#include <stdint.h>
#include "cuda_backend.h"

int fcuda_cascade_attend_f32(
    const float *q, const float *sinks, const float *prefKC, const float *prefVC,
    const float *sufKC, const float *sufVC, float *partOut, float *partML,
    float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
    int valueDim, int window, int prefLen, int sufCap, float scale,
    int hasSink, int C);

int fcuda_cascade_attend_f16(
    const float *q, const float *sinks, const void *prefKC, const void *prefVC,
    const void *sufKC, const void *sufVC, float *partOut, float *partML,
    float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
    int valueDim, int window, int prefLen, int sufCap, float scale,
    int hasSink, int C);

int fcuda_cascade_attend_mma_f16(
    const float *q, const float *sinks, const void *prefKC, const void *prefVC,
    const void *sufKC, const void *sufVC, float *partOut, float *partML,
    float *out, const int32_t *positions, int heads, int kvHeads, int keyDim,
    int valueDim, int window, int prefLen, int sufCap, float scale,
    int hasSink, int C);

int fcuda_cascade_2d_attend_fp8(
    const float *q, const float *prefK, const float *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    const float *sufScaleK, const float *sufScaleV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);

int fcuda_cascade_2d_attend_q8_0(
    const float *q, const float *prefK, const float *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);

int fcuda_cascade_2d_attend_pref_f16(
    const float *q, const void *prefK, const void *prefV,
    const uint8_t *sufK, const uint8_t *sufV,
    const float *sufScaleK, const float *sufScaleV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);

int fcuda_cascade_2d_attend_pref_fp8(
    const float *q, const uint8_t *prefK, const uint8_t *prefV,
    const float *prefScaleK, const float *prefScaleV,
    const uint8_t *sufK, const uint8_t *sufV,
    const float *sufScaleK, const float *sufScaleV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);

int fcuda_cascade_2d_attend_pref_nvfp4(
    const float *q, const uint8_t *prefK, const uint8_t *prefV,
    const float *prefScaleK, const float *prefScaleV,
    const uint8_t *sufK, const uint8_t *sufV,
    const float *sufScaleK, const float *sufScaleV,
    float *partOut, float *partML, float *out,
    int C, int P, int S, int heads, int kvHeads, int headDim,
    int bm, int nSplits, float scale, void *stream);

#endif
