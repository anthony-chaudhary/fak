#pragma once

#include <stdint.h>

namespace fak {
namespace lora {

struct SGMVSegmentDesc {
    int32_t start;
    int32_t len;
    int32_t rank;
    float scale;
    const float* a_ptr;
    const float* b_ptr;
};

__global__ void sgmv_shrink_f32_kernel(
    float* __restrict__ tmp,
    const float* __restrict__ x,
    const SGMVSegmentDesc* __restrict__ segments,
    int32_t num_segments,
    int32_t in_dim,
    int32_t max_rank) {
    int32_t seg_idx = blockIdx.y;
    if (seg_idx >= num_segments) {
        return;
    }
    const SGMVSegmentDesc seg = segments[seg_idx];
    int32_t local_row = blockIdx.x;
    if (local_row >= seg.len) {
        return;
    }
    int32_t r = threadIdx.x;
    if (r >= seg.rank) {
        return;
    }
    int32_t row = seg.start + local_row;
    const float* x_row = x + row * in_dim;
    const float* a_row = seg.a_ptr + r * in_dim;
    float acc = 0.0f;
    for (int32_t i = 0; i < in_dim; ++i) {
        acc += a_row[i] * x_row[i];
    }
    tmp[row * max_rank + r] = acc * seg.scale;
}

__global__ void sgmv_expand_f32_kernel(
    float* __restrict__ y,
    const float* __restrict__ tmp,
    const SGMVSegmentDesc* __restrict__ segments,
    int32_t num_segments,
    int32_t out_dim,
    int32_t max_rank) {
    int32_t seg_idx = blockIdx.y;
    if (seg_idx >= num_segments) {
        return;
    }
    const SGMVSegmentDesc seg = segments[seg_idx];
    int32_t local_row = blockIdx.x;
    if (local_row >= seg.len) {
        return;
    }
    int32_t o = threadIdx.x + blockIdx.z * blockDim.x;
    if (o >= out_dim) {
        return;
    }
    int32_t row = seg.start + local_row;
    const float* tmp_row = tmp + row * max_rank;
    const float* b_row = seg.b_ptr + o * seg.rank;
    float acc = 0.0f;
    for (int32_t r = 0; r < seg.rank; ++r) {
        acc += b_row[r] * tmp_row[r];
    }
    y[row * out_dim + o] += acc;
}

}  // namespace lora
}  // namespace fak
