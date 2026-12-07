#include <metal_stdlib>
using namespace metal;

struct SGMVSegmentDesc {
    int start;
    int len;
    int rank;
    float scale;
    uint64_t a_offset;
    uint64_t b_offset;
};

struct SGMVParams {
    int in_dim;
    int out_dim;
    int max_rank;
    int num_segments;
};

kernel void sgmv_shrink_f32(
    device float* tmp [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* a_pool [[buffer(2)]],
    device const SGMVSegmentDesc* segments [[buffer(3)]],
    constant SGMVParams& params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    int seg_idx = int(gid.z);
    if (seg_idx >= params.num_segments) {
        return;
    }
    SGMVSegmentDesc seg = segments[seg_idx];
    int local_row = int(gid.y);
    int r = int(gid.x);
    if (local_row >= seg.len || r >= seg.rank) {
        return;
    }
    int row = seg.start + local_row;
    device const float* x_row = x + row * params.in_dim;
    device const float* a_row = a_pool + seg.a_offset + r * params.in_dim;
    float acc = 0.0f;
    for (int i = 0; i < params.in_dim; ++i) {
        acc += a_row[i] * x_row[i];
    }
    tmp[row * params.max_rank + r] = acc * seg.scale;
}

kernel void sgmv_expand_f32(
    device float* y [[buffer(0)]],
    device const float* tmp [[buffer(1)]],
    device const float* b_pool [[buffer(2)]],
    device const SGMVSegmentDesc* segments [[buffer(3)]],
    constant SGMVParams& params [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    int seg_idx = int(gid.z);
    if (seg_idx >= params.num_segments) {
        return;
    }
    SGMVSegmentDesc seg = segments[seg_idx];
    int local_row = int(gid.y);
    int o = int(gid.x);
    if (local_row >= seg.len || o >= params.out_dim) {
        return;
    }
    int row = seg.start + local_row;
    device const float* tmp_row = tmp + row * params.max_rank;
    device const float* b_row = b_pool + seg.b_offset + o * seg.rank;
    float acc = 0.0f;
    for (int r = 0; r < seg.rank; ++r) {
        acc += b_row[r] * tmp_row[r];
    }
    y[row * params.out_dim + o] += acc;
}
