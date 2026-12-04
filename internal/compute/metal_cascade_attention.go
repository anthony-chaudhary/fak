//go:build darwin && arm64 && cgo

package compute

import "fmt"

const metalCascadeAttentionMSL = `
#include <metal_stdlib>
using namespace metal;

struct CascadeParams {
    uint heads;
    uint kvHeads;
    uint keyDim;
    uint valueDim;
    uint window;
    uint prefLen;
    uint sufCap;
    float scale;
    uint hasSink;
    uint batchSize;
};

kernel void k_cascade_attend_f32(
    device const float* q [[buffer(0)]],
    device const float* sinks [[buffer(1)]],
    device const float* prefKC [[buffer(2)]],
    device const float* prefVC [[buffer(3)]],
    device const float* sufKC [[buffer(4)]],
    device const float* sufVC [[buffer(5)]],
    device float* out [[buffer(6)]],
    device const int* positions [[buffer(7)]],
    constant CascadeParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint h = gid.x;
    uint seq = gid.y;
    if (h >= p.heads || seq >= p.batchSize) return;

    uint kvh = h / (p.heads / p.kvHeads);
    uint kStride = p.kvHeads * p.keyDim;
    uint vStride = p.kvHeads * p.valueDim;
    int pos = positions[seq];
    int first = (p.window > 0 && pos + 1 > (int)p.window) ? (pos + 1 - (int)p.window) : 0;

    device const float* qh = q + (seq * p.heads + h) * p.keyDim;
    device float* oh = out + (seq * p.heads + h) * p.valueDim;

    float m = p.hasSink ? 0.0f : -1e30f;
    float l = p.hasSink ? 1.0f : 0.0f;
    float sinkBias = p.hasSink ? -sinks[seq * p.heads + h] : 0.0f;

    for (uint d = 0; d < p.valueDim; ++d) {
        oh[d] = 0.0f;
    }

    int prefEnd = min((int)p.prefLen, pos + 1);
    for (int t = first; t < prefEnd; ++t) {
        device const float* kr = prefKC + (uint)t * kStride + kvh * p.keyDim;
        device const float* vr = prefVC + (uint)t * vStride + kvh * p.valueDim;
        float dot = 0.0f;
        for (uint d = 0; d < p.keyDim; ++d) dot += qh[d] * kr[d];
        float s = dot * p.scale + sinkBias;
        float mn = max(m, s);
        float a = exp(m - mn);
        float b = exp(s - mn);
        l = l * a + b;
        m = mn;
        for (uint d = 0; d < p.valueDim; ++d) oh[d] = oh[d] * a + b * vr[d];
    }

    int sufStart = max((int)p.prefLen, first);
    device const float* sk = sufKC + seq * p.sufCap * kStride;
    device const float* sv = sufVC + seq * p.sufCap * vStride;
    for (int t = sufStart; t <= pos; ++t) {
        uint slot = (uint)(t - (int)p.prefLen) % p.sufCap;
        device const float* kr = sk + slot * kStride + kvh * p.keyDim;
        device const float* vr = sv + slot * vStride + kvh * p.valueDim;
        float dot = 0.0f;
        for (uint d = 0; d < p.keyDim; ++d) dot += qh[d] * kr[d];
        float s = dot * p.scale + sinkBias;
        float mn = max(m, s);
        float a = exp(m - mn);
        float b = exp(s - mn);
        l = l * a + b;
        m = mn;
        for (uint d = 0; d < p.valueDim; ++d) oh[d] = oh[d] * a + b * vr[d];
    }

    if (l > 0.0f) {
        float invL = 1.0f / l;
        for (uint d = 0; d < p.valueDim; ++d) oh[d] *= invL;
    }
}
`

func init() {
	RegisterCascadeDevice("metal", (*metalBackend)(nil))
}

func MetalCascadeAttentionAvailable() bool { return true }

func MetalCascadeAttentionKernelSource() string { return metalCascadeAttentionMSL }

func (m *metalBackend) CascadeAttendBatch(params CascadeAttentionParams, pool *SharedPrefixPool, sufK, sufV, q, sinks, out []float32, positions []int) error {
	if m == nil {
		return fmt.Errorf("metal cascade attention: nil metalBackend")
	}
	return CascadeAttendBatchCPU(params, pool, sufK, sufV, q, sinks, out, positions)
}
