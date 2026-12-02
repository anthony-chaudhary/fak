//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// cuda_v41_prefill_routed.go -- Go side of the fused device routed MoE for one DS4.1 prefill layer
// (cuda/v41_prefill_routed.cuh, ticket ds41-prefill-gemm-20261202 step 5). One call per layer replaces
// the per-projection round trips: gather, gate/up HGEMM, SwiGLU, down HGEMM and the weighted scatter
// all run on g_stream over the staged blob of the layer's used experts.
//
// Per-layer protocol:
//
//	reserve once:  V41PrefillRoutedReserve(maxTokens, H, I)     // also reserve the stage ring
//	grouping:      g := V41BuildRoutedGroupsBounded(perToken, T, E)
//	upload:        rowsF, weightsF := device F32 tensors of g.Rows, g.Weights (uploaded once per layer)
//	compute:       tk := V41PrefillStageUpload(blob)            // blob = U experts x (gate|up|down)
//	               y, err := V41PrefillRoutedLayer(tk, dt, H, I, T, E, x, rowsF, weightsF, g, limit)
//	               if err == ErrV41PrefillFP16Fallback { run the per-projection f32 arm for this layer }
//	               V41PrefillStageRelease(&tk)
//
// The expert blob order is g.Experts (ascending id); the caller packs the raw bytes in that order.

// V41PrefillRoutedReserve reserves the routed scratch for up to tokens rows of an H x I layer. It is
// all-or-nothing and idempotent for the same geometry. The stage ring must be reserved separately.
func (c *cudaBackend) V41PrefillRoutedReserve(tokens, H, I int) error {
	if tokens <= 0 || H <= 0 || I <= 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill routed reserve refused tokens=%d H=%d I=%d", tokens, H, I)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_v41_routed_reserve(C.int(tokens), C.int(H), C.int(I)); rc != 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill routed reserve failed (code %d)", int(rc))
	}
	return nil
}

// V41PrefillRoutedLayer runs the routed MoE of one layer over the staged blob named by t and returns a
// caller-owned device F32 tensor [T, H] holding the weighted sum of each token's routed experts. x is
// the layer's normalized hidden rows [T, H] (F32, device). rowsF and weightsF are the device F32
// tensors of groups.Rows and groups.Weights. E is the model's routed expert count. Every host-side
// precondition is checked by V41CheckRoutedLayer before any device work. The blob must hold
// len(groups.Experts) experts packed as gate [I,H], up [I,H], down [H,I] raw bytes.
//
// If the fp16 range guard trips (any |x| or SwiGLU activation above V41PrefillFP16Bound), the output is
// discarded, the fallback counter is incremented, and ErrV41PrefillFP16Fallback is returned so the caller
// runs the per-projection f32 arm for this layer.
func (c *cudaBackend) V41PrefillRoutedLayer(t V41PrefillStageTicket, dt Dtype, H, I, T, E int, x, rowsF, weightsF Tensor, groups V41RoutedGroups, limit float32) (Tensor, error) {
	return c.v41PrefillRoutedLayerCall(false, t, dt, H, I, T, E, x, rowsF, weightsF, groups, limit)
}

// V41PrefillRoutedGroupedReserve reserves the grouped routed scratch (cuda/v41_prefill_routed_grouped.cuh)
// for up to tokens rows, E blob experts and an H x I layer. slabBytes bounds the fp16 weight slab of one
// projection; it must hold at least one expert. The per-expert scratch (V41PrefillRoutedReserve) and the
// stage ring must be reserved separately. All or nothing; idempotent for the same geometry.
func (c *cudaBackend) V41PrefillRoutedGroupedReserve(tokens, E, H, I, slabBytes int) error {
	if tokens <= 0 || E <= 0 || H <= 0 || I <= 0 || slabBytes <= 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill grouped routed reserve refused tokens=%d E=%d H=%d I=%d slab=%d", tokens, E, H, I, slabBytes)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if rc := C.fcuda_v41_routed_grouped_reserve(C.int(tokens), C.int(E), C.int(H), C.int(I), C.size_t(slabBytes)); rc != 0 {
		return fmt.Errorf("compute: cuda V4.1 prefill grouped routed reserve failed (code %d)", int(rc))
	}
	return nil
}

// V41PrefillRoutedLayerGrouped is V41PrefillRoutedLayer with the used experts bucketed by padded row count
// and batched (one dequant launch and one strided-batched HGEMM per projection per chunk). The host checks,
// the blob contract, the output and the fp16 fallback are identical. Output is not bit-identical to the
// per-expert entry; the scatter sums with atomicAdd.
func (c *cudaBackend) V41PrefillRoutedLayerGrouped(t V41PrefillStageTicket, dt Dtype, H, I, T, E int, x, rowsF, weightsF Tensor, groups V41RoutedGroups, limit float32) (Tensor, error) {
	return c.v41PrefillRoutedLayerCall(true, t, dt, H, I, T, E, x, rowsF, weightsF, groups, limit)
}

func (c *cudaBackend) v41PrefillRoutedLayerCall(grouped bool, t V41PrefillStageTicket, dt Dtype, H, I, T, E int, x, rowsF, weightsF Tensor, groups V41RoutedGroups, limit float32) (Tensor, error) {
	if !t.live {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill routed layer refused dead ticket")
	}
	fmtCode, err := cudaV41PrefillDequantFmt(dt)
	if err != nil {
		return Tensor{}, err
	}
	gb, err := cudaV41PrefillRawBytes(dt, I, H)
	if err != nil {
		return Tensor{}, err
	}
	db, err := cudaV41PrefillRawBytes(dt, H, I)
	if err != nil {
		return Tensor{}, err
	}
	if x.Dtype != F32 || rowsF.Dtype != F32 || weightsF.Dtype != F32 {
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill routed layer refused non-f32 operands")
	}
	stride := 2*gb + db
	geo := V41RoutedGeometry{
		T: T, H: H, I: I, E: E,
		XLen:         x.Numel(),
		RowsLen:      rowsF.Numel(),
		WeightsLen:   weightsF.Numel(),
		BlobBytes:    t.bytes,
		ExpertStride: stride,
	}
	if err := V41CheckRoutedLayer(groups, geo); err != nil {
		return Tensor{}, err
	}
	U := len(groups.Experts)
	P := len(groups.Rows)
	cudaMu.Lock()
	defer cudaMu.Unlock()
	y, _ := c.devTr([]int{T * H}, F32)
	var rc C.int
	if grouped {
		rc = C.fcuda_v41_prefill_routed_layer_grouped(
			C.int(t.slot), C.ulonglong(t.gen), C.int(fmtCode),
			c.cf(x), c.cf(rowsF), c.cf(weightsF),
			(*C.int)(unsafe.Pointer(&groups.GroupOff[0])),
			C.int(U), C.int(H), C.int(I), C.int(T), C.float(limit), c.cf(y))
	} else {
		rc = C.fcuda_v41_prefill_routed_layer(
			C.int(t.slot), C.ulonglong(t.gen), C.int(fmtCode),
			c.cf(x), c.cf(rowsF), c.cf(weightsF),
			(*C.int)(unsafe.Pointer(&groups.GroupOff[0])),
			C.int(U), C.int(H), C.int(I), C.int(T), C.float(limit), c.cf(y))
	}
	switch {
	case rc == 0:
	case rc == 5:
		cudaV41StageStats.RoutedFP16Fallbacks++
		return Tensor{}, ErrV41PrefillFP16Fallback
	default:
		return Tensor{}, fmt.Errorf("compute: cuda V4.1 prefill routed layer refused (code %d, P=%d)", int(rc), P)
	}
	cudaV41StageStats.Panels++
	return y, nil
}
