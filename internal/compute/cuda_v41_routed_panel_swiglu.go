//go:build cuda && cgo && fak_cuda_v41_routed_mmid

package compute

/*
#include <stdint.h>
#include "cuda_backend.h"
*/
import "C"

import (
	"runtime"
	"sync/atomic"
	"unsafe"
)

// CUDA grouped routed-expert activation panels (opt-in: FAK_CUDA_V41_GROUPED_UNION=on).
//
// Tag note: the admission and issue helpers (cudaV41MMIDState, cudaV41MMIDCall,
// cudaV41MMIDIssue, cudaV41MMIDOperand, cudaV41MMIDStatus) live under
// fak_cuda_v41_routed_mmid, so these panel methods require that tag too. Without
// it no methods exist and the model keeps the per-row arm. Each row's bits come
// from the same device lane (routed_swiglu_lane) as the per-row routed SwiGLU.

var (
	_ V41RoutedSwiGLUPanelChunkBackend = (*cudaBackend)(nil)
	_ V41RoutedSwiGLUPanelRowBackend   = (*cudaBackend)(nil)
)

// cudaV41RoutedPanelOperand admits live, device-0, unscaled F32 storage of at least
// bytes owned by c. Caller holds cudaMu.
func (c *cudaBackend) cudaV41RoutedPanelOperand(t Tensor, bytes int) (*cudaBuf, bool) {
	b, ok := t.buf.(*cudaBuf)
	if c == nil || t.be != c || !ok || b == nil || b.ptr == nil || b.n < bytes || b.managed ||
		b.device != 0 || b.scales != nil || b.scalesN != 0 || (b.be != nil && b.be != c) ||
		t.Dtype != F32 || t.Layout != RowMajor || t.Quant != nil {
		return nil, false
	}
	if b.invalidStateError("V41RoutedPanel") != nil {
		return nil, false
	}
	return b, true
}

// cudaV41RoutedPanelResult issues records consecutive 16-byte status records. Caller
// holds cudaMu. The output tensor is owned by the caller.
func (c *cudaBackend) cudaV41RoutedPanelResult(output, record *cudaBuf, outShape []int, kind V41DeferredStatusKind,
	count int, site uint32, records int) (Tensor, V41DeferredStatus) {
	generation := atomic.LoadUint64(&c.fenceGen)
	for _, b := range []*cudaBuf{output, record} {
		b.be, b.bornGen = c, generation
	}
	out := makeTensor(c, F32, RowMajor, outShape, nil, output)
	st := V41DeferredStatus{Kind: kind, Count: count, Site: site, Records: records,
		Record: makeTensor(c, F32, RowMajor, []int{records * 4}, nil, record)}
	c.cudaV41MMIDIssue(st)
	return out, st
}

// SupportsV41RoutedSwiGLUPanelChunk admits one 2/4/8-row down-schedule chunk over
// borrowed full gate/up panels. The env gate and compiled probe are checked first.
func (c *cudaBackend) SupportsV41RoutedSwiGLUPanelChunk(gate, up Tensor, first, rows int) bool {
	if c == nil || !cudaV41GroupedUnionEnabled() || int(C.fak_v41_routed_panel_compiled(1)) != 0 {
		return false
	}
	if len(gate.Shape) != 2 || len(up.Shape) != 2 || gate.Shape[0] != up.Shape[0] || gate.Shape[1] != up.Shape[1] {
		return false
	}
	plan, err := PlanV41RoutedSwiGLUPanelChunk(gate.Shape[0], gate.Shape[1], first, rows)
	if err != nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.cudaV41MMIDState("V41RoutedSwiGLUPanelChunk") != nil {
		return false
	}
	gb, ok := c.cudaV41RoutedPanelOperand(gate, plan.PanelBytes)
	if !ok {
		return false
	}
	ub, ok := c.cudaV41RoutedPanelOperand(up, plan.PanelBytes)
	return ok && gb != ub
}

// V41RoutedSwiGLUPanelChunkDeferred enqueues the activation for rows first..first+len(weights)-1.
// Output is fresh flat F32 [rows*width]; status is rows records with Count=width, Site=0.
func (c *cudaBackend) V41RoutedSwiGLUPanelChunkDeferred(gate, up Tensor, first int, limit float32, weights []float32) (out Tensor, st V41DeferredStatus, err error) {
	const site = "V41RoutedSwiGLUPanelChunkDeferred"
	plan, invalid := validateV41RoutedSwiGLUPanelChunk(gate, up, first, len(weights), limit, weights)
	if invalid != nil {
		return Tensor{}, V41DeferredStatus{}, cudaV41MMIDError(site, "invalid grouped activation geometry", 2, invalid)
	}
	err = c.cudaV41MMIDCall(site, func(alloc func(int, string) (*cudaBuf, error)) error {
		if code := int(C.fak_v41_routed_panel_compiled(1)); code != 0 {
			return c.cudaV41MMIDStatus(site, code)
		}
		gb, invalid := c.cudaV41MMIDOperand(site, "gate", gate, plan.PanelBytes)
		if invalid != nil {
			return invalid
		}
		ub, invalid := c.cudaV41MMIDOperand(site, "up", up, plan.PanelBytes)
		if invalid != nil {
			return invalid
		}
		if gb == ub {
			return cudaV41MMIDError(site, "gate and up must be distinct buffers", -2, nil)
		}
		output, invalid := alloc(plan.OutputBytes, "v41-routed-panel-swiglu-chunk-output")
		if invalid != nil {
			return invalid
		}
		record, invalid := alloc(plan.StatusBytes, "v41-routed-panel-swiglu-chunk-status")
		if invalid != nil {
			return invalid
		}
		code := int(C.fak_v41_routed_panel_swiglu_chunk((*C.float)(gb.ptr), (*C.float)(ub.ptr),
			(*C.float)(output.ptr), (*C.uint)(record.ptr), C.int(plan.Width), C.int(plan.OffsetElements),
			C.int(plan.Rows), C.float(limit), (*C.float)(unsafe.Pointer(&weights[0])), 0))
		runtime.KeepAlive(weights)
		if invalid := c.cudaV41MMIDStatus(site, code); invalid != nil {
			return invalid
		}
		out, st = c.cudaV41RoutedPanelResult(output, record, []int{plan.Rows * plan.Width},
			V41DeferredRoutedSwiGLU, plan.Width, 0, plan.Rows)
		return nil
	})
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	if err != nil {
		return Tensor{}, V41DeferredStatus{}, err
	}
	return out, st, nil
}

// SupportsV41RoutedSwiGLUPanelRow admits one row of borrowed gate/up panels.
func (c *cudaBackend) SupportsV41RoutedSwiGLUPanelRow(gate, up Tensor, row int) bool {
	if c == nil || !cudaV41GroupedUnionEnabled() || int(C.fak_v41_routed_panel_compiled(1)) != 0 {
		return false
	}
	if len(gate.Shape) != 2 || len(up.Shape) != 2 || gate.Shape[0] != up.Shape[0] || gate.Shape[1] != up.Shape[1] {
		return false
	}
	plan, err := PlanV41RoutedSwiGLUPanelRow(gate.Shape[0], gate.Shape[1], row)
	if err != nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.cudaV41MMIDState("V41RoutedSwiGLUPanelRow") != nil {
		return false
	}
	gb, ok := c.cudaV41RoutedPanelOperand(gate, plan.PanelBytes)
	if !ok {
		return false
	}
	ub, ok := c.cudaV41RoutedPanelOperand(up, plan.PanelBytes)
	return ok && gb != ub
}

// V41RoutedSwiGLUPanelRowDeferred enqueues one row. Output is fresh F32 [width];
// status is one record with Count=width, Site=0.
func (c *cudaBackend) V41RoutedSwiGLUPanelRowDeferred(gate, up Tensor, row int, limit, weight float32) (out Tensor, st V41DeferredStatus, err error) {
	const site = "V41RoutedSwiGLUPanelRowDeferred"
	plan, invalid := validateV41RoutedSwiGLUPanelRow(gate, up, row, limit, weight)
	if invalid != nil {
		return Tensor{}, V41DeferredStatus{}, cudaV41MMIDError(site, "invalid routed panel row geometry", 2, invalid)
	}
	scalars := []float32{weight}
	err = c.cudaV41MMIDCall(site, func(alloc func(int, string) (*cudaBuf, error)) error {
		if code := int(C.fak_v41_routed_panel_compiled(1)); code != 0 {
			return c.cudaV41MMIDStatus(site, code)
		}
		gb, invalid := c.cudaV41MMIDOperand(site, "gate", gate, plan.PanelBytes)
		if invalid != nil {
			return invalid
		}
		ub, invalid := c.cudaV41MMIDOperand(site, "up", up, plan.PanelBytes)
		if invalid != nil {
			return invalid
		}
		if gb == ub {
			return cudaV41MMIDError(site, "gate and up must be distinct buffers", -2, nil)
		}
		output, invalid := alloc(plan.RowBytes, "v41-routed-panel-swiglu-row-output")
		if invalid != nil {
			return invalid
		}
		record, invalid := alloc(v41RoutedSwiGLUStatusBytes, "v41-routed-panel-swiglu-row-status")
		if invalid != nil {
			return invalid
		}
		code := int(C.fak_v41_routed_panel_swiglu_chunk((*C.float)(gb.ptr), (*C.float)(ub.ptr),
			(*C.float)(output.ptr), (*C.uint)(record.ptr), C.int(plan.Width), C.int(plan.OffsetBytes/4),
			1, C.float(limit), (*C.float)(unsafe.Pointer(&scalars[0])), 0))
		runtime.KeepAlive(scalars)
		if invalid := c.cudaV41MMIDStatus(site, code); invalid != nil {
			return invalid
		}
		out, st = c.cudaV41RoutedPanelResult(output, record, []int{plan.Width}, V41DeferredRoutedSwiGLU, plan.Width, 0, 1)
		return nil
	})
	runtime.KeepAlive(gate)
	runtime.KeepAlive(up)
	if err != nil {
		return Tensor{}, V41DeferredStatus{}, err
	}
	return out, st, nil
}
