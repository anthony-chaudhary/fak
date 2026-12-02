//go:build cuda && cgo && fak_cuda_v41_routed_mmid

package compute

/*
#include <stdint.h>
#include "cuda_backend.h"
*/
import "C"

import (
	"runtime"
)

// CUDA grouped routed-expert down publication (opt-in: FAK_CUDA_V41_GROUPED_UNION=on).
//
// Publish-only: the grouped down GEMV (fcuda_iq2xxs_gemv_multi via BatchedMatMul)
// runs upstream and produces the borrowed F32 panel. These methods round that panel
// to BF16 at the fixed RoutedDown site (V41BF16PublishRoutedDown) exactly like
// k_v41_bf16_publish, one status record per row.

var (
	_ V41RoutedDownPanelChunkBackend = (*cudaBackend)(nil)
	_ V41RoutedDownPanelRowBackend   = (*cudaBackend)(nil)
)

// SupportsV41RoutedDownPanelChunk admits one 2/4/8-row chunk of a borrowed down panel.
func (c *cudaBackend) SupportsV41RoutedDownPanelChunk(panel Tensor, first, rows int) bool {
	if c == nil || !cudaV41GroupedUnionEnabled() || int(C.fak_v41_routed_panel_compiled(2)) != 0 {
		return false
	}
	if len(panel.Shape) != 2 {
		return false
	}
	plan, err := PlanV41RoutedDownPanelChunk(panel.Shape[0], panel.Shape[1], first, rows)
	if err != nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.cudaV41MMIDState("V41RoutedDownPanelChunk") != nil {
		return false
	}
	_, ok := c.cudaV41RoutedPanelOperand(panel, plan.PanelBytes)
	return ok
}

// V41RoutedDownPanelChunkDeferred publishes rows first..first+rows-1 of panel. Output is
// fresh flat F32 [rows*width]; status is rows records with Count=width, Site=RoutedDown21.
func (c *cudaBackend) V41RoutedDownPanelChunkDeferred(panel Tensor, first, rows int) (out Tensor, st V41DeferredStatus, err error) {
	const site = "V41RoutedDownPanelChunkDeferred"
	plan, invalid := validateV41RoutedDownPanelChunk(panel, first, rows)
	if invalid != nil {
		return Tensor{}, V41DeferredStatus{}, cudaV41MMIDError(site, "invalid down publication geometry", 2, invalid)
	}
	err = c.cudaV41MMIDCall(site, func(alloc func(int, string) (*cudaBuf, error)) error {
		if code := int(C.fak_v41_routed_panel_compiled(2)); code != 0 {
			return c.cudaV41MMIDStatus(site, code)
		}
		pb, invalid := c.cudaV41MMIDOperand(site, "panel", panel, plan.PanelBytes)
		if invalid != nil {
			return invalid
		}
		output, invalid := alloc(plan.OutputBytes, "v41-routed-panel-down-chunk-output")
		if invalid != nil {
			return invalid
		}
		record, invalid := alloc(plan.StatusBytes, "v41-routed-panel-down-chunk-status")
		if invalid != nil {
			return invalid
		}
		code := int(C.fak_v41_routed_panel_down_publish((*C.float)(pb.ptr), (*C.float)(output.ptr),
			(*C.uint)(record.ptr), C.int(plan.Width), C.int(plan.OffsetElements), C.int(plan.Rows),
			C.uint(V41BF16PublishRoutedDown)))
		if invalid := c.cudaV41MMIDStatus(site, code); invalid != nil {
			return invalid
		}
		out, st = c.cudaV41RoutedPanelResult(output, record, []int{plan.Rows * plan.Width},
			V41DeferredBF16Publish, plan.Width, V41BF16PublishRoutedDown, plan.Rows)
		return nil
	})
	runtime.KeepAlive(panel)
	if err != nil {
		return Tensor{}, V41DeferredStatus{}, err
	}
	return out, st, nil
}

// SupportsV41RoutedDownPanelRow admits one row of a borrowed down panel.
func (c *cudaBackend) SupportsV41RoutedDownPanelRow(panel Tensor, row int) bool {
	if c == nil || !cudaV41GroupedUnionEnabled() || int(C.fak_v41_routed_panel_compiled(2)) != 0 {
		return false
	}
	if len(panel.Shape) != 2 {
		return false
	}
	plan, err := PlanV41RoutedSwiGLUPanelRow(panel.Shape[0], panel.Shape[1], row)
	if err != nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.cudaV41MMIDState("V41RoutedDownPanelRow") != nil {
		return false
	}
	_, ok := c.cudaV41RoutedPanelOperand(panel, plan.PanelBytes)
	return ok
}

// V41RoutedDownPanelRowDeferred publishes one row. Output is fresh F32 [width]; status is
// one record with Count=width, Site=RoutedDown21.
func (c *cudaBackend) V41RoutedDownPanelRowDeferred(panel Tensor, row int) (out Tensor, st V41DeferredStatus, err error) {
	const site = "V41RoutedDownPanelRowDeferred"
	rows, width, invalid := validateV41RoutedDownPanelRow(panel, row)
	if invalid != nil {
		return Tensor{}, V41DeferredStatus{}, cudaV41MMIDError(site, "invalid down row geometry", 2, invalid)
	}
	plan, invalid := PlanV41RoutedSwiGLUPanelRow(rows, width, row)
	if invalid != nil {
		return Tensor{}, V41DeferredStatus{}, cudaV41MMIDError(site, "invalid down row geometry", 2, invalid)
	}
	err = c.cudaV41MMIDCall(site, func(alloc func(int, string) (*cudaBuf, error)) error {
		if code := int(C.fak_v41_routed_panel_compiled(2)); code != 0 {
			return c.cudaV41MMIDStatus(site, code)
		}
		pb, invalid := c.cudaV41MMIDOperand(site, "panel", panel, plan.PanelBytes)
		if invalid != nil {
			return invalid
		}
		output, invalid := alloc(plan.RowBytes, "v41-routed-panel-down-row-output")
		if invalid != nil {
			return invalid
		}
		record, invalid := alloc(v41BF16CheckedStatusBytes, "v41-routed-panel-down-row-status")
		if invalid != nil {
			return invalid
		}
		code := int(C.fak_v41_routed_panel_down_publish((*C.float)(pb.ptr), (*C.float)(output.ptr),
			(*C.uint)(record.ptr), C.int(width), C.int(plan.OffsetBytes/4), 1, C.uint(V41BF16PublishRoutedDown)))
		if invalid := c.cudaV41MMIDStatus(site, code); invalid != nil {
			return invalid
		}
		out, st = c.cudaV41RoutedPanelResult(output, record, []int{width}, V41DeferredBF16Publish, width,
			V41BF16PublishRoutedDown, 1)
		return nil
	})
	runtime.KeepAlive(panel)
	if err != nil {
		return Tensor{}, V41DeferredStatus{}, err
	}
	return out, st, nil
}
