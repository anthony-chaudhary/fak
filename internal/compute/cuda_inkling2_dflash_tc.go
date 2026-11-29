//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2df_linear_batch_tc(const float *const *x, const uint16_t *weights,
    float *const *y, int lanes, int rows_per_lane, int out_rows, int in_cols);
int fcuda_ink2df_pack_rows(const float *const *src, const int *row_cnt,
    int lanes, float *dst, int cols);
int fcuda_ink2df_pack_paths(const int32_t *const *src, const int *depths,
    int lanes, int32_t *dst);
*/
import "C"

import (
	"fmt"
	"math"
)

// Ink2DFLinearBatchTC shares one resident BF16 weight traversal across up to 8
// DFlash2 lanes using SM120 BF16 Tensor Core MMA (m16n8k16).
func (c *cudaBackend) Ink2DFLinearBatchTC(inputs []Ink2Ref, w Tensor, outputs []Ink2Ref, rowsPerLane int) error {
	lanes := len(inputs)
	if lanes < 1 || lanes > 8 || len(outputs) != lanes {
		return fmt.Errorf("cuda inkling2 draft linear tc: invalid lane count %d/%d", lanes, len(outputs))
	}
	if rowsPerLane < 1 || rowsPerLane > 8 {
		return fmt.Errorf("cuda inkling2 draft linear tc: invalid rowsPerLane %d", rowsPerLane)
	}
	if w.Buf() == nil || len(w.Shape) != 2 || w.Dtype != BF16 {
		return fmt.Errorf("cuda inkling2 draft linear tc: expected a resident BF16 matrix")
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if rows < 1 || rows > math.MaxInt32/rowsPerLane || cols < 1 || cols > math.MaxInt32/rowsPerLane || rows > math.MaxInt32/cols {
		return fmt.Errorf("cuda inkling2 draft linear tc: invalid BF16 shape %v", w.Shape)
	}
	weight, ok := w.Buf().(*cudaBuf)
	if !ok || weight == nil || weight.ptr == nil || rows*cols > weight.n/2 {
		return fmt.Errorf("cuda inkling2 draft linear tc: invalid weight extent")
	}
	valid := func(ref Ink2Ref, count int) bool {
		buf, ok := ref.T.Buf().(*cudaBuf)
		return ok && buf != nil && buf.ptr != nil && ref.T.Dtype == F32 && ref.Off >= 0 &&
			ref.Off <= ref.T.Numel()-count && ref.Off <= buf.n/4-count
	}
	for i := range lanes {
		if !valid(inputs[i], rowsPerLane*cols) || !valid(outputs[i], rowsPerLane*rows) {
			return fmt.Errorf("cuda inkling2 draft linear tc: invalid lane %d extent", i)
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var x, y [8]*C.float
	for i := range lanes {
		x[i], y[i] = c.ink2F(inputs[i]), c.ink2F(outputs[i])
	}
	weights := (*C.uint16_t)(c.cudaBufForSubmit(w).ptr)
	return ink2Status("dflash2 draft linear tc", C.fcuda_ink2df_linear_batch_tc(
		&x[0], weights, &y[0], C.int(lanes), C.int(rowsPerLane), C.int(rows), C.int(cols)))
}

// Ink2DFLinearOctetTC is the fixed 8-lane, 8-token convenience wrapper over Ink2DFLinearBatchTC.
func (c *cudaBackend) Ink2DFLinearOctetTC(inputs [8]Ink2Ref, w Tensor, outputs [8]Ink2Ref) error {
	return c.Ink2DFLinearBatchTC(inputs[:], w, outputs[:], 8)
}

// Ink2DFPackRows packs up to 8 lanes' variable-depth F32 row blocks into one contiguous buffer.
func (c *cudaBackend) Ink2DFPackRows(inputs []Ink2Ref, depths []int, dst Ink2Ref, cols int) error {
	lanes := len(inputs)
	if lanes < 1 || lanes > 8 || len(depths) != lanes || cols < 1 {
		return fmt.Errorf("cuda inkling2 draft pack rows: invalid args lanes=%d cols=%d", lanes, cols)
	}
	totalRows := 0
	for i, d := range depths {
		if d < 0 || d > 8 {
			return fmt.Errorf("cuda inkling2 draft pack rows: lane %d invalid depth %d", i, d)
		}
		totalRows += d
	}
	if totalRows == 0 {
		return nil
	}
	valid := func(ref Ink2Ref, count int) bool {
		buf, ok := ref.T.Buf().(*cudaBuf)
		return ok && buf != nil && buf.ptr != nil && ref.T.Dtype == F32 && ref.Off >= 0 &&
			ref.Off <= ref.T.Numel()-count && ref.Off <= buf.n/4-count
	}
	if !valid(dst, totalRows*cols) {
		return fmt.Errorf("cuda inkling2 draft pack rows: invalid dst extent")
	}
	for i := range lanes {
		if depths[i] > 0 && !valid(inputs[i], depths[i]*cols) {
			return fmt.Errorf("cuda inkling2 draft pack rows: invalid lane %d extent", i)
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var src [8]*C.float
	var cnt [8]C.int
	for i := range lanes {
		src[i] = c.ink2F(inputs[i])
		cnt[i] = C.int(depths[i])
	}
	return ink2Status("dflash2 draft pack rows", C.fcuda_ink2df_pack_rows(
		&src[0], &cnt[0], C.int(lanes), c.ink2F(dst), C.int(cols)))
}

// Ink2DFPackPaths packs up to 8 lanes' selected path IDs into one contiguous buffer
// so a captured DFlash2 graph finishes with a single D2H readback.
func (c *cudaBackend) Ink2DFPackPaths(paths []Ink2Ref, depths []int, dst Ink2Ref) error {
	lanes := len(paths)
	if lanes < 1 || lanes > 8 || len(depths) != lanes {
		return fmt.Errorf("cuda inkling2 draft pack paths: invalid lanes=%d", lanes)
	}
	total := 0
	for i, d := range depths {
		if d < 0 || d > 8 {
			return fmt.Errorf("cuda inkling2 draft pack paths: lane %d invalid depth %d", i, d)
		}
		total += d
	}
	if total == 0 {
		return nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var src [8]*C.int32_t
	var cnt [8]C.int
	for i := range lanes {
		src[i] = (*C.int32_t)(c.ink2I(paths[i]))
		cnt[i] = C.int(depths[i])
	}
	return ink2Status("dflash2 draft pack paths", C.fcuda_ink2df_pack_paths(
		&src[0], &cnt[0], C.int(lanes), (*C.int32_t)(c.ink2I(dst))))
}
