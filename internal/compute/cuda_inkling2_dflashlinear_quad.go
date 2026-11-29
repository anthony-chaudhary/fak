//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2df_linear_quad(const float *x0, const float *x1,
    const float *x2, const float *x3, const uint16_t *weights,
    float *y0, float *y1, float *y2, float *y3, int rows, int cols);
*/
import "C"

import (
	"fmt"
	"math"
)

// Ink2DFLinearQuad shares one resident BF16 weight across four independent
// eight-token panels. Its callers retain pair and scalar for incomplete groups.
func (c *cudaBackend) Ink2DFLinearQuad(inputs [4]Ink2Ref, w Tensor, outputs [4]Ink2Ref) error {
	const tokens = 8
	if w.Buf() == nil || len(w.Shape) != 2 || w.Dtype != BF16 {
		return fmt.Errorf("cuda inkling2 draft linear quad: expected a resident BF16 matrix")
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if rows < 1 || rows > math.MaxInt32/tokens || cols < 1 || cols > math.MaxInt32/tokens || rows > math.MaxInt32/cols {
		return fmt.Errorf("cuda inkling2 draft linear quad: invalid BF16 shape %v", w.Shape)
	}
	weight, ok := w.Buf().(*cudaBuf)
	if !ok || weight == nil || weight.ptr == nil || rows*cols > weight.n/2 {
		return fmt.Errorf("cuda inkling2 draft linear quad: invalid weight extent")
	}
	valid := func(ref Ink2Ref, count int) bool {
		buf, ok := ref.T.Buf().(*cudaBuf)
		return ok && buf != nil && buf.ptr != nil && ref.T.Dtype == F32 && ref.Off >= 0 &&
			ref.Off <= ref.T.Numel()-count && ref.Off <= buf.n/4-count
	}
	for i := range inputs {
		if !valid(inputs[i], tokens*cols) || !valid(outputs[i], tokens*rows) {
			return fmt.Errorf("cuda inkling2 draft linear quad: invalid lane %d extent", i)
		}
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var x, y [4]*C.float
	for i := range inputs {
		x[i], y[i] = c.ink2F(inputs[i]), c.ink2F(outputs[i])
	}
	weights := (*C.uint16_t)(c.cudaBufForSubmit(w).ptr)
	return ink2Status("dflash2 draft linear quad", C.fcuda_ink2df_linear_quad(
		x[0], x[1], x[2], x[3], weights, y[0], y[1], y[2], y[3], C.int(rows), C.int(cols)))
}
