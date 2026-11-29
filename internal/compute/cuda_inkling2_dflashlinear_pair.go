//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2df_linear_pair(const float *xa, const float *xb, const uint16_t *weights,
    float *ya, float *yb, int rows, int cols, int na, int nb);
*/
import "C"

import (
	"fmt"
	"math"
)

func (c *cudaBackend) Ink2DFLinearPair(xa, xb Ink2Ref, w Tensor, ya, yb Ink2Ref, na, nb int) error {
	if w.Buf() == nil || len(w.Shape) != 2 || w.Dtype != BF16 || na < 1 || na > 8 || nb < 1 || nb > 8 {
		return fmt.Errorf("cuda inkling2 draft linear pair: invalid operands")
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if rows < 1 || rows > math.MaxInt32/8 || cols < 1 || cols > math.MaxInt32/8 || rows > math.MaxInt32/cols {
		return fmt.Errorf("cuda inkling2 draft linear pair: invalid BF16 shape %v", w.Shape)
	}
	valid := func(ref Ink2Ref, count int) bool {
		return ref.T.Buf() != nil && ref.T.Dtype == F32 && ref.Off >= 0 && ref.Off <= ref.T.Numel()-count
	}
	if !valid(xa, na*cols) || !valid(xb, nb*cols) || !valid(ya, na*rows) || !valid(yb, nb*rows) {
		return fmt.Errorf("cuda inkling2 draft linear pair: invalid lane extent")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	weights := (*C.uint16_t)(c.cudaBufForSubmit(w).ptr)
	return ink2Status("dflash2 draft linear pair", C.fcuda_ink2df_linear_pair(c.ink2F(xa), c.ink2F(xb), weights,
		c.ink2F(ya), c.ink2F(yb), C.int(rows), C.int(cols), C.int(na), C.int(nb)))
}
