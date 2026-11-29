//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2df_linear_rows(const float *x0, const float *x1, const float *x2, const float *x3,
    const uint16_t *weights, float *out, int rows, int cols, int n, int segments);
*/
import "C"

import (
	"fmt"
	"math"
)

func (c *cudaBackend) Ink2DFLinear(x []Ink2Ref, w Tensor, y Ink2Ref, tokens int) error {
	if len(x) < 1 || len(x) > 4 || len(w.Shape) != 2 || w.Dtype != BF16 ||
		tokens < 1 || tokens > 8 {
		return fmt.Errorf("cuda inkling2 draft linear: invalid operands")
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if rows < 1 || rows > math.MaxInt32/8 || cols < 1 || cols > math.MaxInt32/8 ||
		rows > math.MaxInt32/cols || cols%len(x) != 0 {
		return fmt.Errorf("cuda inkling2 draft linear: invalid BF16 shape %v for %d segments", w.Shape, len(x))
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var inputs [4]*C.float
	for i, ref := range x {
		inputs[i] = c.ink2F(ref)
	}
	weights := (*C.uint16_t)(c.cudaBufForSubmit(w).ptr)
	return ink2Status("dflash2 draft linear", C.fcuda_ink2df_linear_rows(inputs[0], inputs[1], inputs[2], inputs[3],
		weights, c.ink2F(y), C.int(rows), C.int(cols), C.int(tokens), C.int(len(x))))
}
