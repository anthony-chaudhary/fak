//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2df_conv_two(const float *x, const float *dyn, const uint16_t *base,
    const float *resid, float *out, int rows, int hidden, int group, int side);
*/
import "C"

import (
	"fmt"
	"math"
)

func (c *cudaBackend) Ink2DFConv(x, dyn Ink2Ref, base Tensor, resid, out Ink2Ref, rows, hidden, group, kn, side int) error {
	if kn != 2 || rows < 1 || rows > 8 || hidden < 1 || hidden > math.MaxInt32/32 ||
		group < 1 || hidden%group != 0 || side < 0 || side > 1 ||
		base.Dtype != BF16 || len(base.Shape) != 2 || base.Shape[0] != 4 || base.Shape[1] != hidden {
		return fmt.Errorf("cuda inkling2 draft conv: invalid geometry or BF16 base")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	baseWords := (*C.uint16_t)(c.cudaBufForSubmit(base).ptr)
	return ink2Status("dflash2 draft conv", C.fcuda_ink2df_conv_two(c.ink2F(x), c.ink2F(dyn), baseWords,
		c.ink2F(resid), c.ink2F(out), C.int(rows), C.int(hidden), C.int(group), C.int(side)))
}
