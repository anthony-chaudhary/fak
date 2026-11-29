//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2v_kquant_packed(const uint8_t *w, const float *x, float *y, int out, int in,
    int rows, int kind, int wide);
*/
import "C"

import (
	"math"
	"os"
)

func (c *cudaBackend) Ink2VKQuantPacked(w Tensor, x, y Ink2Ref, rows int) (bool, error) {
	if w.Buf() == nil || len(w.Shape) != 2 || (w.Dtype != Q5_K && w.Dtype != Q6_K) || rows < 10 || rows > 56 {
		return false, nil
	}
	out, in := w.Shape[0], w.Shape[1]
	if out < 1 || out > math.MaxInt32/rows || in < 256 || in > math.MaxInt32/rows || in%256 != 0 {
		return false, nil
	}
	valid := func(ref Ink2Ref, n int) bool {
		return ref.T.Buf() != nil && ref.T.Dtype == F32 && ref.Off >= 0 && ref.Off <= ref.T.Numel()-n
	}
	if !valid(x, rows*in) || !valid(y, rows*out) {
		return false, nil
	}
	kind := C.int(5)
	if w.Dtype == Q6_K {
		kind = 6
	}
	wide := os.Getenv("FAK_INKLING2_PACKED_KQUANT_TILE") == "28"
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(w)
	rc := C.fcuda_ink2v_kquant_packed((*C.uint8_t)(wb.ptr), c.ink2F(x), c.ink2F(y), C.int(out), C.int(in), C.int(rows), kind, ink2Bool(wide))
	if rc == -1 {
		return false, nil
	}
	return true, ink2Status("verify packed kquant", rc)
}
