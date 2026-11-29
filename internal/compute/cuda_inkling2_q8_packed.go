//go:build cuda && cgo

package compute

/*
#include <stdint.h>
int fcuda_ink2v_q8_packed(const int8_t *W, const float *Wscale, const float *X, void *q,
    int quantize, float *Y, int out, int in, int rows, int block);
*/
import "C"

import "math"

func (c *cudaBackend) Ink2VQ8Packed(w Tensor, x, q, y Ink2Ref, rows int, quantize bool) (bool, error) {
	if w.Dtype != Q8_0 || w.Quant == nil || w.Quant.Block != 32 || w.Buf() == nil ||
		len(w.Shape) != 2 || rows < 10 || rows > 56 {
		return false, nil
	}
	out, in := w.Shape[0], w.Shape[1]
	if out < 1 || out > math.MaxInt32/rows || in < 32 || in > 9216 || in%32 != 0 {
		return false, nil
	}
	valid := func(ref Ink2Ref, count int) bool {
		return ref.T.Buf() != nil && ref.T.Dtype == F32 && ref.Off >= 0 && ref.Off <= ref.T.Numel()-count
	}
	if (quantize && !valid(x, rows*in)) || !valid(q, rows*(in/4+in/32)) || !valid(y, rows*out) {
		return false, nil
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(w)
	var xp *C.float
	if quantize {
		xp = c.ink2F(x)
	}
	rc := C.fcuda_ink2v_q8_packed((*C.int8_t)(wb.ptr), (*C.float)(wb.scales), xp, c.ink2Ptr(q),
		ink2Bool(quantize), c.ink2F(y), C.int(out), C.int(in), C.int(rows), C.int(w.Quant.Block))
	if rc == -1 {
		return false, nil
	}
	return true, ink2Status("verify packed q8 rows", rc)
}
