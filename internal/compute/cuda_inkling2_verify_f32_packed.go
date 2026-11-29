//go:build cuda && cgo

package compute

/*
int fcuda_ink2v_f32_packed(const float *w, const float *x, float *y, int rows, int cols, int tokens);
int fcuda_ink2v_f32_cublas(const float *w, const float *x, float *y, int rows, int cols, int tokens);
*/
import "C"

import (
	"fmt"
	"math"
)

func (c *cudaBackend) Ink2VF32Packed(w Tensor, x, y Ink2Ref, tokens int) (bool, error) {
	if w.Buf() == nil || w.Dtype != F32 || len(w.Shape) != 2 || tokens < 10 || tokens > 56 {
		return false, nil
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if rows < 1 || rows > math.MaxInt32/tokens || cols < 1 || cols > 8192 {
		return false, nil
	}
	valid := func(ref Ink2Ref, count int) bool {
		return ref.T.Buf() != nil && ref.T.Dtype == F32 && ref.Off >= 0 && ref.Off <= ref.T.Numel()-count
	}
	if !valid(x, tokens*cols) || !valid(y, tokens*rows) {
		return false, fmt.Errorf("cuda inkling2 packed f32: invalid activation or output extent")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(w)
	return true, ink2Status("inkling2 packed f32", C.fcuda_ink2v_f32_packed((*C.float)(wb.ptr), c.ink2F(x), c.ink2F(y), C.int(rows), C.int(cols), C.int(tokens)))
}

// Ink2VF32CuBLAS runs F32 dense projection via persistent cuBLAS handle g_blas
// (initialized with explicit workspace in fcuda_init, 100% CUDA-graph-capture-safe).
func (c *cudaBackend) Ink2VF32CuBLAS(w Tensor, x, y Ink2Ref, tokens int) (bool, error) {
	if w.Buf() == nil || w.Dtype != F32 || len(w.Shape) != 2 || tokens < 8 {
		return false, nil
	}
	rows, cols := w.Shape[0], w.Shape[1]
	if rows < 1 || rows > math.MaxInt32/tokens || cols < 1 || cols > math.MaxInt32/tokens {
		return false, nil
	}
	valid := func(ref Ink2Ref, count int) bool {
		return ref.T.Buf() != nil && ref.T.Dtype == F32 && ref.Off >= 0 && ref.Off <= ref.T.Numel()-count
	}
	if !valid(x, tokens*cols) || !valid(y, tokens*rows) {
		return false, fmt.Errorf("cuda inkling2 cublas f32: invalid activation or output extent")
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	wb := c.cudaBufForSubmit(w)
	if wb == nil || wb.ptr == nil {
		return false, nil
	}
	rc := C.fcuda_ink2v_f32_cublas((*C.float)(wb.ptr), c.ink2F(x), c.ink2F(y), C.int(rows), C.int(cols), C.int(tokens))
	if rc == 1 {
		return false, nil
	}
	return true, ink2Status("inkling2 cublas f32", rc)
}
