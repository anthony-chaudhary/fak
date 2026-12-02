//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"os"
)

// cudaV41SharedHeadEnabled is an explicit opt-in (FAK_CUDA_V41_SHARED_HEAD=on).
// It stays off by default until the GPU row-parity witness passes on an Aegis
// lease, so the default CUDA path is unchanged.
func cudaV41SharedHeadEnabled() bool {
	return os.Getenv("FAK_CUDA_V41_SHARED_HEAD") == "on"
}

// V41SharedHeadAvailable is a pure shape/capability probe. It takes no lock:
// it runs under the forward execution owner, and the answer depends only on
// the pinned Flash head shape and the opt-in switch.
func (c *cudaBackend) V41SharedHeadAvailable(dtype Dtype, out, in, maxRows int) bool {
	return c != nil && maxRows >= 1 && v41ScalarHeadShape(dtype, out, in, maxRows) && cudaV41SharedHeadEnabled()
}

// V41SharedHeadMatMul computes Y[P,out] = X[P,in] @ Wᵀ by composing P rows of
// the ordinary rows=1 MatMul. It never reaches BatchedMatMul (MMQ/SGEMM), so
// each row's reduction is bit-identical to the serial decode projection.
func (c *cudaBackend) V41SharedHeadMatMul(w, X Tensor, P int) Tensor {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return c.v41SharedHeadMatMulLocked(w, X, P)
}

// Caller holds cudaMu.
func (c *cudaBackend) v41SharedHeadMatMulLocked(w, X Tensor, P int) Tensor {
	if len(w.Shape) != 2 {
		panic(fmt.Errorf("v41 shared head: weight rank %d, want 2", len(w.Shape)))
	}
	out, in := w.Shape[0], w.Shape[1]
	if !v41ScalarHeadShape(w.Dtype, out, in, P) {
		panic(fmt.Errorf("v41 shared head: unsupported shape dtype=%v out=%d in=%d rows=%d", w.Dtype, out, in, P))
	}
	if X.Numel() != P*in {
		panic(fmt.Errorf("v41 shared head: input has %d values, want %d", X.Numel(), P*in))
	}
	xbuf := c.cudaBufForSubmit(X)
	y, ybuf := c.devTr([]int{P, out}, F32)
	for row := 0; row < P; row++ {
		xr, xrbuf := c.devTr([]int{in}, F32)
		C.fcuda_d2d(xrbuf.ptr, offsetF(xbuf.ptr, row*in), C.size_t(in*4))
		yr := c.cudaMatMulLocked(w, xr)
		yrbuf := c.cudaBufForSubmit(yr)
		C.fcuda_d2d(offsetF(ybuf.ptr, row*out), yrbuf.ptr, C.size_t(out*4))
	}
	return y
}
