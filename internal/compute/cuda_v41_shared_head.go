//go:build cuda && cgo

package compute

/*
#include "cuda_backend.h"
*/
import "C"

import (
	"fmt"
	"os"
	"sync/atomic"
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
	if c == nil || !cudaV41SharedHeadEnabled() {
		return false
	}
	if dtype == Q5_K {
		// The equality reference is P independent scalar MatMul calls. A Q56K
		// qualification archive routes each P1 reference through q8_1 MMVQ, whose
		// activation arithmetic deliberately differs from this f32 panel.
		return !cudaQ56KMMVQQualification && out == 129280 && in == 5120 && maxRows >= 1 && maxRows <= 4
	}
	return v41ScalarHeadShape(dtype, out, in, maxRows)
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
	if w.Dtype == Q5_K {
		return c.v41Q5KSharedHeadMatMulLocked(w, X, P, out, in)
	}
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

// Caller holds cudaMu. This is intentionally separate from v41ScalarHeadShape:
// Vulkan/Darwin keep their Q6_K-only shared-shape contract.
func (c *cudaBackend) v41Q5KSharedHeadMatMulLocked(w, X Tensor, P, out, in int) Tensor {
	if !c.V41SharedHeadAvailable(Q5_K, out, in, P) {
		panic(fmt.Errorf("v41 shared head: unsupported Q5_K shape out=%d in=%d rows=%d", out, in, P))
	}
	if w.Backend() != c || w.Layout != RowMajor || w.Quant == nil || w.Quant.Block != 256 || w.Quant.Axis != 2 || w.Quant.Bits != 5 {
		panic(fmt.Errorf("v41 shared head: Q5_K weight must be canonical CUDA-owned block-256 axis-2 5-bit row-major storage"))
	}
	const packedBytes = 455065600
	wbuf, ok := w.buf.(*cudaBuf)
	if !ok || wbuf == nil || wbuf.ptr == nil || wbuf.n != packedBytes || wbuf.invalidForSubmit() {
		panic(fmt.Errorf("v41 shared head: Q5_K weight storage must be exactly %d live bytes", packedBytes))
	}
	if X.Backend() != c || X.Dtype != F32 || X.Layout != RowMajor || X.Quant != nil || len(X.Shape) != 2 || X.Shape[0] != P || X.Shape[1] != in {
		panic(fmt.Errorf("v41 shared head: input must be CUDA-owned F32 row-major [%d,%d]", P, in))
	}
	xraw, ok := X.buf.(*cudaBuf)
	if !ok || xraw == nil || xraw.ptr == nil || xraw.n < P*in*F32.Bytes() || xraw.invalidForSubmit() {
		panic(fmt.Errorf("v41 shared head: input storage is shorter than %d bytes", P*in*F32.Bytes()))
	}
	xbuf := c.cudaBufForSubmit(X)
	wbuf = c.cudaBufForSubmit(w)
	y, ybuf := c.devTr([]int{P, out}, F32)
	rc := int(C.fcuda_v41_q5k_shared_head_f32((*C.uint8_t)(wbuf.ptr), (*C.float)(xbuf.ptr), (*C.float)(ybuf.ptr), C.int(out), C.int(in), C.int(P)))
	if rc != 0 {
		atomic.StoreUint32(&ybuf.invalid, 1)
		var cause error
		if fault := c.faultLatch.Observe(DeviceFaultExecution, "v41-q5k-shared-head", rc); fault != nil {
			cause = fault
		}
		c.releaseTransientBuffers([]*cudaBuf{ybuf})
		panic(&CUDAOpError{Op: "V41SharedHeadMatMul", Site: "launch", Code: rc,
			Msg: "Q5_K cohort launch refused; output withheld", Err: cause})
	}
	return y
}

func (c *cudaBackend) v41Q5KSharedHeadLaunchesForTest() uint64 {
	cudaMu.Lock()
	defer cudaMu.Unlock()
	return uint64(C.fcuda_v41_q5k_shared_head_launch_count())
}
