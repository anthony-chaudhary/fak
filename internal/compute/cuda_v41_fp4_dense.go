//go:build cuda && cgo

// SPDX-License-Identifier: Apache-2.0
package compute

/*
#include <stdint.h>
#include <stddef.h>
#include "cuda_backend.h"
extern int fcuda_v41_fp4_native_probe(void);
extern int fcuda_v41_fp4_upload_weight(void *dW, const void *hW, size_t nW, void *dS, const void *hS, size_t nS);
extern int fcuda_v41_fp4_gemm(const uint8_t *dW, const uint8_t *dWS, float wGlobal, const float *dX, float *dY, uint8_t *dQ, uint8_t *dQS, float *dRS, int M, int N, int K);
extern int fcuda_v41_fp4_launch_count(unsigned long long *out);
extern int fcuda_v41_fp4_reset_count(void);
*/
import "C"
import (
	"fmt"
	"sync/atomic"
	"unsafe"
)

// V41FP4Weight is a resident NVFP4 dense weight in the V41FP4PaddedK layout
// produced by QuantizeNVFP4Rows.
type V41FP4Weight struct {
	be          *cudaBackend
	packed      *cudaBuf
	scales      *cudaBuf
	n, k, kPad  int
	tensorScale float32
}

// v41FP4Alloc allocates device memory outside the operation pool. Caller holds cudaMu.
func (c *cudaBackend) v41FP4Alloc(nbytes int, class MemoryClass, site string) (*cudaBuf, error) {
	return c.dallocDeviceClass(nbytes, class, site)
}

// v41FP4NativeLocked reports whether the loaded image has native block-scaled FP4
// MMA. Caller holds cudaMu.
func (c *cudaBackend) v41FP4NativeLocked() bool {
	return C.fcuda_v41_fp4_native_probe() == 1
}

// V41FP4Available reports whether the DS4.1 FP4 dense GEMM can run here: a live,
// non-capturing, unfaulted stream on an sm_120a/sm_120f image. It only probes; the
// model binds the path behind FAK_V41_FP4=1.
func (c *cudaBackend) V41FP4Available() bool {
	if c == nil {
		return false
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if c.capturing {
		return false
	}
	if c.faultLatch.Admit("V41FP4Dense") != nil {
		return false
	}
	return c.v41FP4NativeLocked()
}

// V41FP4UploadWeight copies a QuantizeNVFP4Rows payload to the device. packed must
// hold n*V41FP4PaddedK(k)/2 bytes and scales n*V41FP4PaddedK(k)/16 bytes.
func (c *cudaBackend) V41FP4UploadWeight(packed, scales []byte, tensorScale float32, n, k int) (*V41FP4Weight, error) {
	const site = "V41FP4UploadWeight"
	if c == nil {
		return nil, fmt.Errorf("%w: nil CUDA backend", ErrV41FP4Unavailable)
	}
	if n <= 0 || k <= 0 || k%NVFP4BlockSize != 0 || n > cudaNVFP4IntMax || k > cudaNVFP4IntMax-(v41FP4KTile-1) {
		return nil, fmt.Errorf("%w: V41 FP4 weight shape n=%d k=%d", ErrNVFP4Shape, n, k)
	}
	kPad := V41FP4PaddedK(k)
	if len(packed) != n*kPad/2 || len(scales) != n*kPad/NVFP4BlockSize {
		return nil, fmt.Errorf("%w: V41 FP4 payload has %d/%d bytes, want %d/%d",
			ErrNVFP4Input, len(packed), len(scales), n*kPad/2, n*kPad/NVFP4BlockSize)
	}
	if !nvfp4Finite(tensorScale) || tensorScale <= 0 {
		return nil, fmt.Errorf("%w: V41 FP4 tensor scale %g", ErrNVFP4Scale, tensorScale)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if err := c.faultLatch.Admit(site); err != nil {
		return nil, err
	}
	if c.capturing {
		return nil, fmt.Errorf("%w: CUDA graph capture is open", ErrNVFP4GEMMUnsupported)
	}
	if !c.v41FP4NativeLocked() {
		return nil, ErrV41FP4Unavailable
	}
	pBuf, err := c.v41FP4Alloc(len(packed), MemoryWeights, site+"-packed")
	if err != nil {
		return nil, err
	}
	sBuf, err := c.v41FP4Alloc(len(scales), MemoryWeights, site+"-scales")
	if err != nil {
		C.fcuda_free(pBuf.ptr)
		pBuf.ptr = nil
		return nil, err
	}
	if st := C.fcuda_v41_fp4_upload_weight(pBuf.ptr, unsafe.Pointer(&packed[0]), C.size_t(len(packed)),
		sBuf.ptr, unsafe.Pointer(&scales[0]), C.size_t(len(scales))); st != 0 {
		C.fcuda_free(sBuf.ptr)
		sBuf.ptr = nil
		C.fcuda_free(pBuf.ptr)
		pBuf.ptr = nil
		return nil, fmt.Errorf("compute: V41 FP4 weight upload failed (status %d)", int(st))
	}
	return &V41FP4Weight{be: c, packed: pBuf, scales: sBuf, n: n, k: k, kPad: kPad, tensorScale: tensorScale}, nil
}

// Free releases the device payload. The caller must have drained any GEMM that
// reads it (for example through Read on its output) before freeing.
func (w *V41FP4Weight) Free() {
	if w == nil || w.be == nil {
		return
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	for _, b := range []*cudaBuf{w.packed, w.scales} {
		if b != nil && b.ptr != nil {
			C.fcuda_free(b.ptr)
			b.ptr = nil
		}
	}
	w.be = nil
}

// V41FP4GEMM computes Y[m, n] = X[m, k] * W^T for a row-major F32 device tensor
// X of shape [m, k]. It quantizes X on device and launches the block-scaled MMA
// GEMM asynchronously on the backend stream. The result is F32 [m, n].
// Each call is exactly one counted launch.
func (c *cudaBackend) V41FP4GEMM(w *V41FP4Weight, x Tensor, m int) (Tensor, error) {
	const site = "V41FP4GEMM"
	if c == nil || w == nil || w.be != c || w.packed == nil || w.packed.ptr == nil {
		return Tensor{}, fmt.Errorf("%w: weight is not resident on this backend", ErrNVFP4Input)
	}
	if m <= 0 || m > cudaNVFP4IntMax || x.be != c || x.Dtype != F32 || x.Layout != RowMajor || x.Quant != nil ||
		len(x.Shape) != 2 || x.Shape[0] != m || x.Shape[1] != w.k {
		return Tensor{}, fmt.Errorf("%w: V41 FP4 activations must be row-major F32 [%d %d]", ErrNVFP4Input, m, w.k)
	}
	if int64(m)*int64(w.kPad) > int64(cudaNVFP4IntMax) {
		return Tensor{}, fmt.Errorf("%w: padded input shape [%d %d] is unrepresentable", ErrNVFP4Shape, m, w.kPad)
	}
	xb, ok := x.buf.(*cudaBuf)
	if !ok || xb == nil || xb.ptr == nil || xb.n < m*w.k*F32.Bytes() {
		return Tensor{}, fmt.Errorf("%w: V41 FP4 activation buffer is not resident", ErrNVFP4Input)
	}
	if int64(m)*int64(w.n) > int64(cudaNVFP4IntMax) {
		return Tensor{}, fmt.Errorf("%w: output shape [%d %d] is unrepresentable", ErrNVFP4Shape, m, w.n)
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if err := c.faultLatch.Admit(site); err != nil {
		return Tensor{}, err
	}
	if c.capturing {
		return Tensor{}, fmt.Errorf("%w: CUDA graph capture is open", ErrNVFP4GEMMUnsupported)
	}
	yBuf, err := c.v41FP4Alloc(m*w.n*F32.Bytes(), MemoryActivation, site+"-output")
	if err != nil {
		return Tensor{}, err
	}
	qBuf, err := c.v41FP4Alloc(m*w.kPad/2, MemoryScratchpad, site+"-act-packed")
	if err != nil {
		C.fcuda_free(yBuf.ptr)
		yBuf.ptr = nil
		return Tensor{}, err
	}
	qsBuf, err := c.v41FP4Alloc(m*w.kPad/NVFP4BlockSize, MemoryScratchpad, site+"-act-scales")
	if err != nil {
		C.fcuda_free(qBuf.ptr)
		qBuf.ptr = nil
		C.fcuda_free(yBuf.ptr)
		yBuf.ptr = nil
		return Tensor{}, err
	}
	rsBuf, err := c.v41FP4Alloc(m*F32.Bytes(), MemoryScratchpad, site+"-act-row-scales")
	if err != nil {
		C.fcuda_free(qsBuf.ptr)
		qsBuf.ptr = nil
		C.fcuda_free(qBuf.ptr)
		qBuf.ptr = nil
		C.fcuda_free(yBuf.ptr)
		yBuf.ptr = nil
		return Tensor{}, err
	}
	st := C.fcuda_v41_fp4_gemm(
		(*C.uint8_t)(w.packed.ptr), (*C.uint8_t)(w.scales.ptr), C.float(w.tensorScale),
		(*C.float)(xb.ptr), (*C.float)(yBuf.ptr),
		(*C.uint8_t)(qBuf.ptr), (*C.uint8_t)(qsBuf.ptr), (*C.float)(rsBuf.ptr),
		C.int(m), C.int(w.n), C.int(w.k))
	if st != 0 {
		// Status 1 and 2 enqueue nothing. Status 3 may leave the activation
		// quantizer queued; cudaFree orders behind work already on the device.
		for _, b := range []*cudaBuf{rsBuf, qsBuf, qBuf, yBuf} {
			C.fcuda_free(b.ptr)
			b.ptr = nil
		}
		switch st {
		case 1:
			return Tensor{}, ErrV41FP4Unavailable
		case 2:
			return Tensor{}, fmt.Errorf("%w: V41 FP4 GEMM arguments rejected", ErrNVFP4Shape)
		default:
			return Tensor{}, fmt.Errorf("compute: V41 FP4 GEMM launch failed (status %d)", int(st))
		}
	}
	y := makeTensor(c, F32, RowMajor, []int{m, w.n}, nil, yBuf)
	generation := atomic.LoadUint64(&c.fenceGen)
	for _, buffer := range []*cudaBuf{yBuf, qBuf, qsBuf, rsBuf} {
		buffer.be = c
		buffer.bornGen = generation
	}
	// Keep the activation scratch alive until the normal post-fence Recycle; the
	// asynchronous kernels may still read it.
	c.transient = append(c.transient, yBuf, qBuf, qsBuf, rsBuf)
	return y, nil
}

// V41FP4LaunchCount returns how many V41FP4GEMM kernels have run since the last
// reset. It drains the backend stream first, so the count is exact at return.
func (c *cudaBackend) V41FP4LaunchCount() (uint64, error) {
	if c == nil {
		return 0, ErrV41FP4Unavailable
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	var out C.ulonglong
	if st := C.fcuda_v41_fp4_launch_count(&out); st != 0 {
		return 0, fmt.Errorf("compute: V41 FP4 launch counter read failed (status %d)", int(st))
	}
	return uint64(out), nil
}

// V41FP4ResetLaunchCount zeroes the launch counter after draining the stream.
func (c *cudaBackend) V41FP4ResetLaunchCount() error {
	if c == nil {
		return ErrV41FP4Unavailable
	}
	cudaMu.Lock()
	defer cudaMu.Unlock()
	if st := C.fcuda_v41_fp4_reset_count(); st != 0 {
		return fmt.Errorf("compute: V41 FP4 launch counter reset failed (status %d)", int(st))
	}
	return nil
}
