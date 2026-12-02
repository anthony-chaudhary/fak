//go:build cuda && cgo

// SPDX-License-Identifier: Apache-2.0
package compute

// The CUDA methods return the concrete *V41FP4Weight. The model layer talks to
// every backend through V41FP4DenseBackend, so this adapter widens the handle to
// the interface. A nil concrete pointer is never returned as a non-nil handle.
type cudaV41FP4Dense struct{ c *cudaBackend }

func init() {
	v41FP4CUDAAdapter = func(be Backend) (V41FP4DenseBackend, bool) {
		c, ok := be.(*cudaBackend)
		if !ok || c == nil {
			return nil, false
		}
		return cudaV41FP4Dense{c: c}, true
	}
}

func (a cudaV41FP4Dense) V41FP4Available() bool { return a.c.V41FP4Available() }

func (a cudaV41FP4Dense) V41FP4UploadWeight(packed, scales []byte, tensorScale float32, n, k int) (V41FP4Handle, error) {
	w, err := a.c.V41FP4UploadWeight(packed, scales, tensorScale, n, k)
	if err != nil {
		return nil, err
	}
	if w == nil {
		return nil, ErrV41FP4Unavailable
	}
	return w, nil
}

func (a cudaV41FP4Dense) V41FP4GEMM(h V41FP4Handle, x Tensor, m int) (Tensor, error) {
	w, ok := h.(*V41FP4Weight)
	if !ok || w == nil {
		return Tensor{}, ErrV41FP4Unavailable
	}
	return a.c.V41FP4GEMM(w, x, m)
}

func (a cudaV41FP4Dense) V41FP4LaunchCount() (uint64, error) { return a.c.V41FP4LaunchCount() }
