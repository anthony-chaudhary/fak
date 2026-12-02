// SPDX-License-Identifier: Apache-2.0
package compute

import "fmt"

// V41FP4Handle is an opaque resident NVFP4 dense weight. Its concrete type exists
// only in cuda builds, so the model layer holds it through this interface and
// compiles the same way with or without the cuda tag.
type V41FP4Handle interface {
	Free()
}

// V41FP4DenseBackend is the DS4.1 FP4 dense-GEMM surface the model layer binds
// to. The CUDA backend satisfies it through an adapter registered by the
// cuda-tagged file; a test double can implement it directly.
type V41FP4DenseBackend interface {
	V41FP4Available() bool
	V41FP4UploadWeight(packed, scales []byte, tensorScale float32, n, k int) (V41FP4Handle, error)
	V41FP4GEMM(w V41FP4Handle, x Tensor, m int) (Tensor, error)
	V41FP4LaunchCount() (uint64, error)
}

// v41FP4CUDAAdapter is set by the cuda-tagged init. It is nil in untagged builds,
// where no backend can provide native FP4 MMA.
var v41FP4CUDAAdapter func(Backend) (V41FP4DenseBackend, bool)

// V41FP4DenseOf returns the FP4 dense surface of be when it has one.
func V41FP4DenseOf(be Backend) (V41FP4DenseBackend, bool) {
	if be == nil {
		return nil, false
	}
	if d, ok := be.(V41FP4DenseBackend); ok {
		return d, true
	}
	if v41FP4CUDAAdapter != nil {
		return v41FP4CUDAAdapter(be)
	}
	return nil, false
}

const (
	v41FP4Q5KBlockWeights = 256
	v41FP4Q5KBlockBytes   = 176
)

// V41FP4DequantQ5K expands a GGUF Q5_K payload of out rows by in columns to F32
// with the same super-block decoder the CPU kernels use. The source is the real
// GGUF layout, so the requant test measures the production dequant, not a copy.
func V41FP4DequantQ5K(raw []byte, out, in int) ([]float32, error) {
	if out <= 0 || in <= 0 || in%v41FP4Q5KBlockWeights != 0 {
		return nil, fmt.Errorf("%w: Q5_K shape %dx%d", ErrNVFP4Shape, out, in)
	}
	nblk := in / v41FP4Q5KBlockWeights
	if len(raw) != out*nblk*v41FP4Q5KBlockBytes {
		return nil, fmt.Errorf("%w: Q5_K payload %d bytes, want %d", ErrNVFP4Input, len(raw), out*nblk*v41FP4Q5KBlockBytes)
	}
	dst := make([]float32, out*in)
	for r := 0; r < out; r++ {
		for b := 0; b < nblk; b++ {
			off := (r*nblk + b) * v41FP4Q5KBlockBytes
			dequantQ5K(dst[r*in+b*v41FP4Q5KBlockWeights:r*in+(b+1)*v41FP4Q5KBlockWeights], raw[off:off+v41FP4Q5KBlockBytes])
		}
	}
	return dst, nil
}
