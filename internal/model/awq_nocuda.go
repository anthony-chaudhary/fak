//go:build !cuda || !awqcuda

package model

// awqMatRowsCUDA is the CPU fallback when CUDA is not compiled in.
func awqMatRowsCUDA(qt *awqTensor, x []float32) []float32 {
	return awqMatRows(qt, x)
}

// awqGemmCUDA is the CPU fallback when CUDA is not compiled in.
func awqGemmCUDA(qt *awqTensor, X []float32, P int) []float32 {
	return awqGemm(qt, X, P)
}
