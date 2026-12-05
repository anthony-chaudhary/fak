//go:build !amd64

package model

var awqTier = awqTierScalar

// awxMatRowsRangeAVX is the scalar fallback (just calls the portable implementation).
func awxMatRowsRangeAVX(qt *awqTensor, x, y []float32, lo, hi int) {
	awxMatRowsRange(qt, x, y, lo, hi)
}

// awxGemmRangeAVX is the scalar fallback (just calls the portable implementation).
func awxGemmRangeAVX(qt *awqTensor, X []float32, P int, Y []float32, lo, hi int) {
	awxGemmRange(qt, X, P, Y, lo, hi)
}
