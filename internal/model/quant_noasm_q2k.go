//go:build !amd64

package model

func q2kDequantSuperBlockArch(dst []float32, blk []byte) bool {
	return false
}
