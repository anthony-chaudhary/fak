//go:build !amd64

package model

func iq3xxsDequantSuperBlockArch(dst []float32, blk []byte) bool { return false }
