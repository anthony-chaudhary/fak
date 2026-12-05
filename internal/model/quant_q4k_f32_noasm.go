//go:build !amd64

package model

func q4kMatRowsRangeArch(qt *q4kTensor, x, y []float32, lo, hi int) bool                { return false }
func q4kMatRowsRangeArchRaw(raw []byte, qt *q4kTensor, x, y []float32, lo, hi int) bool { return false }
