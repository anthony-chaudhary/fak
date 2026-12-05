//go:build arm64 && !(fakaccel && darwin && cgo)

package model

//go:noescape
func quantizeRowAsmNEON(x *float32, q *int8, d *float32, nblk int)

func quantizeRowQ8(x []float32, q []int8, d []float32, nblk int) {
	if neonDot && nblk > 0 {
		quantizeRowAsmNEON(&x[0], &q[0], &d[0], nblk)
		return
	}
	quantizeRowQ8scalar(x, q, d, nblk)
}
