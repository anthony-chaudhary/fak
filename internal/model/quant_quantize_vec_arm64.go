//go:build arm64 && !(fakaccel && darwin && cgo)

package model

//go:noescape
func quantizeVecAsmNEON(x *float32, q *int8, d *float32, nblk int)

func quantizeVecQ8NEON(x []float32) q8Vec {
	in := len(x)
	if in%qBlk != 0 {
		panic("model: Q8_0 activation length not a multiple of 32")
	}
	nblk := in / qBlk
	qv := q8Vec{q: make([]int8, in), d: make([]float32, nblk), nblk: nblk}
	if neonDot && nblk > 0 {
		quantizeVecAsmNEON(&x[0], &qv.q[0], &qv.d[0], nblk)
	} else {
		quantizeRowQ8scalar(x, qv.q, qv.d, nblk)
	}
	return qv
}
