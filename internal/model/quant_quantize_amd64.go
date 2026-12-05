//go:build amd64

package model

//go:noescape
func quantizeRowAsm512(x *float32, q *int8, d *float32, nblk int)

//go:noescape
func quantizeRowAsm256(x *float32, q *int8, d *float32, nblk int) (done int)

func quantizeRowQ8(x []float32, q []int8, d []float32, nblk int) {
	if nblk > 0 && qtier == tierAVX512 {
		quantizeRowAsm512(&x[0], &q[0], &d[0], nblk)
		return
	}
	if nblk > 0 && qtier == tierAVX2 && nblk <= len(x)/qBlk && nblk <= len(q)/qBlk && nblk <= len(d) {
		done := quantizeRowAsm256(&x[0], &q[0], &d[0], nblk)
		if done == nblk {
			return
		}
		quantizeRowQ8scalar(x[done*qBlk:], q[done*qBlk:], d[done:], nblk-done)
		return
	}
	quantizeRowQ8scalar(x, q, d, nblk)
}
