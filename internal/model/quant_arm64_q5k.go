//go:build arm64 && !(fakaccel && darwin && cgo)

package model

//go:noescape
func q5kReduceRowAsm(row *byte, nblk int, qx *int8, IS, SS *int32)

func q5kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	if neonDot && nblk > 0 {
		q5kReduceRowAsm(&row[0], nblk, &qx[0], &IS[0], &SS[0])
		return
	}
	q5kReduceRowScalar(row, nblk, qx, IS, SS)
}
