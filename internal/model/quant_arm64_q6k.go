//go:build arm64 && !(fakaccel && darwin && cgo)

package model

//go:noescape
func q6kReduceRowAsm(row *byte, nblk int, qx *int8, IS, SS *int32)

func q6kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	if neonDot && nblk > 0 {
		q6kReduceRowAsm(&row[0], nblk, &qx[0], &IS[0], &SS[0])
		return
	}
	q6kReduceRowScalar(row, nblk, qx, IS, SS)
}
