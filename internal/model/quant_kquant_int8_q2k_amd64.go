//go:build amd64

package model

func q2kReduceRowAsmAVX2(row *byte, nblk int, qx *int8, Isum, Ssum *int32)

var q2kUseVNNI byte = func() byte {
	if q4kVNNI { // same CPUID gate (AVX512 + VNNI ECX bit 11), same FAK_QKERNEL pin
		return 1
	}
	return 0
}()

func q2kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	if nblk > 0 && qtier >= tierAVX2 {
		q2kReduceRowAsmAVX2(&row[0], nblk, &qx[0], &IS[0], &SS[0])
		return
	}
	q2kReduceRowScalar(row, nblk, qx, IS, SS)
}
