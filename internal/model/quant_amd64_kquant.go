//go:build amd64

package model

//go:noescape
func q5kReduceRowAsmAVX2(row *byte, nblk int, qx *int8, Isum, Ssum *int32)

var q5kUseVNNI byte = func() byte {
	if q4kVNNI { // same CPUID gate (AVX512 + VNNI ECX bit 11), same FAK_QKERNEL pin
		return 1
	}
	return 0
}()

func q5kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	if nblk > 0 && qtier >= tierAVX2 {
		q5kReduceRowAsmAVX2(&row[0], nblk, &qx[0], &IS[0], &SS[0])
		return
	}
	q5kReduceRowScalar(row, nblk, qx, IS, SS)
}

//go:noescape
func q6kReduceRowAsmAVX2(row *byte, nblk int, qx *int8, Isum, Ssum *int32)

var q6kUseVNNI byte = func() byte {
	if q4kVNNI { // same CPUID gate (AVX512 + VNNI ECX bit 11), same FAK_QKERNEL pin as Q4_K/Q5_K
		return 1
	}
	return 0
}()

func q6kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	if nblk > 0 && qtier >= tierAVX2 {
		q6kReduceRowAsmAVX2(&row[0], nblk, &qx[0], &IS[0], &SS[0])
		return
	}
	q6kReduceRowScalar(row, nblk, qx, IS, SS)
}
