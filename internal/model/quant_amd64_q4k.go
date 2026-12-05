//go:build amd64

package model

import "os"

//go:noescape
func q4kReduceRowAsmAVX2(row *byte, nblk int, qx *int8, Isum, Ssum *int32)

//go:noescape
func q4kReduceRowAsmVNNI(row *byte, nblk int, qx *int8, Isum, Ssum *int32)

var q4kVNNI = func() bool {
	switch os.Getenv("FAK_QKERNEL") {
	case "scalar", "avx2":
		return false
	}
	return detectAVX512() && detectAVX512VNNI()
}()

func detectAVX512VNNI() bool {
	_, _, ecx7, _ := cpuid(7, 0)
	const avx512vnni = 1 << 11
	return ecx7&avx512vnni != 0
}

func q4kExtractOnceGemmEnabled() bool {
	return true
}

func q4kGemmExtractOnceInt8IntoArch(qt *q4kTensor, qp *q8Panel, Y []float32) bool {
	if qgemmMode == qgemmModeLegacy || qgemmMode == qgemmModeAccel ||
		(qtier != tierAVX2 && qtier != tierAVX512) ||
		qt.out <= 0 || qt.in <= 0 || qt.nblk <= 0 || qp.P <= 0 ||
		qp.in != qt.in || qp.nblk != qt.nblk*8 {
		return false
	}
	q4kGemmExtractOnceInt8IntoAMD64(qt, qp, Y)
	return true
}

func q4kReduceRow(row []byte, nblk int, qx []int8, IS, SS []int32) {
	if nblk > 0 {
		if q4kVNNI {
			q4kReduceRowAsmVNNI(&row[0], nblk, &qx[0], &IS[0], &SS[0])
			return
		}
		if qtier >= tierAVX2 {
			q4kReduceRowAsmAVX2(&row[0], nblk, &qx[0], &IS[0], &SS[0])
			return
		}
	}
	q4kReduceRowScalar(row, nblk, qx, IS, SS)
}
