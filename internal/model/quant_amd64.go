//go:build amd64

package model

import "os"

//go:noescape
func qdot8asm(qw, qx *int8, dw, dx *float32, nblk int) float32

//go:noescape
func qdot8asm512(qw, qx *int8, dw, dx *float32, nblk int) float32

//go:noescape
func qdot8gemv512(qw, qx *int8, dw, dx *float32, nblk int) float32

//go:noescape
func qdot8gemv512q16(qw *int8, qx *int16, dw, dx *float32, nblk int) float32

//go:noescape
func q8ToQ16Asm512(q *int8, q16 *int16, nblk int)

//go:noescape
func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)

//go:noescape
func xgetbv() (eax, edx uint32)

// qdot8 kernel tiers, fastest first. The active tier is resolved once at init.
const (
	tierScalar = iota
	tierAVX2
	tierAVX512
)

var qtier = resolveTier()

func resolveTier() int {
	want := tierAVX512
	switch os.Getenv("FAK_QKERNEL") {
	case "scalar":
		want = tierScalar
	case "avx2":
		want = tierAVX2
	case "avx512":
		want = tierAVX512
	}
	if want >= tierAVX512 && detectAVX512() {
		return tierAVX512
	}
	if want >= tierAVX2 && detectAVX2() {
		return tierAVX2
	}
	return tierScalar
}

func cpuFeatureBits(xcr0Mask uint32) (uint32, bool) {
	_, _, ecx1, _ := cpuid(1, 0)
	const osxsave = 1 << 27
	if ecx1&osxsave == 0 {
		return 0, false
	}
	xcr0, _ := xgetbv()
	if xcr0&xcr0Mask != xcr0Mask {
		return 0, false
	}
	_, ebx7, _, _ := cpuid(7, 0)
	return ebx7, true
}

func detectAVX2() bool {
	// bit1 = SSE (XMM) state, bit2 = AVX (YMM) state — both required for VEX-256.
	ebx7, ok := cpuFeatureBits(0x6)
	if !ok {
		return false
	}
	const avx2 = 1 << 5
	return ebx7&avx2 != 0
}

func detectAVX512() bool {
	// need XMM(1)+YMM(2)+opmask(5)+ZMM_Hi256(6)+Hi16_ZMM(7) state = 0xe6 for zmm ops.
	ebx7, ok := cpuFeatureBits(0xe6)
	if !ok {
		return false
	}
	const avx512f = 1 << 16
	const avx512bw = 1 << 30
	return ebx7&avx512f != 0 && ebx7&avx512bw != 0
}

func qdot8(qw []int8, dw []float32, qv q8Vec, nblk int) float32 {
	if nblk > 0 {
		switch qtier {
		case tierAVX512:
			return qdot8asm512(&qw[0], &qv.q[0], &dw[0], &qv.d[0], nblk)
		case tierAVX2:
			return qdot8asm(&qw[0], &qv.q[0], &dw[0], &qv.d[0], nblk)
		}
	}
	return qdot8scalar(qw, dw, qv, nblk)
}

func q8PreextendVec() bool {
	return qtier == tierAVX512
}

func extendQ8ToQ16(q []int8, q16 []int16, nblk int) {
	if nblk > 0 && qtier == tierAVX512 {
		q8ToQ16Asm512(&q[0], &q16[0], nblk)
		return
	}
	extendQ8ToQ16Scalar(q, q16, nblk)
}

func qdot8GEMV(qw []int8, dw []float32, qv q8Vec, nblk int) float32 {
	if nblk > 0 && qtier == tierAVX512 && len(qv.q16) >= nblk*qBlk {
		return qdot8gemv512q16(&qw[0], &qv.q16[0], &dw[0], &qv.d[0], nblk)
	}
	return qdot8(qw, dw, qv, nblk)
}

func qMatRowsRangeFast(qt *q8Tensor, qv q8Vec, y []float32, lo, hi int) bool {
	if qtier != tierAVX512 || qt.nblk <= 0 {
		return false
	}
	in, nblk := qt.in, qt.nblk
	if len(qv.q16) < nblk*qBlk {
		return false
	}
	for o := lo; o < hi; o++ {
		y[o] = qdot8gemv512q16(&qt.q[o*in], &qv.q16[0], &qt.d[o*nblk], &qv.d[0], nblk)
	}
	return true
}

func q8DecodeKernel() (kernel string, fused bool) {
	switch qtier {
	case tierAVX512:
		return "avx512", true
	case tierAVX2:
		return "avx2", false
	default:
		return "scalar", false
	}
}

//go:noescape
func qgemm8tile512(qw, qx *int8, dw, dx *float32, in, nblk, outStride int, dst *float32)

//go:noescape
func qgemm8tile512x1(qw, qx *int8, dw, dx *float32, in, nblk, outStride int, dst *float32)

//go:noescape
func qgemm8tile256(qw, qx *int8, dw, dx *float32, in, nblk, outStride int, dst *float32)

const qgemmMR = 5    // full AVX-512 tile rows; tails use bounded SIMD scratch
const qgemmMR256 = 3 // full AVX2 tile rows
const qgemmNR256 = 2 // full AVX2 tile tokens

func qGemm8(qt *q8Tensor, qp *q8Panel) []float32 {
	Y := make([]float32, qp.P*qt.out)
	qGemm8Into(qt, qp, Y)
	return Y
}

func qGemm8Into(qt *q8Tensor, qp *q8Panel, Y []float32) {
	if qgemmMode == qgemmModeLegacy {
		qGemm8legacyInto(qt, qp, Y)
		return
	}
	if qgemmMode == qgemmModeAccel && qGemm8AccelInto(qt, qp, Y) {
		return
	}
	if qtier == tierAVX2 {
		qGemm8avx2Into(qt, qp, Y)
		return
	}
	if qtier != tierAVX512 {
		qGemm8scalarInto(qt, qp, 16, Y)
		return
	}

	out, in, nblk, P := qt.out, qt.in, qt.nblk, qp.P
	Pmain := P &^ (4 - 1) // full NR=4 groups; tail uses bounded padding
	nTiles := out / qgemmMR

	tile := func(lo, hi int) {
		for tt := lo; tt < hi; tt++ {
			o := tt * qgemmMR
			for t := 0; t < Pmain; t += 4 {
				qgemm8tile512(
					&qt.q[o*in], &qp.q[t*in],
					&qt.d[o*nblk], &qp.d[t*nblk],
					in, nblk, out, &Y[t*out+o],
				)
			}
		}
	}
	if out*in*P < parThreshold {
		tile(0, nTiles)
	} else {
		parFor(nTiles, currentWorkerCount(), tile)
	}

	qGemm8avx512Remainder(qt, qp, Y, out, in, nblk, Pmain, nTiles)
}

func qGemm8avx512Remainder(qt *q8Tensor, qp *q8Panel, Y []float32, out, in, nblk, Pmain, nTiles int) {
	P := qp.P
	// Remainder rows (out % MR): the full four-token groups use the 1x4 tile.
	for o := nTiles * qgemmMR; o < out; o++ {
		qw := qt.q[o*in : o*in+in]
		dw := qt.d[o*nblk : o*nblk+nblk]
		for t := 0; t < Pmain; t += 4 {
			qgemm8tile512x1(&qw[0], &qp.q[t*in], &dw[0], &qp.d[t*nblk], in, nblk, out, &Y[t*out+o])
		}
	}
	// The padded token tail covers every row, including the row remainder.
	if !qGemm8SIMDTokenTail(qt, qp, Y, Pmain, true) {
		qGemm8CellRect(qt, qp, Y, 0, out, Pmain, P, 16, true)
	}
}

func qGemm8avx2Into(qt *q8Tensor, qp *q8Panel, Y []float32) {
	out, in, nblk, P := qt.out, qt.in, qt.nblk, qp.P
	Pmain := P &^ (qgemmNR256 - 1) // full NR=2 groups; tail uses bounded padding
	nTiles := out / qgemmMR256

	tile := func(lo, hi int) {
		for tt := lo; tt < hi; tt++ {
			o := tt * qgemmMR256
			for t := 0; t < Pmain; t += qgemmNR256 {
				qgemm8tile256(
					&qt.q[o*in], &qp.q[t*in],
					&qt.d[o*nblk], &qp.d[t*nblk],
					in, nblk, out, &Y[t*out+o],
				)
			}
		}
	}
	if out*in*P < parThreshold {
		tile(0, nTiles)
	} else {
		parFor(nTiles, currentWorkerCount(), tile)
	}

	// Row-tail token bulk and all-row token tail own disjoint rectangles.
	if !qGemm8AVX2RowTail(qt, qp, Y, nTiles*qgemmMR256, Pmain) {
		qGemm8CellRect(qt, qp, Y, nTiles*qgemmMR256, out, 0, Pmain, 8, false)
	}
	if !qGemm8SIMDTokenTail(qt, qp, Y, Pmain, false) {
		qGemm8CellRect(qt, qp, Y, 0, out, Pmain, P, 8, true)
	}
}

func qGemm8IntoMany(qp *q8Panel, targets ...qgemm8Target) {
	if len(targets) == 0 {
		return
	}
	if !qgemmGroup || qp.P > qgemmGroupMaxP || qgemmMode == qgemmModeLegacy || qgemmMode == qgemmModeAccel || qtier != tierAVX512 || len(targets) > 4 {
		for _, tg := range targets {
			qGemm8Into(tg.qt, qp, tg.Y)
		}
		return
	}

	type plan struct {
		tg         qgemm8Target
		start, end int
	}
	var plans [4]plan
	totalTiles := 0
	for i, tg := range targets {
		nTiles := tg.qt.out / qgemmMR
		plans[i] = plan{tg: tg, start: totalTiles, end: totalTiles + nTiles}
		totalTiles += nTiles
	}

	in, nblk, P := qp.in, qp.nblk, qp.P
	Pmain := P &^ (4 - 1)
	tile := func(lo, hi int) {
		for i := 0; i < len(targets); i++ {
			pl := plans[i]
			a, b := lo, hi
			if a < pl.start {
				a = pl.start
			}
			if b > pl.end {
				b = pl.end
			}
			if a >= b {
				continue
			}
			qt, Y := pl.tg.qt, pl.tg.Y
			for tt := a; tt < b; tt++ {
				o := (tt - pl.start) * qgemmMR
				for t := 0; t < Pmain; t += 4 {
					qgemm8tile512(
						&qt.q[o*in], &qp.q[t*in],
						&qt.d[o*nblk], &qp.d[t*nblk],
						in, nblk, qt.out, &Y[t*qt.out+o],
					)
				}
			}
		}
	}
	if totalTiles*qgemmMR*in*P < parThreshold {
		tile(0, totalTiles)
	} else {
		parFor(totalTiles, currentWorkerCount(), tile)
	}

	for _, tg := range targets {
		qt, Y := tg.qt, tg.Y
		out := qt.out
		nTiles := out / qgemmMR
		qGemm8avx512Remainder(qt, qp, Y, out, in, nblk, Pmain, nTiles)
	}
}
