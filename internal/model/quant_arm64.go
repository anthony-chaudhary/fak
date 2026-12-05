//go:build arm64 && !(fakaccel && darwin && cgo)

package model

import (
	"encoding/binary"
	"os"
	"runtime"
)

//go:noescape
func qdot8asm(qw, qx *int8, dw, dx *float32, nblk int) float32

//go:noescape
func qdot8amortNEON(qw, qx *int8, dw, dx *float32, nblk int) float32

const (
	tierScalar = iota
	tierNEON
	tierAmort
)

var qkernelTier = resolveQKernelTier()

var neonDot = qkernelTier >= tierNEON

func resolveQKernelTier() int {
	switch os.Getenv("FAK_QKERNEL") {
	case "scalar":
		return tierScalar
	case "neon", "sdot", "asimddp":
		return tierNEON // operator asserts the hardware; the asm is built in regardless
	case "amort", "i8mm", "smmla":
		return tierAmort
	}
	if detectDotProd() {
		return tierNEON
	}
	return tierScalar
}

func detectDotProd() bool {
	switch runtime.GOOS {
	case "darwin", "ios":
		return true
	case "linux", "android":
		return linuxHasASIMDDP()
	default:
		return false
	}
}

func linuxHasASIMDDP() bool {
	return linuxAuxvHas(16, 1<<20)
}

func linuxAuxvHas(entry, mask uint64) bool {
	b, err := os.ReadFile("/proc/self/auxv")
	if err != nil {
		return false
	}
	// auxv is a flat array of (uint64 type, uint64 value) pairs, terminated by type 0.
	for i := 0; i+16 <= len(b); i += 16 {
		typ := binary.LittleEndian.Uint64(b[i:])
		val := binary.LittleEndian.Uint64(b[i+8:])
		if typ == entry {
			return val&mask != 0
		}
		if typ == 0 {
			break
		}
	}
	return false
}

var i8mmAvailable = detectI8MM()

func detectI8MM() bool {
	switch runtime.GOOS {
	case "darwin", "ios":
		return true
	case "linux", "android":
		return linuxHasI8MM()
	default:
		return false
	}
}

func linuxHasI8MM() bool {
	return linuxAuxvHas(26, 1<<13)
}

func qdot8(qw []int8, dw []float32, qv q8Vec, nblk int) float32 {
	if neonDot && nblk > 0 {
		return qdot8asm(&qw[0], &qv.q[0], &dw[0], &qv.d[0], nblk)
	}
	return qdot8scalar(qw, dw, qv, nblk)
}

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
	if !neonDot {
		qGemm8scalarInto(qt, qp, 4, Y)
		return
	}
	if armUseTile {
		qGemm8TileInto(qt, qp, Y)
		return
	}
	out, in, nblk, P := qt.out, qt.in, qt.nblk, qp.P
	Pmain := P &^ 3   // tokens handled 4-at-a-time
	Omain := out &^ 1 // rows handled in 2-row bands by the 2×4 tile (73 MAC/ns/core; ~2.7× row4)
	tileRow := func(lo, hi int) {
		for p := lo; p < hi; p++ {
			o := p * 2
			for t := 0; t < Pmain; t += 4 {
				qgemm8tile2x4NEON(&qt.q[o*in], &qp.q[t*in], &qt.d[o*nblk], &qp.d[t*nblk], in, nblk, out, &Y[t*out+o])
			}
			for t := Pmain; t < P; t++ {
				qx := qp.q[t*in : t*in+in]
				dx := qp.d[t*nblk : t*nblk+nblk]
				Y[t*out+o] = qgemm8cell(qt.q[o*in:o*in+in], qt.d[o*nblk:o*nblk+nblk], qx, dx, nblk, 4)
				Y[t*out+o+1] = qgemm8cell(qt.q[(o+1)*in:(o+1)*in+in], qt.d[(o+1)*nblk:(o+1)*nblk+nblk], qx, dx, nblk, 4)
			}
		}
	}
	nPairs := Omain / 2
	if out*in*P < parThreshold {
		tileRow(0, nPairs)
	} else {
		parFor(nPairs, currentWorkerCount(), tileRow)
	}
	// odd last row (out%2): the 1×4 row kernel + cell remainder.
	if Omain < out {
		o := out - 1
		qw := qt.q[o*in : o*in+in]
		dw := qt.d[o*nblk : o*nblk+nblk]
		for t := 0; t < Pmain; t += 4 {
			qgemm8row4NEON(&qw[0], &qp.q[t*in], &dw[0], &qp.d[t*nblk], in, nblk, out, &Y[t*out+o])
		}
		qGemm8CellRect(qt, qp, Y, o, o+1, Pmain, P, 4, false)
	}
}

func qGemm8IntoMany(qp *q8Panel, targets ...qgemm8Target) {
	for _, tg := range targets {
		qGemm8Into(tg.qt, qp, tg.Y)
	}
}

func q8PreextendVec() bool { return false }

func extendQ8ToQ16(q []int8, q16 []int16, nblk int) {
	extendQ8ToQ16Scalar(q, q16, nblk)
}

func qdot8GEMV(qw []int8, dw []float32, qv q8Vec, nblk int) float32 {
	if neonDot && nblk > 0 {
		if qkernelTier >= tierAmort {
			return qdot8amortNEON(&qw[0], &qv.q[0], &dw[0], &qv.d[0], nblk)
		}
		return qdot8unroll4NEON(&qw[0], &qv.q[0], &dw[0], &qv.d[0], nblk)
	}
	return qdot8(qw, dw, qv, nblk)
}

func qMatRowsRangeFast(qt *q8Tensor, qv q8Vec, y []float32, lo, hi int) bool {
	return false
}

func q8DecodeKernel() (kernel string, fused bool) {
	switch qkernelTier {
	case tierAmort:
		return "neon-amort", false
	case tierNEON:
		return "neon", false
	default:
		return "scalar", false
	}
}
