package model

import (
	"math"
	"os"
	"runtime"
)

const (
	qgemmModeLegacy = "legacy"
	qgemmModeTile   = "tile"
	qgemmModeAccel  = "accel"
)

var qgemmMode = initQGemmMode()

func initQGemmMode() string {
	env, ok := os.LookupEnv("FAK_QGEMM")
	return resolveQGemmMode(env, ok, runtime.GOARCH)
}

var qgemmGroup = initQGemmGroup()

func initQGemmGroup() bool {
	switch os.Getenv("FAK_QGEMM_GROUP") {
	case "0", "false", "False", "FALSE", "off", "OFF":
		return false
	default:
		return true
	}
}

var qgemmGroupMaxP = envIntMin("FAK_QGEMM_GROUP_MAXP", 1, 1024)

func resolveQGemmMode(env string, envSet bool, goarch string) string {
	if envSet {
		return env
	}
	if goarch == "arm64" && qgemmAccelDefault() {
		return qgemmModeAccel
	}
	return qgemmModeTile
}

type q8Panel struct {
	q           []int8    // P*in codes: token t, block b, byte i at q[t*in + b*qBlk + i]
	d           []float32 // P*nblk scales: token t, block b at d[t*nblk + b]
	f32         []float32 // original f32 panel, used only by the opt-in Accelerate path
	P, in, nblk int
}

type qgemm8Target struct {
	qt *q8Tensor
	Y  []float32
}

func quantizeBatchPanel(X []float32, P, width int) *q8Panel {
	qp := &q8Panel{}
	quantizeBatchPanelInto(qp, X, P, width)
	return qp
}

var q8PanelBuildHook func(P, width int)

func quantizeBatchPanelInto(qp *q8Panel, X []float32, P, width int) {
	if width%qBlk != 0 {
		panic("model: Q8_0 activation width not a multiple of 32")
	}
	if q8PanelBuildHook != nil {
		q8PanelBuildHook(P, width)
	}
	q8RememberAccelPanel(qp, X[:P*width])
	nblk := width / qBlk
	if cap(qp.q) < P*width {
		qp.q = make([]int8, P*width)
	} else {
		qp.q = qp.q[:P*width]
	}
	if cap(qp.d) < P*nblk {
		qp.d = make([]float32, P*nblk)
	} else {
		qp.d = qp.d[:P*nblk]
	}
	qp.P, qp.in, qp.nblk = P, width, nblk
	parForWork(P, currentWorkerCount(), width, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			quantizeRowQ8(X[t*width:(t+1)*width], qp.q[t*width:(t+1)*width], qp.d[t*nblk:(t+1)*nblk], nblk)
		}
	})
}

func qgemm8cell(qw []int8, dw []float32, qx []int8, dx []float32, nblk, lanes int) float32 {
	if lanes != 16 && lanes != 8 && lanes != 4 {
		panic("model: qgemm8cell lanes must be 16, 8, or 4")
	}
	var acc [16]float32
	for b := 0; b < nblk; b++ {
		wb := qw[b*qBlk : b*qBlk+qBlk]
		xb := qx[b*qBlk : b*qBlk+qBlk]
		var p [16]int32
		if lanes == 16 {
			for k := 0; k < 16; k++ {
				p[k] = int32(wb[2*k])*int32(xb[2*k]) + int32(wb[2*k+1])*int32(xb[2*k+1])
			}
		} else if lanes == 8 { // AVX2 sums the two 16-byte halves into the same lane
			for k := 0; k < 8; k++ {
				p[k] = int32(wb[2*k])*int32(xb[2*k]) + int32(wb[2*k+1])*int32(xb[2*k+1]) +
					int32(wb[16+2*k])*int32(xb[16+2*k]) + int32(wb[16+2*k+1])*int32(xb[16+2*k+1])
			}
		} else { // lanes == 4: NEON SDOT accumulates four byte-pairs per q lane, per half.
			for k := 0; k < 4; k++ {
				var sum int32
				for j := 0; j < 4; j++ {
					sum += int32(wb[4*k+j])*int32(xb[4*k+j]) +
						int32(wb[16+4*k+j])*int32(xb[16+4*k+j])
				}
				p[k] = sum
			}
		}
		s := dw[b] * dx[b]
		for k := 0; k < lanes; k++ {
			acc[k] = float32(math.FMA(float64(p[k]), float64(s), float64(acc[k])))
		}
	}
	if lanes == 16 {
		for k := 0; k < 8; k++ {
			acc[k] += acc[k+8]
		}
	}
	if lanes != 4 {
		for k := 0; k < 4; k++ {
			acc[k] += acc[k+4]
		}
	}
	acc[0] += acc[2]
	acc[1] += acc[3]
	return acc[0] + acc[1]
}

func qGemm8CellRect(qt *q8Tensor, qp *q8Panel, dst []float32, rowLo, rowHi, tokenLo, tokenHi, lanes int, tokenMajor bool) {
	if tokenMajor {
		for token := tokenLo; token < tokenHi; token++ {
			qx := qp.q[token*qp.in : (token+1)*qp.in]
			dx := qp.d[token*qp.nblk : (token+1)*qp.nblk]
			for row := rowLo; row < rowHi; row++ {
				qGemm8CellAt(qt, dst, row, token, qx, dx, lanes)
			}
		}
		return
	}
	for row := rowLo; row < rowHi; row++ {
		for token := tokenLo; token < tokenHi; token++ {
			qx := qp.q[token*qp.in : (token+1)*qp.in]
			dx := qp.d[token*qp.nblk : (token+1)*qp.nblk]
			qGemm8CellAt(qt, dst, row, token, qx, dx, lanes)
		}
	}
}

func qGemm8CellAt(qt *q8Tensor, dst []float32, row, token int, qx []int8, dx []float32, lanes int) {
	qw := qt.q[row*qt.in : (row+1)*qt.in]
	dw := qt.d[row*qt.nblk : (row+1)*qt.nblk]
	dst[token*qt.out+row] = qgemm8cell(qw, dw, qx, dx, qt.nblk, lanes)
}

func qGemm8scalar(qt *q8Tensor, qp *q8Panel, lanes int) []float32 {
	Y := make([]float32, qp.P*qt.out)
	qGemm8scalarInto(qt, qp, lanes, Y)
	return Y
}

func qGemm8scalarInto(qt *q8Tensor, qp *q8Panel, lanes int, Y []float32) {
	out, in, P := qt.out, qt.in, qp.P
	body := func(lo, hi int) {
		qGemm8CellRect(qt, qp, Y, lo, hi, 0, P, lanes, false)
	}
	if out*in*P < parThreshold {
		body(0, out)
		return
	}
	parFor(out, currentWorkerCount(), body)
}

func qGemm8legacy(qt *q8Tensor, qp *q8Panel) []float32 {
	Y := make([]float32, qp.P*qt.out)
	qGemm8legacyInto(qt, qp, Y)
	return Y
}

// qGemm8legacyInto is qGemm8legacy writing into a caller-provided Y (the buffer-reuse form).
func qGemm8legacyInto(qt *q8Tensor, qp *q8Panel, Y []float32) {
	out, in, nblk, P := qt.out, qt.in, qt.nblk, qp.P
	body := func(lo, hi int) {
		for o := lo; o < hi; o++ {
			qw := qt.q[o*in : o*in+in]
			dw := qt.d[o*nblk : o*nblk+nblk]
			for t := 0; t < P; t++ {
				qv := q8Vec{q: qp.q[t*in : t*in+in], d: qp.d[t*nblk : t*nblk+nblk], nblk: nblk}
				Y[t*out+o] = qdot8(qw, dw, qv, nblk)
			}
		}
	}
	if out*in*P < parThreshold {
		body(0, out)
		return
	}
	parFor(out, currentWorkerCount(), body)
}
