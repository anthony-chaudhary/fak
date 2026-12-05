package model

import (
	"github.com/anthony-chaudhary/fak/internal/compute"
)

func ciqMatRowsRangeInt8(qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	ciqMatRowsRangeInt8Raw(qt.raw, qt, qv, y, lo, hi)
}

func ciqMatRowsRangeInt8Raw(raw []byte, qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	qx := qv.q
	dx := qv.d
	rowBytes := qt.rowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes : (o+1)*rowBytes]
		switch qt.kind {
		case kindQ4_0:
			y[o] = compute.VecDotQ4_0Q8_0(row, qt.nblk, qx, dx)
		default: // kindQ8_0
			y[o] = compute.VecDotQ8_0Q8_0(row, qt.nblk, qx, dx)
		}
	}
}
