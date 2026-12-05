package model

import (
	"encoding/binary"
	"math"
)

var q4kSDOTForce int

func setQ4KSDOTForTest(on bool) {
	if on {
		q4kSDOTForce = 1
	} else {
		q4kSDOTForce = -1
	}
}

func q4kReduceRowScalar(row []byte, nblk int, qx []int8, IS, SS []int32) {
	for b := 0; b < nblk; b++ {
		blk := row[b*q4kBlockBytes : (b+1)*q4kBlockBytes]
		q := blk[16:q4kBlockBytes]
		base := b * 8
		qi := 0
		for k := 0; k < 4; k++ {
			// Sub-block 2k: 32 low nibbles of q[qi:qi+32], activation qx[(base+2k)*32:].
			qxA := qx[(base+2*k)*32:]
			var IA, SA int32
			for l := 0; l < 32; l++ {
				IA += int32(q[qi+l]&0x0f) * int32(qxA[l])
				SA += int32(qxA[l])
			}
			IS[base+2*k] = IA
			SS[base+2*k] = SA
			// Sub-block 2k+1: 32 high nibbles (>>4), activation qx[(base+2k+1)*32:].
			qxB := qx[(base+2*k+1)*32:]
			var IB, SB int32
			for l := 0; l < 32; l++ {
				IB += int32(q[qi+l]>>4) * int32(qxB[l])
				SB += int32(qxB[l])
			}
			IS[base+2*k+1] = IB
			SS[base+2*k+1] = SB
			qi += 32
		}
	}
}

func q4kCombineRow(row []byte, nblk int, dx []float32, IS, SS []int32) float32 {
	var acc float32
	for b := 0; b < nblk; b++ {
		blk := row[b*q4kBlockBytes : (b+1)*q4kBlockBytes]
		d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
		min := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[2:])))
		scales := blk[4 : 4+12]
		base := b * 8
		for s := 0; s < 8; s++ {
			sc, m := GetScaleMinK4(s, scales)
			ws, wm := d*float32(sc), min*float32(m)
			dxs := dx[base+s]
			acc += (float32(IS[base+s]) * ws) * dxs
			acc -= (float32(SS[base+s]) * wm) * dxs
		}
	}
	return acc
}

func q4kMatRowsRangeInt8(qt *q4kTensor, qv q8Vec, y []float32, lo, hi int) {
	q4kMatRowsRangeInt8Raw(qt.raw, qt, qv, y, lo, hi)
}

func q4kMatRowsRangeInt8Raw(raw []byte, qt *q4kTensor, qv q8Vec, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	nblk := qt.nblk
	IS := make([]int32, nblk*8)
	SS := make([]int32, nblk*8)
	rowBytes := qt.q4kRowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes:]
		q4kReduceRow(row, nblk, qv.q, IS, SS)
		y[o] = q4kCombineRow(row, nblk, qv.d, IS, SS)
	}
}
