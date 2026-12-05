package model

import (
	"encoding/binary"
	"math"
	"os"
)

var kQuantSDOTForce int

func setKQuantSDOTForTest(on bool) {
	if on {
		kQuantSDOTForce = 1
	} else {
		kQuantSDOTForce = -1
	}
}

var kQuantSDOTDefault = func() bool {
	switch os.Getenv("FAK_KQ_INT8") {
	case "1", "on", "true":
		return true
	}
	return false
}()

func kQuantSDOTEnabled(kind kQuantKind) bool {
	switch kind {
	case kindQ5K, kindQ6K, kindQ8_0, kindQ4_0, kindQ2K:
	default:
		return false
	}
	if kQuantSDOTForce != 0 {
		return kQuantSDOTForce > 0
	}
	return kQuantSDOTDefault
}

func q5kReduceRowScalar(row []byte, nblk int, qx []int8, IS, SS []int32) {
	for b := 0; b < nblk; b++ {
		blk := row[b*q5kBlockBytes : (b+1)*q5kBlockBytes]
		qh := blk[4+12 : 4+12+qkK/8]
		ql := blk[4+12+qkK/8 : q5kBlockBytes]
		base := b * 8
		qi := 0
		s := 0
		u1, u2 := byte(1), byte(2)
		for j := 0; j < qkK; j += 64 {
			// sub-block s (low nibble of 32 bytes + qh bit u1)
			xLo := qx[(base+s)*32:]
			var iLo, sLo int32
			for l := 0; l < 32; l++ {
				var q5 int32 = int32(ql[qi+l] & 0x0f)
				if qh[l]&u1 != 0 {
					q5 += 16
				}
				xv := int32(xLo[l])
				iLo += q5 * xv
				sLo += xv
			}
			IS[base+s] = iLo
			SS[base+s] = sLo
			// sub-block s+1 (high nibble of the same 32 bytes + qh bit u2)
			xHi := qx[(base+s+1)*32:]
			var iHi, sHi int32
			for l := 0; l < 32; l++ {
				var q5 int32 = int32(ql[qi+l] >> 4)
				if qh[l]&u2 != 0 {
					q5 += 16
				}
				xv := int32(xHi[l])
				iHi += q5 * xv
				sHi += xv
			}
			IS[base+s+1] = iHi
			SS[base+s+1] = sHi
			qi += 32
			s += 2
			u1 <<= 2
			u2 <<= 2
		}
	}
}

func kQuantCombineRow(row []byte, nblk int, dx []float32, IS, SS []int32) float32 {
	var acc float32
	for b := 0; b < nblk; b++ {
		blk := row[b*q5kBlockBytes : (b+1)*q5kBlockBytes]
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

func q5kMatRowsRangeInt8(qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	q5kMatRowsRangeInt8Raw(qt.raw, qt, qv, y, lo, hi)
}

func q5kMatRowsRangeInt8Raw(raw []byte, qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	nsub := qt.nblk * 8
	IS := make([]int32, nsub)
	SS := make([]int32, nsub)
	qx := qv.q
	dx := qv.d
	rowBytes := qt.rowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes : (o+1)*rowBytes]
		q5kReduceRow(row, qt.nblk, qx, IS, SS)
		y[o] = kQuantCombineRow(row, qt.nblk, dx, IS, SS)
	}
}
