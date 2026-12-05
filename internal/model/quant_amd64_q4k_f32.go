//go:build amd64

package model

import (
	"encoding/binary"
	"math"
)

//go:noescape
func q4kRowDotF32AVX2(row *byte, x *float32, nblk int, ds *float32, ms *float32) float32

func q4kMatRowsRangeArch(qt *q4kTensor, x, y []float32, lo, hi int) bool {
	return q4kMatRowsRangeArchRaw(qt.raw, qt, x, y, lo, hi)
}

func q4kMatRowsRangeArchRaw(raw []byte, qt *q4kTensor, x, y []float32, lo, hi int) bool {
	if len(raw) == 0 {
		raw = qt.raw
	}
	if qtier < tierAVX2 || qt.nblk == 0 {
		return false
	}
	nblk := qt.nblk
	const stackBlocks = 128 // 32,768 input elements.
	var dsLocal, msLocal [stackBlocks * 8]float32
	var ds, ms []float32
	if nblk <= stackBlocks {
		ds, ms = dsLocal[:nblk*8], msLocal[:nblk*8]
	} else {
		ds, ms = make([]float32, nblk*8), make([]float32, nblk*8)
	}
	rowBytes := qt.q4kRowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes : o*rowBytes+rowBytes]
		for b := 0; b < nblk; b++ {
			blk := row[b*q4kBlockBytes:]
			d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
			mn := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[2:])))
			scales := blk[4 : 4+12]
			base := b * 8
			for s := 0; s < 8; s++ {
				sc, m := GetScaleMinK4(s, scales)
				ds[base+s] = d * float32(sc)
				ms[base+s] = mn * float32(m)
			}
		}
		y[o] = q4kRowDotF32AVX2(&row[0], &x[0], nblk, &ds[0], &ms[0])
	}
	return true
}
