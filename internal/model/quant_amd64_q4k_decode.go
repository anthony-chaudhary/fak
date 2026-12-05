//go:build amd64

package model

import (
	"encoding/binary"
	"math"
)

//go:noescape
func q4kRowDotF32FMA(row *byte, x *float32, nblk int, ds *float32, ms *float32, xsum *float32) float32

func q4kMatRowsRangeAffine(qt *q4kTensor, x, y []float32, lo, hi int, xsum []float32) bool {
	if qtier < tierAVX2 || qt.nblk == 0 {
		return false
	}
	nblk := qt.nblk
	ds := make([]float32, nblk*8)
	ms := make([]float32, nblk*8)
	rowBytes := qt.q4kRowBytes()
	for o := lo; o < hi; o++ {
		row := qt.raw[o*rowBytes : o*rowBytes+rowBytes]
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
		y[o] = q4kRowDotF32FMA(&row[0], &x[0], nblk, &ds[0], &ms[0], &xsum[0])
	}
	return true
}
