package model

import (
	"encoding/binary"
	"math"
)

const q2kGroupsPerBlock = 16

func q2kReduceRowScalar(row []byte, nblk int, qx []int8, IS, SS []int32) {
	for b := 0; b < nblk; b++ {
		blk := row[b*q2kBlockBytes : (b+1)*q2kBlockBytes]
		q := blk[qkK/16 : qkK/16+qkK/4]
		base := b * q2kGroupsPerBlock
		xBase := b * qkK // this super-block's 256 activations live at qx[b*256 .. b*256+255]
		qi := 0
		for n := 0; n < qkK; n += 128 {
			shift := uint(0)
			for j := 0; j < 4; j++ {
				s0 := base + (n/128)*8 + 2*j
				var i0, s0Sum int32
				for l := 0; l < 16; l++ {
					code := int32((q[qi+l] >> shift) & 3)
					xv := int32(qx[xBase+n+j*32+l])
					i0 += code * xv
					s0Sum += xv
				}
				IS[s0] = i0
				SS[s0] = s0Sum

				s1 := s0 + 1
				var i1, s1Sum int32
				for l := 0; l < 16; l++ {
					code := int32((q[qi+16+l] >> shift) & 3)
					xv := int32(qx[xBase+n+j*32+16+l])
					i1 += code * xv
					s1Sum += xv
				}
				IS[s1] = i1
				SS[s1] = s1Sum
				shift += 2
			}
			qi += 32
		}
	}
}

func q2kCombineRow(row []byte, nblk int, dx []float32, IS, SS []int32) float32 {
	var acc float32
	for b := 0; b < nblk; b++ {
		blk := row[b*q2kBlockBytes : (b+1)*q2kBlockBytes]
		scales := blk[:qkK/16]
		d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[qkK/16+qkK/4:])))
		min := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[qkK/16+qkK/4+2:])))
		base := b * q2kGroupsPerBlock
		dxBase := b * 8 // 8 activation blocks per super-block
		for s := 0; s < q2kGroupsPerBlock; s++ {
			sc := scales[s]
			ws, wm := d*float32(sc&0x0f), min*float32(sc>>4)
			dxs := dx[dxBase+(s/8)*4+(s%8)/2]
			acc += (float32(IS[base+s]) * ws) * dxs
			acc -= (float32(SS[base+s]) * wm) * dxs
		}
	}
	return acc
}

func q2kMatRowsRangeInt8(qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	q2kMatRowsRangeInt8Raw(qt.raw, qt, qv, y, lo, hi)
}

func q2kMatRowsRangeInt8Raw(raw []byte, qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	nsub := qt.nblk * q2kGroupsPerBlock
	IS := make([]int32, nsub)
	SS := make([]int32, nsub)
	qx := qv.q
	dx := qv.d
	rowBytes := qt.rowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes : (o+1)*rowBytes]
		q2kReduceRow(row, qt.nblk, qx, IS, SS)
		y[o] = q2kCombineRow(row, qt.nblk, dx, IS, SS)
	}
}
