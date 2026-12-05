package model

import (
	"encoding/binary"
	"math"
)

const q6kGroupsPerBlock = 16

func q6kReduceRowScalar(row []byte, nblk int, qx []int8, IS, SS []int32) {
	for b := 0; b < nblk; b++ {
		blk := row[b*q6kBlockBytes : (b+1)*q6kBlockBytes]
		ql := blk[0 : qkK/2]
		qh := blk[qkK/2 : qkK/2+qkK/4]
		base := b * q6kGroupsPerBlock
		xBase := b * qkK // this super-block's 256 activations live at qx[b*256 .. b*256+255]
		qlOff, qhOff, scOff := 0, 0, 0
		for n := 0; n < qkK; n += 128 {
			// Each group g accumulates 16 lanes (l in [is*16, is*16+16)); a fresh (I,S) per group.
			for is := 0; is < 2; is++ {
				lo := is * 16
				for p := 0; p < 4; p++ {
					g := base + scOff + is + p*2
					var iAcc, sAcc int32
					for l := lo; l < lo+16; l++ {
						q6 := q6kCode(ql, qh, qlOff, qhOff, l, p)
						xv := int32(qx[xBase+n+l+p*32])
						iAcc += q6 * xv
						sAcc += xv
					}
					IS[g] = iAcc
					SS[g] = sAcc
				}
			}
			qlOff += 64
			qhOff += 32
			scOff += 8
		}
	}
}

func q6kCode(ql, qh []byte, qlOff, qhOff, lane, part int) int32 {
	shift := uint(part * 2)
	qLow := ql[qlOff+lane+(part&1)*32]
	if part >= 2 {
		qLow >>= 4
	} else {
		qLow &= 0x0f
	}
	return int32(qLow | (((qh[qhOff+lane] >> shift) & 3) << 4))
}

func q6kCombineRow(row []byte, nblk int, dx []float32, IS, SS []int32) float32 {
	var acc float32
	for b := 0; b < nblk; b++ {
		blk := row[b*q6kBlockBytes : (b+1)*q6kBlockBytes]
		scales := blk[qkK/2+qkK/4 : qkK/2+qkK/4+qkK/16]
		d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[q6kBlockBytes-2:])))
		base := b * q6kGroupsPerBlock
		for n128 := 0; n128 < 2; n128++ {
			scOff := n128 * 8
			actBlkBase := b*8 + n128*4 // 8 activation blocks per super-block, 4 per 128-chunk
			for is := 0; is < 2; is++ {
				for p := 0; p < 4; p++ {
					g := base + scOff + is + p*2
					ws := d * float32(int8(scales[scOff+is+p*2]))
					dxg := dx[actBlkBase+p]
					acc += (float32(IS[g]) - 32*float32(SS[g])) * ws * dxg
				}
			}
		}
	}
	return acc
}

func q6kMatRowsRangeInt8(qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	q6kMatRowsRangeInt8Raw(qt.raw, qt, qv, y, lo, hi)
}

func q6kMatRowsRangeInt8Raw(raw []byte, qt *kQuantTensor, qv q8Vec, y []float32, lo, hi int) {
	if len(raw) == 0 {
		raw = qt.raw
	}
	ngrp := qt.nblk * q6kGroupsPerBlock
	IS := make([]int32, ngrp)
	SS := make([]int32, ngrp)
	qx := qv.q
	dx := qv.d
	rowBytes := qt.rowBytes()
	for o := lo; o < hi; o++ {
		row := raw[o*rowBytes : (o+1)*rowBytes]
		q6kReduceRow(row, qt.nblk, qx, IS, SS)
		y[o] = q6kCombineRow(row, qt.nblk, dx, IS, SS)
	}
}
