package model

import (
	"encoding/binary"
	"math"
)

const (
	// qBlk2G128 is the GGUF Q2_0 group size: 128 weights share one f16 scale.
	qBlk2G128        = 128
	q2G128BlockBytes = 2 + qBlk2G128/4
)

func wrapQ2G128FromRaw(raw []byte, out, in int) *q2Tensor {
	if in%qBlk2G128 != 0 {
		panic("model: Q2_0 reduction dim not a multiple of 128")
	}
	nblk := in / qBlk2G128
	if want := out * nblk * q2G128BlockBytes; len(raw) != want {
		panic("model: Q2_0 payload size mismatch")
	}
	return &q2Tensor{out: out, in: in, nblk: nblk, raw: raw}
}

func dequantQ2G128Block(dst []float32, blk []byte) {
	d := math.Float32frombits(F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
	qs := blk[2:q2G128BlockBytes]
	for i := 0; i < qBlk2G128/4; i++ {
		b := qs[i]
		dst[4*i+0] = d * float32(int(b&0x3)-1)
		dst[4*i+1] = d * float32(int((b>>2)&0x3)-1)
		dst[4*i+2] = d * float32(int((b>>4)&0x3)-1)
		dst[4*i+3] = d * float32(int((b>>6)&0x3)-1)
	}
}

func q2G128MatRowsRange(qt *q2Tensor, x, y []float32, lo, hi int) {
	blk := make([]float32, qBlk2G128)
	rowBytes := qt.nblk * q2G128BlockBytes
	for o := lo; o < hi; o++ {
		row := qt.raw[o*rowBytes:]
		var acc float32
		for b := 0; b < qt.nblk; b++ {
			dequantQ2G128Block(blk, row[b*q2G128BlockBytes:(b+1)*q2G128BlockBytes])
			xs := x[b*qBlk2G128:]
			var s0, s1, s2, s3 float32
			for i := 0; i < qBlk2G128; i += 4 {
				s0 += blk[i] * xs[i]
				s1 += blk[i+1] * xs[i+1]
				s2 += blk[i+2] * xs[i+2]
				s3 += blk[i+3] * xs[i+3]
			}
			acc += (s0 + s1) + (s2 + s3)
		}
		y[o] = acc
	}
}

func dequantQ2G128Tensor(qt *q2Tensor) []float32 {
	w := make([]float32, qt.out*qt.in)
	rowBytes := qt.nblk * q2G128BlockBytes
	parFor(qt.out, currentWorkerCount(), func(lo, hi int) {
		for o := lo; o < hi; o++ {
			row := qt.raw[o*rowBytes:]
			for b := 0; b < qt.nblk; b++ {
				dequantQ2G128Block(w[o*qt.in+b*qBlk2G128:], row[b*q2G128BlockBytes:(b+1)*q2G128BlockBytes])
			}
		}
	})
	return w
}

func q2MatRowsBatch(qt *q2Tensor, X []float32, rows int) []float32 {
	if rows <= 0 || len(X) != rows*qt.in {
		panic("model: Q2_0 activation panel shape mismatch")
	}
	Y := make([]float32, rows*qt.out)
	if rows == 1 {
		q2MatRowsInto(qt, X, Y)
		return Y
	}
	panels := 1 + (rows-1)/q2PrefillTileRows
	parForRange(qt.out*panels, qt.out*qt.in*rows, func(lo, hi int) {
		for job := lo; job < hi; job++ {
			o, first := job/panels, (job%panels)*q2PrefillTileRows
			count := min(q2PrefillTileRows, rows-first)
			x, y := X[first*qt.in:], Y[first*qt.out:]
			if qt.raw != nil {
				q2G128MatRowsBatchRange(qt, x, y, count, o, o+1)
			} else {
				q2G32MatRowsBatchRange(qt, x, y, count, o, o+1)
			}
		}
	})
	return Y
}

func (b *QuantBuilder) AddResidentQ2(canon string, shape []int, raw []byte) error {
	return b.addResidentQuant(canon, shape, func(name string) {
		if b.m.q2w == nil {
			b.m.q2w = map[string]*q2Tensor{}
		}
		b.m.q2w[name] = wrapQ2G128FromRaw(raw, shape[0], shape[1])
	})
}

func (m *Model) Q2Count() int { return len(m.q2w) }
