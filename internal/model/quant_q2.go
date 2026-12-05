package model

import (
	"math"
)

const qBlk2 = 32

type q2Tensor struct {
	out, in, nblk int
	d             []float32 // g32: out*nblk per-block f32 scales (nil for g128)
	q             []byte    // g32: out*nblk*8 packed 2-bit codes (4 per byte, low code first; nil for g128)
	raw           []byte    // g128: out*nblk*34 GGUF Q2_0 block bytes verbatim (nil for g32)
}

func quantizeQ2Block(dst []byte, src []float32) float32 {
	var amax float32
	for _, v := range src {
		a := v
		if a < 0 {
			a = -a
		}
		if a > amax {
			amax = a
		}
	}
	if amax == 0 {
		for i := 0; i < qBlk2/4; i++ {
			dst[i] = 0
		}
		return 0
	}
	d := amax // = amax/(half-1), half = 1<<(2-1) = 2
	inv := 1.0 / float64(d)
	for i := 0; i < qBlk2/4; i++ {
		var bits byte
		for j := 0; j < 4; j++ {
			c := int(math.Round(float64(src[4*i+j])*inv)) + 2
			if c < 0 {
				c = 0
			} else if c > 3 {
				c = 3
			}
			bits |= byte(c) << (2 * j)
		}
		dst[i] = bits
	}
	return d
}

// dequantQ2Block writes the 32 weights of one (d, 8 packed bytes) block into dst.
func dequantQ2Block(dst []float32, d float32, q []byte) {
	for i := 0; i < qBlk2/4; i++ {
		b := q[i]
		dst[4*i+0] = d * float32(int(b&0x3)-2)
		dst[4*i+1] = d * float32(int((b>>2)&0x3)-2)
		dst[4*i+2] = d * float32(int((b>>4)&0x3)-2)
		dst[4*i+3] = d * float32(int((b>>6)&0x3)-2)
	}
}

func quantizeQ2(w []float32, out, in int) *q2Tensor {
	if in%qBlk2 != 0 {
		panic("model: int2 reduction dim not a multiple of 32")
	}
	nblk := in / qBlk2
	quarter := qBlk2 / 4
	qt := &q2Tensor{out: out, in: in, nblk: nblk, d: make([]float32, out*nblk), q: make([]byte, out*nblk*quarter)}
	parFor(out, currentWorkerCount(), func(lo, hi int) {
		for o := lo; o < hi; o++ {
			for b := 0; b < nblk; b++ {
				off := o*in + b*qBlk2
				qt.d[o*nblk+b] = quantizeQ2Block(qt.q[o*nblk*quarter+b*quarter:], w[off:off+qBlk2])
			}
		}
	})
	return qt
}

func dequantQ2Tensor(qt *q2Tensor) []float32 {
	if qt.raw != nil {
		return dequantQ2G128Tensor(qt)
	}
	w := make([]float32, qt.out*qt.in)
	quarter := qBlk2 / 4
	parFor(qt.out, currentWorkerCount(), func(lo, hi int) {
		for o := lo; o < hi; o++ {
			for b := 0; b < qt.nblk; b++ {
				dequantQ2Block(w[o*qt.in+b*qBlk2:], qt.d[o*qt.nblk+b], qt.q[o*qt.nblk*quarter+b*quarter:])
			}
		}
	})
	return w
}

func (qt *q2Tensor) footprintBytes() int {
	if qt.raw != nil {
		return len(qt.raw)
	}
	return len(qt.q) + 4*len(qt.d)
}

func q2MatRows(qt *q2Tensor, x []float32) []float32 {
	y := make([]float32, qt.out)
	q2MatRowsInto(qt, x, y)
	return y
}

func q2MatRowsInto(qt *q2Tensor, x, y []float32) {
	y = y[:qt.out]
	parForRange(qt.out, qt.out*qt.in, func(lo, hi int) { q2MatRowsRange(qt, x, y, lo, hi) })
}

func q2MatRowsRange(qt *q2Tensor, x, y []float32, lo, hi int) {
	if qt.raw != nil {
		q2G128MatRowsRange(qt, x, y, lo, hi)
		return
	}
	blk := make([]float32, qBlk2)
	nblk := qt.nblk
	quarter := qBlk2 / 4
	for o := lo; o < hi; o++ {
		qrow := qt.q[o*nblk*quarter:]
		drow := qt.d[o*nblk:]
		var s0, s1, s2, s3 float32
		for b := 0; b < nblk; b++ {
			dequantQ2Block(blk, drow[b], qrow[b*quarter:])
			xs := x[b*qBlk2:]
			s0 += blk[0]*xs[0] + blk[1]*xs[1] + blk[2]*xs[2] + blk[3]*xs[3]
			s1 += blk[4]*xs[4] + blk[5]*xs[5] + blk[6]*xs[6] + blk[7]*xs[7]
			s2 += blk[8]*xs[8] + blk[9]*xs[9] + blk[10]*xs[10] + blk[11]*xs[11]
			s3 += blk[12]*xs[12] + blk[13]*xs[13] + blk[14]*xs[14] + blk[15]*xs[15]
			s0 += blk[16]*xs[16] + blk[17]*xs[17] + blk[18]*xs[18] + blk[19]*xs[19]
			s1 += blk[20]*xs[20] + blk[21]*xs[21] + blk[22]*xs[22] + blk[23]*xs[23]
			s2 += blk[24]*xs[24] + blk[25]*xs[25] + blk[26]*xs[26] + blk[27]*xs[27]
			s3 += blk[28]*xs[28] + blk[29]*xs[29] + blk[30]*xs[30] + blk[31]*xs[31]
		}
		y[o] = ((s0 + s1) + (s2 + s3))
	}
}
