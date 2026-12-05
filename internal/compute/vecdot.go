package compute

import (
	"encoding/binary"
	"math"

	"github.com/anthony-chaudhary/fak/internal/kquantbits"
)

// VecDotQ8_0Q8_0 returns dot(w, x) for one Q8_0 weight row and a Q8_0-quantized activation,
// both of nblk 32-wide blocks packed in the ggml Q8_0 layout. wRaw is nblk*34 bytes; xq is
// nblk*32 activation codes and xd is the per-block activation scales (len nblk).
func VecDotQ8_0Q8_0(wRaw []byte, nblk int, xq []int8, xd []float32) float32 {
	var acc float32
	for b := 0; b < nblk; b++ {
		blk := wRaw[b*q8_0BlockBytes : (b+1)*q8_0BlockBytes]
		dw := math.Float32frombits(kquantbits.F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
		var i int32
		code := blk[2:q8_0BlockBytes]
		xb := xq[b*32 : (b+1)*32]
		for j := 0; j < 32; j++ {
			i += int32(int8(code[j])) * int32(xb[j])
		}
		acc += (float32(i) * dw) * xd[b]
	}
	return acc
}

// VecDotQ4_0Q8_0 returns dot(w, x) for one Q4_0 weight row and a Q8_0-quantized activation,
// both nblk 32-wide blocks. wRaw is nblk*18 bytes; xq/xd are the Q8_0 activation codes and
// per-block scales (len nblk*32 and nblk). The Q4 code is re-centered by -8 before the
// integer product, so I = Σ (nibble-8)·qx.
func VecDotQ4_0Q8_0(wRaw []byte, nblk int, xq []int8, xd []float32) float32 {
	var acc float32
	for b := 0; b < nblk; b++ {
		blk := wRaw[b*q4_0BlockBytes : (b+1)*q4_0BlockBytes]
		dw := math.Float32frombits(kquantbits.F16BitsToF32Bits(binary.LittleEndian.Uint16(blk[0:])))
		qs := blk[2:q4_0BlockBytes]
		xb := xq[b*32 : (b+1)*32]
		var i int32
		// interleave: low nibble of byte j -> element j, high nibble -> element j+16
		for j := 0; j < 16; j++ {
			i += int32(int(qs[j]&0x0f)-8) * int32(xb[j])
			i += int32(int(qs[j]>>4)-8) * int32(xb[j+16])
		}
		acc += (float32(i) * dw) * xd[b]
	}
	return acc
}

// q8_0BlockBytes and q4_0BlockBytes are the ggml legacy block sizes (34 and 18). Held
// locally so the kernel is self-contained; they are identical to internal/model's
// q8_0BlockBytes / q4_0BlockBytes.
const (
	q8_0BlockBytes = 34
	q4_0BlockBytes = 18
)
