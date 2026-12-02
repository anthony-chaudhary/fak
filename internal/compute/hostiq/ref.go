package hostiq

import (
	"encoding/binary"
	"math"
)

// This file is the Go reference for the C kernels. dequantBlockRef follows the
// scalar decoders in internal/model (quant_kquant_iqtables.go) operation for
// operation. RefExactRow and RefQ8KRow fix the float order that the C kernels
// must reproduce exactly.

// f16ToF32 converts IEEE binary16 bits to float32 exactly (subnormals included).
func f16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch exp {
	case 0:
		v := float32(mant) * (1.0 / 16777216.0)
		return math.Float32frombits(math.Float32bits(v) | sign)
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// dequantBlockRef writes the 256 weights of one super-block of f into out.
func dequantBlockRef(f Format, raw []byte, out []float32) {
	switch f {
	case IQ2XXS:
		d := f16ToF32(binary.LittleEndian.Uint16(raw[0:]))
		qs := raw[2:66]
		for ib32 := 0; ib32 < 8; ib32++ {
			aux0 := binary.LittleEndian.Uint32(qs[8*ib32:])
			aux1 := binary.LittleEndian.Uint32(qs[8*ib32+4:])
			db := d * (0.5 + float32(aux1>>28)) * 0.25
			for l := 0; l < 4; l++ {
				grid := iq2xxsGrid[byte(aux0>>uint(8*l))]
				signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
				for j := 0; j < 8; j++ {
					value := float32(byte(grid >> uint(8*j)))
					if signs&(1<<uint(j)) != 0 {
						value = -value
					}
					out[ib32*32+l*8+j] = db * value
				}
			}
		}
	case IQ2XS:
		d := f16ToF32(binary.LittleEndian.Uint16(raw[0:]))
		qs := raw[2:66]
		scales := raw[66:74]
		for ib32 := 0; ib32 < 8; ib32++ {
			db := [2]float32{
				d * (0.5 + float32(scales[ib32]&0x0f)) * 0.25,
				d * (0.5 + float32(scales[ib32]>>4)) * 0.25,
			}
			for l := 0; l < 4; l++ {
				q := binary.LittleEndian.Uint16(qs[2*(4*ib32+l):])
				grid := iq2xsGrid[q&511]
				signs := ksignsIQ2XS[q>>9]
				for j := 0; j < 8; j++ {
					value := float32(byte(grid >> uint(8*j)))
					if signs&(1<<uint(j)) != 0 {
						value = -value
					}
					out[ib32*32+l*8+j] = db[l/2] * value
				}
			}
		}
	case IQ1M:
		qs := raw[:32]
		qh := raw[32:48]
		scales := raw[48:56]
		var sc [4]uint16
		for k := range sc {
			sc[k] = binary.LittleEndian.Uint16(scales[2*k:])
		}
		scaleBits := (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)
		d := f16ToF32(scaleBits)
		for ib32 := 0; ib32 < 8; ib32++ {
			scaleWord := sc[ib32/2]
			shift := uint(6 * (ib32 % 2))
			dl := [2]float32{
				d * float32(2*((scaleWord>>(shift+0))&7)+1),
				d * float32(2*((scaleWord>>(shift+3))&7)+1),
			}
			high0, high1 := qh[2*ib32], qh[2*ib32+1]
			index := [4]uint16{
				uint16(qs[4*ib32+0]) | (uint16(high0)<<8)&0x700,
				uint16(qs[4*ib32+1]) | (uint16(high0)<<4)&0x700,
				uint16(qs[4*ib32+2]) | (uint16(high1)<<8)&0x700,
				uint16(qs[4*ib32+3]) | (uint16(high1)<<4)&0x700,
			}
			delta := [4]float32{0.125, 0.125, 0.125, 0.125}
			if high0&0x08 != 0 {
				delta[0] = -delta[0]
			}
			if high0&0x80 != 0 {
				delta[1] = -delta[1]
			}
			if high1&0x08 != 0 {
				delta[2] = -delta[2]
			}
			if high1&0x80 != 0 {
				delta[3] = -delta[3]
			}
			for l := 0; l < 4; l++ {
				grid := iq1sGrid[index[l]]
				for j := 0; j < 8; j++ {
					value := float32(int8(byte(grid >> uint(8*j))))
					out[ib32*32+l*8+j] = dl[l/2] * (value + delta[l])
				}
			}
		}
	}
}

// RefExactRow returns dot(dequant(raw), x) with eight lane accumulators combined in
// mathx.FDot order. len(x) must be a multiple of 256 and raw holds len(x)/256 blocks.
// The float32 conversions stop the compiler from fusing a multiply into an add.
func RefExactRow(f Format, raw []byte, x []float32) float32 {
	var s [8]float32
	var w [BlockWeights]float32
	bb := f.BlockBytes()
	for b := 0; b < len(x)/BlockWeights; b++ {
		dequantBlockRef(f, raw[b*bb:(b+1)*bb], w[:])
		xb := x[b*BlockWeights:]
		for e := 0; e < BlockWeights; e += 8 {
			for j := 0; j < 8; j++ {
				s[j] = s[j] + float32(w[e+j]*xb[e+j])
			}
		}
	}
	return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

// RefQ8KRow returns the q8_K dot of one row. Each block adds
//
//	IQ2 families: (dw*d_a) * 0.125 * isum, isum = sum_groups (2*s+1) * sum_j sign*g*q
//	IQ1_M:        (dw*d_a) * (isum1 + 0.125*isum2)
//
// in block order. The integer sums are exact, and the float order is fixed.
func RefQ8KRow(f Format, raw []byte, q []Q8KBlock) float32 {
	var acc float32
	bb := f.BlockBytes()
	for b := range q {
		blk := raw[b*bb : (b+1)*bb]
		a := &q[b]
		switch f {
		case IQ2XXS:
			dw := f16ToF32(binary.LittleEndian.Uint16(blk[0:]))
			qs := blk[2:66]
			var isum int32
			for ib32 := 0; ib32 < 8; ib32++ {
				aux0 := binary.LittleEndian.Uint32(qs[8*ib32:])
				aux1 := binary.LittleEndian.Uint32(qs[8*ib32+4:])
				var sub int32
				for l := 0; l < 4; l++ {
					mag := iq2xxsGrid[byte(aux0>>uint(8*l))]
					signs := ksignsIQ2XS[(aux1>>uint(7*l))&127]
					sub += groupSum(mag, signs, a.Qs[ib32*32+l*8:])
				}
				isum += int32(2*(aux1>>28)+1) * sub
			}
			acc += float32(float32(float32(dw*a.D)*0.125) * float32(isum))
		case IQ2XS:
			dw := f16ToF32(binary.LittleEndian.Uint16(blk[0:]))
			qs := blk[2:66]
			scales := blk[66:74]
			var isum int32
			for ib32 := 0; ib32 < 8; ib32++ {
				for l := 0; l < 4; l++ {
					qv := binary.LittleEndian.Uint16(qs[2*(4*ib32+l):])
					sub := groupSum(iq2xsGrid[qv&511], ksignsIQ2XS[qv>>9], a.Qs[ib32*32+l*8:])
					var wgt int32
					if l/2 == 0 {
						wgt = 2*int32(scales[ib32]&0x0f) + 1
					} else {
						wgt = 2*int32(scales[ib32]>>4) + 1
					}
					isum += wgt * sub
				}
			}
			acc += float32(float32(float32(dw*a.D)*0.125) * float32(isum))
		case IQ1M:
			qs := blk[:32]
			qh := blk[32:48]
			scales := blk[48:56]
			var sc [4]uint16
			for k := range sc {
				sc[k] = binary.LittleEndian.Uint16(scales[2*k:])
			}
			scaleBits := (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)
			dw := f16ToF32(scaleBits)
			var isum1, isum2 int32
			for ib32 := 0; ib32 < 8; ib32++ {
				scaleWord := sc[ib32/2]
				shift := uint(6 * (ib32 % 2))
				wsel := [2]int32{
					2*int32((scaleWord>>(shift+0))&7) + 1,
					2*int32((scaleWord>>(shift+3))&7) + 1,
				}
				high0, high1 := qh[2*ib32], qh[2*ib32+1]
				index := [4]uint16{
					uint16(qs[4*ib32+0]) | (uint16(high0)<<8)&0x700,
					uint16(qs[4*ib32+1]) | (uint16(high0)<<4)&0x700,
					uint16(qs[4*ib32+2]) | (uint16(high1)<<8)&0x700,
					uint16(qs[4*ib32+3]) | (uint16(high1)<<4)&0x700,
				}
				dsign := [4]int32{1, 1, 1, 1}
				if high0&0x08 != 0 {
					dsign[0] = -1
				}
				if high0&0x80 != 0 {
					dsign[1] = -1
				}
				if high1&0x08 != 0 {
					dsign[2] = -1
				}
				if high1&0x80 != 0 {
					dsign[3] = -1
				}
				for l := 0; l < 4; l++ {
					qq := a.Qs[ib32*32+l*8:]
					var g, qsum int32
					for j := 0; j < 8; j++ {
						wv := int32(int8(byte(iq1sGrid[index[l]] >> uint(8*j))))
						g += wv * int32(qq[j])
						qsum += int32(qq[j])
					}
					isum1 += wsel[l/2] * g
					isum2 += wsel[l/2] * dsign[l] * qsum
				}
			}
			acc += float32(float32(dw*a.D) * float32(float32(isum1)+float32(0.125*float32(isum2))))
		}
	}
	return acc
}

// groupSum is the integer dot of 8 grid magnitudes with their signs against 8 q8 values.
func groupSum(mag uint64, signs uint8, q []int8) int32 {
	var s int32
	for j := 0; j < 8; j++ {
		v := int32(byte(mag >> uint(8*j)))
		if signs&(1<<uint(j)) != 0 {
			v = -v
		}
		s += v * int32(q[j])
	}
	return s
}
