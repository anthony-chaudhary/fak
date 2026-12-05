package model

import (
	"encoding/binary"
	"fmt"
	"math"
)

const mxfp8Block = 32

const mxfp8E4M3Max = 448.0

const mxfp8ScaleBias = 127

const mxfp8ScaleNaN = 255

func mxfp8ScaleShape(shape []int) ([]int, error) {
	if len(shape) == 0 {
		return nil, fmt.Errorf("mxfp8: empty shape")
	}
	for _, d := range shape {
		if d <= 0 {
			return nil, fmt.Errorf("mxfp8: shape %v has a non-positive dimension", shape)
		}
	}
	out := append([]int(nil), shape...)
	out[len(out)-1] = (shape[len(shape)-1] + mxfp8Block - 1) / mxfp8Block
	return out, nil
}

func mxfp8ScaleElems(name string, shape []int) (int, int, error) {
	scaleShape, err := mxfp8ScaleShape(shape)
	if err != nil {
		return 0, 0, fmt.Errorf("mxfp8 %s: %w", name, err)
	}
	elems, ok := checkedShapeProduct(shape...)
	if !ok {
		return 0, 0, fmt.Errorf("mxfp8 %s: shape %v overflows element count", name, shape)
	}
	scaleElems, ok := checkedShapeProduct(scaleShape...)
	if !ok {
		return 0, 0, fmt.Errorf("mxfp8 %s: scale shape %v overflows element count", name, scaleShape)
	}
	return elems, scaleElems, nil
}

func mxfp8BlockIndex(i, last, blocksPerRow int) int {
	return (i/last)*blocksPerRow + (i%last)/mxfp8Block
}

func DecodeMXFP8ToF32(name string, shape []int, data, scales []byte) ([]float32, error) {
	elems, scaleElems, err := mxfp8ScaleElems(name, shape)
	if err != nil {
		return nil, err
	}
	if len(data) != elems {
		return nil, fmt.Errorf("mxfp8 %s: data has %d bytes, shape %v implies %d", name, len(data), shape, elems)
	}
	if len(scales) != scaleElems {
		return nil, fmt.Errorf("mxfp8 %s: scales has %d bytes, shape %v (blocks of %d) implies %d", name, len(scales), shape, mxfp8Block, scaleElems)
	}
	for _, b := range scales {
		if b == mxfp8ScaleNaN {
			return nil, fmt.Errorf("mxfp8 %s: scale byte is E8M0 NaN (0xff)", name)
		}
	}
	last := shape[len(shape)-1]
	blocksPerRow := (last + mxfp8Block - 1) / mxfp8Block
	out := make([]float32, elems)
	for i := range out {
		out[i] = fp8E4M3ToF32(data[i]) * float32(math.Ldexp(1, int(scales[mxfp8BlockIndex(i, last, blocksPerRow)])-mxfp8ScaleBias))
	}
	return out, nil
}

func DecodeMXFP8ToBytes(name string, shape []int, data, scales []byte) ([]byte, []int, error) {
	f32, err := DecodeMXFP8ToF32(name, shape, data, scales)
	if err != nil {
		return nil, nil, err
	}
	out := make([]byte, len(f32)*4)
	for i, v := range f32 {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out, append([]int(nil), shape...), nil
}

func DecodeMXFP8ToBF16Bytes(name string, shape []int, data, scales []byte) ([]byte, []int, error) {
	f32, err := DecodeMXFP8ToF32(name, shape, data, scales)
	if err != nil {
		return nil, nil, err
	}
	out := make([]byte, len(f32)*2)
	for i, v := range f32 {
		binary.LittleEndian.PutUint16(out[i*2:], mxfp8F32ToBF16(v))
	}
	return out, append([]int(nil), shape...), nil
}

func mxfp8F32ToBF16(v float32) uint16 {
	bits := math.Float32bits(v)
	low := bits & 0xffff
	if bits&0x7fffffff > 0x7f800000 { // NaN: keep it NaN, force the quiet bit
		return uint16((bits >> 16) | 0x0040)
	}
	rounded := bits >> 16
	if low > 0x8000 || (low == 0x8000 && rounded&1 == 1) {
		rounded++
	}
	return uint16(rounded)
}

func QuantizeMXFP8ToBytes(name string, shape []int, values []float32) ([]byte, []byte, []int, error) {
	elems, scaleElems, err := mxfp8ScaleElems(name, shape)
	if err != nil {
		return nil, nil, nil, err
	}
	if len(values) != elems {
		return nil, nil, nil, fmt.Errorf("mxfp8 %s: values has %d entries, shape %v implies %d", name, len(values), shape, elems)
	}
	for _, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, nil, nil, fmt.Errorf("mxfp8 %s: non-finite value at input", name)
		}
	}
	last := shape[len(shape)-1]
	blocksPerRow := (last + mxfp8Block - 1) / mxfp8Block
	rows := elems / last
	data := make([]byte, elems)
	scales := make([]byte, scaleElems)
	for row := 0; row < rows; row++ {
		rowBase := row * last
		for b := 0; b < blocksPerRow; b++ {
			col := b * mxfp8Block
			width := mxfp8Block
			if col+width > last {
				width = last - col // short final block: real elements only
			}
			block := values[rowBase+col : rowBase+col+width]
			si := row*blocksPerRow + b
			scales[si] = mxfp8ScaleByte(block)
			inv := float32(math.Ldexp(1, -int(scales[si])+mxfp8ScaleBias))
			for j, v := range block {
				data[rowBase+col+j] = mxfp8EncodeE4M3(v * inv)
			}
		}
	}
	scaleShape := append([]int(nil), shape[:len(shape)-1]...)
	scaleShape = append(scaleShape, blocksPerRow)
	return data, scales, scaleShape, nil
}

func mxfp8ScaleByte(block []float32) byte {
	amax := float32(0)
	for _, v := range block {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax = a
		}
	}
	if amax == 0 {
		return mxfp8ScaleBias // zero block: neutral scale 1.0
	}
	bits := math.Float32bits(amax)
	biased := int(bits>>23) & 0xff
	if biased == 0 { // subnormal amax: ideal exponent is far below the E8M0 floor
		return 0
	}
	e := biased - mxfp8ScaleBias - 8
	if amax > float32(1.75*math.Ldexp(1, biased-mxfp8ScaleBias)) {
		e++
	}
	switch {
	case e < -mxfp8ScaleBias:
		return 0
	case e > mxfp8ScaleBias:
		return 2 * mxfp8ScaleBias
	default:
		return byte(e + mxfp8ScaleBias)
	}
}

func mxfp8EncodeE4M3(x float32) byte {
	sign := byte(0)
	v := x
	if math.Signbit(float64(v)) {
		sign = 0x80
		v = -v
	}
	if v == 0 {
		return sign // exact zero (incl. -0) encodes verbatim
	}
	bits := math.Float32bits(v)
	biased := int(bits>>23) & 0xff
	frac := bits & 0x7fffff
	if biased == 0 || biased < 121 { // below 2^-6: E4M3 subnormal/zero band
		s := float64(v) * 512.0
		fl := math.Floor(s)
		q := int64(fl)
		if d := s - fl; d > 0.5 || (d == 0.5 && q%2 == 1) {
			q++
		}
		return sign | byte(q) // q ∈ [0,8]; q == 8 is the 2^-6 normal code
	}
	if biased > 127+8 || v > mxfp8E4M3Max { // beyond 448: saturate, NaN excluded
		return sign | 0x7e
	}
	// Normal band 2^-6..448: round the 24-bit significand to 4 bits RTNE.
	e4 := biased - 127 + 7
	sig := int64(1<<23) | int64(frac)
	q := sig >> 20
	rem := sig & ((1 << 20) - 1)
	if rem > 1<<19 || (rem == 1<<19 && q&1 == 1) {
		q++
	}
	if q == 16 { // mantissa carry bumps the exponent
		q, e4 = 8, e4+1
	}
	if e4 > 15 || (e4 == 15 && q == 15) { // overflow or the NaN slot: 448
		return sign | 0x7e
	}
	return sign | byte(e4<<3) | byte(q&7)
}

func QuantizeMXFP8FromBF16(name string, shape []int, bf16 []byte) ([]byte, []byte, []int, error) {
	elems, _, err := mxfp8ScaleElems(name, shape)
	if err != nil {
		return nil, nil, nil, err
	}
	if len(bf16) != 2*elems {
		return nil, nil, nil, fmt.Errorf("mxfp8 %s: bf16 source has %d bytes, shape %v implies %d", name, len(bf16), shape, 2*elems)
	}
	values := make([]float32, elems)
	for i := range values {
		values[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(bf16[i*2:])) << 16)
	}
	return QuantizeMXFP8ToBytes(name, shape, values)
}
