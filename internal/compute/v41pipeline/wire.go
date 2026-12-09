package v41pipeline

import (
	"encoding/binary"
	"fmt"
	"math"
)

type WireDType uint8

const (
	DTypeFP16 WireDType = 1
	DTypeBF16 WireDType = 2
	DTypeQ8   WireDType = 3
	DTypeFP32 WireDType = 4

	q8GroupSize = 64
)

func (d WireDType) Valid() bool {
	return d == DTypeFP16 || d == DTypeBF16 || d == DTypeQ8 || d == DTypeFP32
}

func (d WireDType) String() string {
	switch d {
	case DTypeFP16:
		return "fp16"
	case DTypeBF16:
		return "bf16"
	case DTypeQ8:
		return "q8"
	case DTypeFP32:
		return "fp32"
	default:
		return fmt.Sprintf("unknown(%d)", uint8(d))
	}
}

func EncodedActivationBytes(dtype WireDType, elemCount int) (int, error) {
	if elemCount < 0 {
		return 0, fmt.Errorf("v41pipeline: negative element count %d", elemCount)
	}
	switch dtype {
	case DTypeFP16, DTypeBF16:
		return elemCount * 2, nil
	case DTypeFP32:
		return elemCount * 4, nil
	case DTypeQ8:
		if elemCount == 0 {
			return 0, nil
		}
		groups := (elemCount + q8GroupSize - 1) / q8GroupSize
		return groups*4 + elemCount, nil
	default:
		return 0, fmt.Errorf("%w: %d", ErrUnsupportedDType, dtype)
	}
}

func EncodeActivationsInto(dst []byte, src []float32, dtype WireDType) (int, error) {
	need, err := EncodedActivationBytes(dtype, len(src))
	if err != nil {
		return 0, err
	}
	if len(dst) < need {
		return 0, fmt.Errorf("v41pipeline: encode buffer %d < need %d", len(dst), need)
	}
	switch dtype {
	case DTypeBF16:
		for i, v := range src {
			u := float32ToBF16(v)
			binary.LittleEndian.PutUint16(dst[i*2:i*2+2], u)
		}
	case DTypeFP16:
		for i, v := range src {
			u := float32ToFP16(v)
			binary.LittleEndian.PutUint16(dst[i*2:i*2+2], u)
		}
	case DTypeFP32:
		for i, v := range src {
			binary.LittleEndian.PutUint32(dst[i*4:i*4+4], math.Float32bits(v))
		}
	case DTypeQ8:
		if len(src) == 0 {
			return 0, nil
		}
		groups := (len(src) + q8GroupSize - 1) / q8GroupSize
		qOff := groups * 4
		for g := 0; g < groups; g++ {
			start := g * q8GroupSize
			end := start + q8GroupSize
			if end > len(src) {
				end = len(src)
			}
			var maxAbs float32
			for i := start; i < end; i++ {
				a := src[i]
				if a < 0 {
					a = -a
				}
				if a > maxAbs {
					maxAbs = a
				}
			}
			scale := maxAbs / 127.0
			binary.LittleEndian.PutUint32(dst[g*4:g*4+4], math.Float32bits(scale))
			if scale == 0 {
				for i := start; i < end; i++ {
					dst[qOff+i] = 0
				}
				continue
			}
			inv := 1.0 / scale
			for i := start; i < end; i++ {
				q := int32(math.Round(float64(src[i] * inv)))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				dst[qOff+i] = byte(int8(q))
			}
		}
	default:
		return 0, fmt.Errorf("%w: %d", ErrUnsupportedDType, dtype)
	}
	return need, nil
}

func DecodeActivationsInto(dst []float32, src []byte, dtype WireDType, elemCount int) error {
	need, err := EncodedActivationBytes(dtype, elemCount)
	if err != nil {
		return err
	}
	if len(src) != need {
		return fmt.Errorf("v41pipeline: decode payload %d != expected %d for %s[%d]", len(src), need, dtype, elemCount)
	}
	if len(dst) < elemCount {
		return fmt.Errorf("v41pipeline: decode dst %d < elemCount %d", len(dst), elemCount)
	}
	switch dtype {
	case DTypeBF16:
		for i := 0; i < elemCount; i++ {
			u := binary.LittleEndian.Uint16(src[i*2 : i*2+2])
			dst[i] = bf16ToFloat32(u)
		}
	case DTypeFP16:
		for i := 0; i < elemCount; i++ {
			u := binary.LittleEndian.Uint16(src[i*2 : i*2+2])
			dst[i] = fp16ToFloat32(u)
		}
	case DTypeFP32:
		for i := 0; i < elemCount; i++ {
			u := binary.LittleEndian.Uint32(src[i*4 : i*4+4])
			dst[i] = math.Float32frombits(u)
		}
	case DTypeQ8:
		if elemCount == 0 {
			return nil
		}
		groups := (elemCount + q8GroupSize - 1) / q8GroupSize
		qOff := groups * 4
		for g := 0; g < groups; g++ {
			scale := math.Float32frombits(binary.LittleEndian.Uint32(src[g*4 : g*4+4]))
			start := g * q8GroupSize
			end := start + q8GroupSize
			if end > elemCount {
				end = elemCount
			}
			for i := start; i < end; i++ {
				dst[i] = float32(int8(src[qOff+i])) * scale
			}
		}
	default:
		return fmt.Errorf("%w: %d", ErrUnsupportedDType, dtype)
	}
	return nil
}

func float32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	if (u & 0x7fffffff) > 0x7f800000 {
		return uint16(u>>16) | 0x0040
	}
	round := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + round) >> 16)
}

func bf16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func float32ToFP16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127
	frac := bits & 0x7fffff

	if exp == 128 {
		if frac != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	if exp > 15 {
		return sign | 0x7c00
	}
	if exp >= -14 {
		hExp := uint16(exp + 15)
		round := frac + 0x00000fff + ((frac >> 13) & 1)
		if round >= 0x00800000 {
			hExp++
			round = 0
			if hExp >= 31 {
				return sign | 0x7c00
			}
		}
		return sign | (hExp << 10) | uint16(round>>13)
	}
	if exp < -24 {
		return sign
	}
	mant := (frac | 0x00800000) >> uint(-14-exp+13)
	return sign | uint16(mant)
}

func fp16ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1f)
	frac := uint32(h & 0x03ff)

	if exp == 0 {
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		val := float32(frac) * (1.0 / float32(1<<24))
		if sign != 0 {
			return -val
		}
		return val
	}
	if exp == 31 {
		if frac == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000 | (frac << 13))
	}
	fExp := (exp + 112) << 23
	fFrac := frac << 13
	return math.Float32frombits(sign | fExp | fFrac)
}
