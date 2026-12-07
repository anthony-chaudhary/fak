package ggufload

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/kvcache"
)

type KVDType = ServeKVDType

const (
	KVDTypeF32   = ServeKVF32
	KVDTypeF16   = ServeKVF16
	KVDTypeQ8_0  = ServeKVQ8_0
	KVDTypeQ4_0  = ServeKVQ4_0
	KVDTypeFP8   = ServeKVFP8
	KVDTypeNVFP4 = ServeKVNVFP4
	KVDTypeAsym  = ServeKVAsym
	KVDTypeK2V1  = ServeKVK2V1
)

type KVDTypeDescriptor struct {
	DType      KVDType
	HeadDim    int
	KVHeads    int
	Layers     int
	Layout     kvcache.LayoutMode
	PageTokens int
}

func (d KVDTypeDescriptor) Precision() kvcache.Precision {
	switch d.DType {
	case KVDTypeF16:
		return kvcache.PrecisionFP16
	case KVDTypeQ8_0:
		return kvcache.PrecisionQ8_0
	case KVDTypeQ4_0:
		return kvcache.PrecisionQ4_0
	case KVDTypeFP8:
		return kvcache.PrecisionFP8
	case KVDTypeNVFP4:
		return kvcache.PrecisionNVFP4
	default:
		return kvcache.PrecisionFP32
	}
}

func (d KVDTypeDescriptor) ToLayoutDesc() kvcache.LayoutDesc {
	layers := d.Layers
	if layers <= 0 {
		layers = 1
	}
	layout := d.Layout
	if layout == "" {
		layout = kvcache.LayoutContiguous
	}
	return kvcache.LayoutDesc{
		Precision:  d.Precision(),
		Layers:     layers,
		KVHeads:    d.KVHeads,
		HeadDim:    d.HeadDim,
		Layout:     layout,
		PageTokens: d.PageTokens,
	}
}

func (d KVDTypeDescriptor) Validate() error {
	return d.ToLayoutDesc().Validate()
}

func (d KVDTypeDescriptor) PerTokenLayerBytes() int64 {
	return d.ToLayoutDesc().PerTokenLayerBytes()
}

func (d KVDTypeDescriptor) PerTokenBytes() int64 {
	return d.ToLayoutDesc().PerTokenBytes()
}

type KVDTypeCapabilities struct {
	F16   bool
	Q8_0  bool
	Q4_0  bool
	FP8   bool
	NVFP4 bool
	Asym  bool
}

func BackendKVDTypeCapabilities(be compute.Backend) KVDTypeCapabilities {
	if be == nil {
		return KVDTypeCapabilities{}
	}
	caps := KVDTypeCapabilities{
		F16: inkling2BackendHalfKVErr(be) == nil,
		FP8: inkling2BackendFP8KVErr(be) == nil,
	}
	if nd, ok := be.(compute.Inkling2NVFP4KVDevice); ok && nd.Ink2PNVFP4KVReady() == nil {
		caps.NVFP4 = true
	}
	if ad, ok := be.(compute.Inkling2AsymKVDevice); ok && ad.Ink2PAsymKVReady() == nil {
		caps.Asym = true
	}
	return caps
}

func ResolveKVDType(caps KVDTypeCapabilities, req KVDType) KVDType {
	switch req {
	case KVDTypeAsym:
		if caps.Asym {
			return KVDTypeAsym
		}
		if caps.FP8 {
			return KVDTypeFP8
		}
		if caps.F16 {
			return KVDTypeF16
		}
		return KVDTypeF32
	case KVDTypeNVFP4:
		if caps.NVFP4 {
			return KVDTypeNVFP4
		}
		if caps.FP8 {
			return KVDTypeFP8
		}
		if caps.F16 {
			return KVDTypeF16
		}
		return KVDTypeF32
	case KVDTypeQ8_0:
		if caps.Q8_0 {
			return KVDTypeQ8_0
		}
		if caps.F16 {
			return KVDTypeF16
		}
		return KVDTypeF32
	case KVDTypeQ4_0:
		if caps.Q4_0 {
			return KVDTypeQ4_0
		}
		if caps.Q8_0 {
			return KVDTypeQ8_0
		}
		if caps.F16 {
			return KVDTypeF16
		}
		return KVDTypeF32
	case KVDTypeFP8:
		if caps.FP8 {
			return KVDTypeFP8
		}
		if caps.F16 {
			return KVDTypeF16
		}
		return KVDTypeF32
	case KVDTypeF16:
		if caps.F16 {
			return KVDTypeF16
		}
		return KVDTypeF32
	default:
		return KVDTypeF32
	}
}

func ResolveKVDTypeFromEnv(envKey string, lookup func(string) (string, bool)) (KVDType, error) {
	if lookup == nil {
		lookup = os.LookupEnv
	}
	v, ok := lookup(envKey)
	if !ok {
		v = ""
	}
	return ParseServeKVDType(v)
}

type KVDTypeIngressAdapter struct {
	Desc KVDTypeDescriptor
}

func NewKVDTypeIngressAdapter(desc KVDTypeDescriptor) (*KVDTypeIngressAdapter, error) {
	if err := desc.Validate(); err != nil {
		return nil, err
	}
	return &KVDTypeIngressAdapter{Desc: desc}, nil
}

func (a *KVDTypeIngressAdapter) Encode(src []float32, tokens int) (codes, scales []byte, overflow bool, err error) {
	if a == nil {
		return nil, nil, false, errors.New("kv_dtype: nil adapter")
	}
	if tokens < 0 {
		return nil, nil, false, fmt.Errorf("kv_dtype: negative tokens %d", tokens)
	}
	want := tokens * a.Desc.KVHeads * a.Desc.HeadDim
	if len(src) != want {
		return nil, nil, false, fmt.Errorf("kv_dtype: got %d float32 elements, want %d", len(src), want)
	}
	switch a.Desc.DType {
	case KVDTypeF32:
		out := make([]byte, len(src)*4)
		for i, v := range src {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		}
		return out, nil, false, nil
	case KVDTypeF16:
		out := make([]byte, len(src)*2)
		for i, v := range src {
			binary.LittleEndian.PutUint16(out[i*2:], float32ToFloat16Bits(v))
		}
		return out, nil, false, nil
	case KVDTypeQ8_0:
		return encodeQ8_0KV(src, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	case KVDTypeQ4_0:
		return encodeQ4_0KV(src, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	case KVDTypeFP8:
		return encodeFP8KV(src, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	case KVDTypeNVFP4:
		return kvcache.QuantizeBlock16NVFP4(src, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	default:
		return nil, nil, false, fmt.Errorf("kv_dtype: unsupported encode dtype %s", a.Desc.DType)
	}
}

func (a *KVDTypeIngressAdapter) Decode(codes, scales []byte, tokens int) ([]float32, error) {
	if a == nil {
		return nil, errors.New("kv_dtype: nil adapter")
	}
	if tokens < 0 {
		return nil, fmt.Errorf("kv_dtype: negative tokens %d", tokens)
	}
	n := tokens * a.Desc.KVHeads * a.Desc.HeadDim
	switch a.Desc.DType {
	case KVDTypeF32:
		if len(codes) != n*4 {
			return nil, fmt.Errorf("kv_dtype: got %d bytes, want %d", len(codes), n*4)
		}
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(codes[i*4:]))
		}
		return out, nil
	case KVDTypeF16:
		if len(codes) != n*2 {
			return nil, fmt.Errorf("kv_dtype: got %d bytes, want %d", len(codes), n*2)
		}
		out := make([]float32, n)
		for i := range out {
			out[i] = float16BitsToFloat32(binary.LittleEndian.Uint16(codes[i*2:]))
		}
		return out, nil
	case KVDTypeQ8_0:
		return decodeQ8_0KV(codes, scales, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	case KVDTypeQ4_0:
		return decodeQ4_0KV(codes, scales, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	case KVDTypeFP8:
		return decodeFP8KV(codes, scales, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	case KVDTypeNVFP4:
		return kvcache.DequantizeBlock16NVFP4(codes, scales, a.Desc.KVHeads, a.Desc.HeadDim, tokens)
	default:
		return nil, fmt.Errorf("kv_dtype: unsupported decode dtype %s", a.Desc.DType)
	}
}

func encodeQ8_0KV(src []float32, kvHeads, headDim, tokens int) (codes, scales []byte, overflow bool, err error) {
	groupsPerVec := (headDim + 31) / 32
	totalVecs := tokens * kvHeads
	codes = make([]byte, totalVecs*headDim)
	scales = make([]byte, totalVecs*groupsPerVec*4)
	for v := 0; v < totalVecs; v++ {
		vBase := v * headDim
		for g := 0; g < groupsPerVec; g++ {
			start := g * 32
			end := start + 32
			if end > headDim {
				end = headDim
			}
			var amax float32
			for i := start; i < end; i++ {
				val := src[vBase+i]
				if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
					overflow = true
					continue
				}
				av := float32(math.Abs(float64(val)))
				if av > amax {
					amax = av
				}
			}
			sc := amax / 127.0
			scOff := (v*groupsPerVec + g) * 4
			binary.LittleEndian.PutUint32(scales[scOff:], math.Float32bits(sc))
			if sc == 0 || math.IsNaN(float64(sc)) || math.IsInf(float64(sc), 0) {
				continue
			}
			inv := 1.0 / sc
			for i := start; i < end; i++ {
				q := int(math.Round(float64(src[vBase+i] * inv)))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				codes[vBase+i] = byte(int8(q))
			}
		}
	}
	return codes, scales, overflow, nil
}

func decodeQ8_0KV(codes, scales []byte, kvHeads, headDim, tokens int) ([]float32, error) {
	groupsPerVec := (headDim + 31) / 32
	totalVecs := tokens * kvHeads
	if len(codes) != totalVecs*headDim || len(scales) != totalVecs*groupsPerVec*4 {
		return nil, fmt.Errorf("kv_dtype: q8_0 size mismatch")
	}
	out := make([]float32, totalVecs*headDim)
	for v := 0; v < totalVecs; v++ {
		vBase := v * headDim
		for g := 0; g < groupsPerVec; g++ {
			scOff := (v*groupsPerVec + g) * 4
			sc := math.Float32frombits(binary.LittleEndian.Uint32(scales[scOff:]))
			start := g * 32
			end := start + 32
			if end > headDim {
				end = headDim
			}
			for i := start; i < end; i++ {
				out[vBase+i] = float32(int8(codes[vBase+i])) * sc
			}
		}
	}
	return out, nil
}

func encodeQ4_0KV(src []float32, kvHeads, headDim, tokens int) (codes, scales []byte, overflow bool, err error) {
	groupsPerVec := (headDim + 31) / 32
	bytesPerVec := (headDim + 1) / 2
	totalVecs := tokens * kvHeads
	codes = make([]byte, totalVecs*bytesPerVec)
	scales = make([]byte, totalVecs*groupsPerVec*2)
	for v := 0; v < totalVecs; v++ {
		vBase := v * headDim
		codeBase := v * bytesPerVec
		for g := 0; g < groupsPerVec; g++ {
			start := g * 32
			end := start + 32
			if end > headDim {
				end = headDim
			}
			var amax float32
			for i := start; i < end; i++ {
				val := src[vBase+i]
				if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
					overflow = true
					continue
				}
				av := float32(math.Abs(float64(val)))
				if av > amax {
					amax = av
				}
			}
			scaleVal := amax / 7.0
			if scaleVal > 65504.0 {
				scaleVal = 65504.0
				overflow = true
			}
			scBits := float32ToFloat16Bits(scaleVal)
			scOff := (v*groupsPerVec + g) * 2
			binary.LittleEndian.PutUint16(scales[scOff:], scBits)
			sc := float16BitsToFloat32(scBits)
			if sc == 0 || math.IsNaN(float64(sc)) || math.IsInf(float64(sc), 0) {
				if amax > 0 {
					overflow = true
				}
				continue
			}
			inv := 1.0 / sc
			for i := start; i < end; i++ {
				val := src[vBase+i]
				var q int
				if !math.IsNaN(float64(val)) && !math.IsInf(float64(val), 0) {
					q = int(math.Round(float64(val * inv)))
					if q > 7 {
						q = 7
					} else if q < -8 {
						q = -8
					}
				}
				nib := byte(q + 8)
				byteIdx := codeBase + i/2
				if i%2 == 0 {
					codes[byteIdx] = (codes[byteIdx] & 0xf0) | (nib & 0x0f)
				} else {
					codes[byteIdx] = (codes[byteIdx] & 0x0f) | ((nib & 0x0f) << 4)
				}
			}
		}
	}
	return codes, scales, overflow, nil
}

func decodeQ4_0KV(codes, scales []byte, kvHeads, headDim, tokens int) ([]float32, error) {
	groupsPerVec := (headDim + 31) / 32
	bytesPerVec := (headDim + 1) / 2
	totalVecs := tokens * kvHeads
	if len(codes) != totalVecs*bytesPerVec || len(scales) != totalVecs*groupsPerVec*2 {
		return nil, fmt.Errorf("kv_dtype: q4_0 size mismatch")
	}
	out := make([]float32, totalVecs*headDim)
	for v := 0; v < totalVecs; v++ {
		vBase := v * headDim
		codeBase := v * bytesPerVec
		for g := 0; g < groupsPerVec; g++ {
			scOff := (v*groupsPerVec + g) * 2
			sc := float16BitsToFloat32(binary.LittleEndian.Uint16(scales[scOff:]))
			if sc == 0 || math.IsNaN(float64(sc)) || math.IsInf(float64(sc), 0) {
				continue
			}
			start := g * 32
			end := start + 32
			if end > headDim {
				end = headDim
			}
			for i := start; i < end; i++ {
				b := codes[codeBase+i/2]
				var nib byte
				if i%2 == 0 {
					nib = b & 0x0f
				} else {
					nib = (b >> 4) & 0x0f
				}
				out[vBase+i] = float32(int(nib)-8) * sc
			}
		}
	}
	return out, nil
}

func encodeFP8KV(src []float32, kvHeads, headDim, tokens int) (codes, scales []byte, overflow bool, err error) {
	totalVecs := tokens * kvHeads
	codes = make([]byte, totalVecs*headDim)
	scales = make([]byte, totalVecs*4)
	for v := 0; v < totalVecs; v++ {
		vBase := v * headDim
		var amax float32
		for i := 0; i < headDim; i++ {
			val := src[vBase+i]
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				overflow = true
				continue
			}
			av := float32(math.Abs(float64(val)))
			if av > amax {
				amax = av
			}
		}
		sc := amax / kvcache.NVFP4MaxE4M3FN
		binary.LittleEndian.PutUint32(scales[v*4:], math.Float32bits(sc))
		if sc == 0 {
			continue
		}
		inv := 1.0 / sc
		for i := 0; i < headDim; i++ {
			val := src[vBase+i] * inv
			sign := byte(0)
			if math.Signbit(float64(val)) {
				sign = 0x80
				val = -val
			}
			code, ov := kvcache.EncodeE4M3FN(val)
			if ov {
				overflow = true
			}
			codes[vBase+i] = sign | code
		}
	}
	return codes, scales, overflow, nil
}

func decodeFP8KV(codes, scales []byte, kvHeads, headDim, tokens int) ([]float32, error) {
	totalVecs := tokens * kvHeads
	if len(codes) != totalVecs*headDim || len(scales) != totalVecs*4 {
		return nil, fmt.Errorf("kv_dtype: fp8 size mismatch")
	}
	out := make([]float32, totalVecs*headDim)
	for v := 0; v < totalVecs; v++ {
		sc := math.Float32frombits(binary.LittleEndian.Uint32(scales[v*4:]))
		vBase := v * headDim
		for i := 0; i < headDim; i++ {
			c := codes[vBase+i]
			mag := kvcache.DecodeE4M3FN(c & 0x7F)
			if c&0x80 != 0 {
				mag = -mag
			}
			out[vBase+i] = mag * sc
		}
	}
	return out, nil
}

func float32ToFloat16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int((b >> 23) & 0xff)
	mant := b & 0x7fffff
	if exp == 0xff {
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	exp = exp - 127 + 15
	if exp >= 31 {
		return sign | 0x7c00
	}
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	return sign | uint16(exp<<10) | uint16((mant+0x1000)>>13)
}

func float16BitsToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x03ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for mant&0x0400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x03ff
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	case 31:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000)
	default:
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
}
