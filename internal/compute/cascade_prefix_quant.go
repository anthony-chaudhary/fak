package compute

import (
	"fmt"
	"math"
)

type CascadePrefixFormat int

const (
	CascadePrefixF16 CascadePrefixFormat = iota
	CascadePrefixFP8E4M3
	CascadePrefixNVFP4
)

func (f CascadePrefixFormat) String() string {
	switch f {
	case CascadePrefixF16:
		return "f16"
	case CascadePrefixFP8E4M3:
		return "fp8_e4m3"
	case CascadePrefixNVFP4:
		return "nvfp4"
	default:
		return fmt.Sprintf("unknown(%d)", int(f))
	}
}

const CascadeNVFP4BlockLen = 16

var cascadeNVFP4E2M1LUT = [16]float32{
	0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
	-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
}

func EncodeNVFP4Nibble(v float32) uint8 {
	sign := uint8(0)
	av := v
	if av < 0 {
		sign = 8
		av = -av
	}
	bestIdx := uint8(0)
	bestErr := float32(math.MaxFloat32)
	for i := uint8(0); i < 8; i++ {
		d := float32(math.Abs(float64(av - cascadeNVFP4E2M1LUT[i])))
		if d < bestErr {
			bestErr = d
			bestIdx = i
		}
	}
	return sign | bestIdx
}

func DecodeNVFP4Nibble(n uint8) float32 {
	return cascadeNVFP4E2M1LUT[n&0xF]
}

func QuantizePrefixF16Row(src []float32, dst []uint16) {
	for i, v := range src {
		dst[i] = cascade2DF32ToF16Bits(v)
	}
}

func DequantizePrefixF16Row(src []uint16, dst []float32) {
	for i, h := range src {
		dst[i] = cascade2DF16BitsToF32(h)
	}
}

func QuantizePrefixFP8E4M3Row(src []float32, dst []uint8) float32 {
	return QuantizeFP8E4M3Row(src, dst)
}

func DequantizePrefixFP8E4M3Row(src []uint8, scale float32, dst []float32) {
	DequantizeFP8E4M3Row(src, scale, dst)
}

func QuantizePrefixNVFP4Row(src []float32, dstPacked []uint8, dstScales []float32) error {
	if len(src)%CascadeNVFP4BlockLen != 0 {
		return fmt.Errorf("nvfp4 quantize: len=%d must be multiple of %d", len(src), CascadeNVFP4BlockLen)
	}
	if len(dstPacked) < len(src)/2 {
		return fmt.Errorf("nvfp4 quantize: dstPacked len=%d < %d", len(dstPacked), len(src)/2)
	}
	nb := len(src) / CascadeNVFP4BlockLen
	if len(dstScales) < nb {
		return fmt.Errorf("nvfp4 quantize: dstScales len=%d < %d", len(dstScales), nb)
	}
	for b := 0; b < nb; b++ {
		blk := src[b*CascadeNVFP4BlockLen : (b+1)*CascadeNVFP4BlockLen]
		var amax float32
		for _, v := range blk {
			av := float32(math.Abs(float64(v)))
			if av > amax {
				amax = av
			}
		}
		sc := amax / 6.0
		dstScales[b] = sc
		inv := float32(0)
		if sc > 1e-30 {
			inv = 1.0 / sc
		}
		for i := 0; i < CascadeNVFP4BlockLen; i += 2 {
			lo := EncodeNVFP4Nibble(blk[i] * inv)
			hi := EncodeNVFP4Nibble(blk[i+1] * inv)
			dstPacked[b*(CascadeNVFP4BlockLen/2)+i/2] = (hi << 4) | lo
		}
	}
	return nil
}

func DequantizePrefixNVFP4Row(srcPacked []uint8, srcScales []float32, dst []float32) error {
	if len(dst)%CascadeNVFP4BlockLen != 0 {
		return fmt.Errorf("nvfp4 dequantize: len=%d must be multiple of %d", len(dst), CascadeNVFP4BlockLen)
	}
	nb := len(dst) / CascadeNVFP4BlockLen
	for b := 0; b < nb; b++ {
		sc := srcScales[b]
		for i := 0; i < CascadeNVFP4BlockLen; i += 2 {
			byteVal := srcPacked[b*(CascadeNVFP4BlockLen/2)+i/2]
			dst[b*CascadeNVFP4BlockLen+i] = DecodeNVFP4Nibble(byteVal&0xF) * sc
			dst[b*CascadeNVFP4BlockLen+i+1] = DecodeNVFP4Nibble(byteVal>>4) * sc
		}
	}
	return nil
}

type CascadePrefixVRAMPlan struct {
	SharedPrefixBytes   int64
	TotalSuffixBytes    int64
	TotalVRAMBytes      int64
	PrefixBandwidthGain float64
}

func EstimateCascadePrefixVRAM(cAgents, prefixTokens, suffixTokens, kvHeads, headDim, layers int, prefFmt CascadePrefixFormat, sufFmt CascadeSuffixFormat) CascadePrefixVRAMPlan {
	kvElemsPerTok := int64(2) * int64(kvHeads) * int64(headDim) * int64(layers)
	var prefBytes int64
	var bwGain float64
	switch prefFmt {
	case CascadePrefixF16:
		prefBytes = int64(prefixTokens) * kvElemsPerTok * 2
		bwGain = 1.0
	case CascadePrefixFP8E4M3:
		scales := int64(prefixTokens) * int64(2) * int64(kvHeads) * int64(layers) * 4
		prefBytes = int64(prefixTokens)*kvElemsPerTok + scales
		bwGain = 2.0
	case CascadePrefixNVFP4:
		scales := int64(prefixTokens) * int64(2) * int64(kvHeads) * int64(headDim/CascadeNVFP4BlockLen) * int64(layers) * 4
		prefBytes = (int64(prefixTokens)*kvElemsPerTok)/2 + scales
		bwGain = 2.67
	}
	var sufBytesPerAgent int64
	switch sufFmt {
	case CascadeSuffixFP8E4M3:
		scales := int64(suffixTokens) * int64(2) * int64(kvHeads) * int64(layers) * 4
		sufBytesPerAgent = int64(suffixTokens)*kvElemsPerTok + scales
	default:
		blks := int64(headDim / Cascade2DQ8_0BlockLen)
		sufBytesPerAgent = int64(suffixTokens) * int64(2) * int64(kvHeads) * blks * Cascade2DQ8_0BlockB * int64(layers)
	}
	totSuf := sufBytesPerAgent * int64(cAgents)
	return CascadePrefixVRAMPlan{
		SharedPrefixBytes:   prefBytes,
		TotalSuffixBytes:    totSuf,
		TotalVRAMBytes:      prefBytes + totSuf,
		PrefixBandwidthGain: bwGain,
	}
}
