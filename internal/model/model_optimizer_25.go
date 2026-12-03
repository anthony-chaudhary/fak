package model

import (
	"errors"
	"fmt"
	"math"
)

const (
	// NVFP4BlockSize is the fixed group size for NVFP4 two-level block quantization.
	NVFP4BlockSize = 16

	// FP8E4M3Max is the maximum finite magnitude representable in FP8 E4M3FN.
	FP8E4M3Max float32 = 448.0

	// NVFP4E2M1Max is the maximum finite magnitude representable in FP4 E2M1.
	NVFP4E2M1Max float32 = 6.0
)

// nvfp4Magnitudes lists the 8 non-negative E2M1 magnitudes indexed by 3-bit code 0..7.
var nvfp4Magnitudes = [8]float32{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}

// QuantizeFP8E4M3 encodes a float32 value into FP8 E4M3FN using round-to-nearest-even
// with saturation to [-448, 448]. NaN encodes to 0x7f.
func QuantizeFP8E4M3(v float32) uint8 {
	bits := math.Float32bits(v)
	sign := uint8((bits >> 31) & 1)
	if math.IsNaN(float64(v)) {
		return (sign << 7) | 0x7f
	}
	absVal := math.Abs(float64(v))
	if absVal == 0 {
		return sign << 7
	}
	if absVal >= float64(FP8E4M3Max) {
		return (sign << 7) | 0x7e // exp=15, mant=6 => 448.0
	}

	// Subnormal range: exp_e4m3 == 0 => value = mant * 2^-9, mant in [0..7].
	// Smallest normal in E4M3 is 2^(1-7) = 2^-6 = 0.015625.
	const minNormal = 1.0 / 64.0
	if absVal < minNormal {
		scaled := absVal * 512.0 // * 2^9
		mant := roundToNearestEven(scaled)
		if mant >= 8 {
			// Rounds up to smallest normal: exp=1, mant=0.
			return (sign << 7) | (1 << 3)
		}
		return (sign << 7) | uint8(mant)
	}

	// Normal range: E4M3 bias = 7, FP32 bias = 127.
	fBits := math.Float32bits(float32(absVal))
	fExp := int((fBits >> 23) & 0xff)
	fMant := fBits & 0x7fffff

	exp := fExp - 127 + 7 // E4M3 biased exponent in [1..15]
	// Top 3 mantissa bits + round-to-nearest-even on remaining 20 bits.
	mant3 := int(fMant >> 20)
	rem := fMant & 0xfffff
	const half = 1 << 19
	if rem > half || (rem == half && (mant3&1) != 0) {
		mant3++
		if mant3 == 8 {
			mant3 = 0
			exp++
		}
	}
	if exp > 15 || (exp == 15 && mant3 > 6) {
		return (sign << 7) | 0x7e
	}
	return (sign << 7) | uint8(exp<<3) | uint8(mant3)
}

// DequantizeFP8E4M3 decodes an FP8 E4M3FN byte into float32.
func DequantizeFP8E4M3(b uint8) float32 {
	sign := uint32((b >> 7) & 1)
	exp := int((b >> 3) & 0xf)
	mant := int(b & 0x7)

	if exp == 15 && mant == 7 {
		if sign == 1 {
			return float32(math.NaN())
		}
		return float32(math.NaN())
	}
	var mag float64
	if exp == 0 {
		mag = float64(mant) / 512.0
	} else {
		mag = (1.0 + float64(mant)/8.0) * math.Exp2(float64(exp-7))
	}
	if sign == 1 {
		return float32(-mag)
	}
	return float32(mag)
}

func roundToNearestEven(x float64) int {
	fl := math.Floor(x)
	frac := x - fl
	n := int(fl)
	if frac > 0.5 || (frac == 0.5 && (n&1) != 0) {
		return n + 1
	}
	return n
}

// QuantizeNVFP4Scalar encodes a single float32 into a 4-bit E2M1 nibble using
// round-to-nearest-even with saturation to [-6.0, 6.0].
func QuantizeNVFP4Scalar(v float32) uint8 {
	var sign uint8
	if math.Signbit(float64(v)) {
		sign = 0x8
	}
	absVal := float32(math.Abs(float64(v)))
	if math.IsNaN(float64(absVal)) {
		return sign
	}

	bestIdx := 0
	bestDiff := absVal - nvfp4Magnitudes[0]
	if bestDiff < 0 {
		bestDiff = -bestDiff
	}
	for i := 1; i < len(nvfp4Magnitudes); i++ {
		diff := absVal - nvfp4Magnitudes[i]
		if diff < 0 {
			diff = -diff
		}
		if diff < bestDiff {
			bestDiff = diff
			bestIdx = i
		} else if diff == bestDiff {
			// Tie-break to even mantissa/index (all even indices have LSB=0).
			if (i & 1) == 0 {
				bestIdx = i
			}
		}
	}
	return sign | uint8(bestIdx)
}

// DequantizeNVFP4Scalar decodes a 4-bit E2M1 nibble into float32.
func DequantizeNVFP4Scalar(nibble uint8) float32 {
	mag := nvfp4Magnitudes[nibble&0x7]
	if (nibble & 0x8) != 0 {
		return -mag
	}
	return mag
}

// NVFP4BlockTensor holds packed 4-bit NVFP4 weights/activations with two-level scales:
// one global float32 scale and one FP8 E4M3 scale per 16-element block.
type NVFP4BlockTensor struct {
	NumElements int
	GlobalScale float32
	BlockScales []uint8 // FP8 E4M3FN, len = NumElements / 16
	PackedData  []uint8 // 2 nibbles per byte, len = NumElements / 2
}

// ComputeNVFP4GlobalScale returns a global scale that maps tensor amax into the
// combined dynamic range of FP8 E4M3 block scales and NVFP4 E2M1 values.
func ComputeNVFP4GlobalScale(input []float32) float32 {
	var amax float32
	for _, v := range input {
		av := float32(math.Abs(float64(v)))
		if av > amax {
			amax = av
		}
	}
	if amax == 0 {
		return 1.0
	}
	return amax / (NVFP4E2M1Max * FP8E4M3Max)
}

// QuantizeNVFP4Block16 quantizes input (length must be a positive multiple of 16)
// into packed NVFP4 with two-level scales. If globalScale <= 0, it is derived from input.
func QuantizeNVFP4Block16(input []float32, globalScale float32) (*NVFP4BlockTensor, error) {
	if len(input) == 0 || len(input)%NVFP4BlockSize != 0 {
		return nil, fmt.Errorf("nvfp4 input length %d must be a positive multiple of %d", len(input), NVFP4BlockSize)
	}
	if math.IsNaN(float64(globalScale)) || math.IsInf(float64(globalScale), 0) {
		return nil, fmt.Errorf("nvfp4 global scale must be finite: %v", globalScale)
	}
	if globalScale <= 0 {
		globalScale = ComputeNVFP4GlobalScale(input)
	}

	numBlocks := len(input) / NVFP4BlockSize
	blockScales := make([]uint8, numBlocks)
	packed := make([]uint8, len(input)/2)

	for b := 0; b < numBlocks; b++ {
		base := b * NVFP4BlockSize
		var blockAmax float32
		for i := 0; i < NVFP4BlockSize; i++ {
			av := float32(math.Abs(float64(input[base+i])))
			if av > blockAmax {
				blockAmax = av
			}
		}
		rawBlockScale := blockAmax / (NVFP4E2M1Max * globalScale)
		fp8Scale := QuantizeFP8E4M3(rawBlockScale)
		blockScales[b] = fp8Scale

		effScale := DequantizeFP8E4M3(fp8Scale) * globalScale
		for i := 0; i < NVFP4BlockSize; i += 2 {
			var q0, q1 uint8
			if effScale > 0 {
				q0 = QuantizeNVFP4Scalar(input[base+i] / effScale)
				q1 = QuantizeNVFP4Scalar(input[base+i+1] / effScale)
			}
			packed[(base+i)/2] = (q1 << 4) | (q0 & 0x0f)
		}
	}

	return &NVFP4BlockTensor{
		NumElements: len(input),
		GlobalScale: globalScale,
		BlockScales: blockScales,
		PackedData:  packed,
	}, nil
}

// DequantizeNVFP4Block16 dequantizes a packed NVFP4BlockTensor back to float32.
func DequantizeNVFP4Block16(t *NVFP4BlockTensor) ([]float32, error) {
	if t == nil {
		return nil, errors.New("nvfp4 tensor is nil")
	}
	if t.NumElements <= 0 || t.NumElements%NVFP4BlockSize != 0 {
		return nil, fmt.Errorf("invalid nvfp4 num elements: %d", t.NumElements)
	}
	numBlocks := t.NumElements / NVFP4BlockSize
	if len(t.BlockScales) != numBlocks || len(t.PackedData) != t.NumElements/2 {
		return nil, errors.New("nvfp4 tensor slice length mismatch")
	}

	out := make([]float32, t.NumElements)
	for b := 0; b < numBlocks; b++ {
		base := b * NVFP4BlockSize
		effScale := DequantizeFP8E4M3(t.BlockScales[b]) * t.GlobalScale
		for i := 0; i < NVFP4BlockSize; i += 2 {
			byteVal := t.PackedData[(base+i)/2]
			out[base+i] = DequantizeNVFP4Scalar(byteVal&0x0f) * effScale
			out[base+i+1] = DequantizeNVFP4Scalar((byteVal>>4)&0x0f) * effScale
		}
	}
	return out, nil
}

// FP8BlockTensor holds blockwise-quantized FP8 E4M3FN values and float32 per-block scales.
type FP8BlockTensor struct {
	BlockSize   int
	NumElements int
	Scales      []float32
	Data        []uint8
}

// QuantizeFP8Block performs blockwise FP8 E4M3FN quantization.
func QuantizeFP8Block(input []float32, blockSize int) (*FP8BlockTensor, error) {
	if len(input) == 0 {
		return nil, errors.New("fp8 block input must not be empty")
	}
	if blockSize <= 0 {
		return nil, fmt.Errorf("fp8 blockSize must be positive: %d", blockSize)
	}
	numBlocks := (len(input) + blockSize - 1) / blockSize
	scales := make([]float32, numBlocks)
	data := make([]uint8, len(input))

	for b := 0; b < numBlocks; b++ {
		start := b * blockSize
		end := start + blockSize
		if end > len(input) {
			end = len(input)
		}
		var amax float32
		for i := start; i < end; i++ {
			av := float32(math.Abs(float64(input[i])))
			if av > amax {
				amax = av
			}
		}
		scale := amax / FP8E4M3Max
		scales[b] = scale
		for i := start; i < end; i++ {
			if scale == 0 {
				data[i] = 0
			} else {
				data[i] = QuantizeFP8E4M3(input[i] / scale)
			}
		}
	}
	return &FP8BlockTensor{
		BlockSize:   blockSize,
		NumElements: len(input),
		Scales:      scales,
		Data:        data,
	}, nil
}

// DequantizeFP8Block reconstructs float32 values from an FP8BlockTensor.
func DequantizeFP8Block(t *FP8BlockTensor) ([]float32, error) {
	if t == nil {
		return nil, errors.New("fp8 block tensor is nil")
	}
	if t.BlockSize <= 0 || t.NumElements <= 0 || len(t.Data) != t.NumElements {
		return nil, errors.New("invalid fp8 block tensor dimensions")
	}
	expectedBlocks := (t.NumElements + t.BlockSize - 1) / t.BlockSize
	if len(t.Scales) != expectedBlocks {
		return nil, errors.New("fp8 block tensor scale count mismatch")
	}
	out := make([]float32, t.NumElements)
	for b := 0; b < expectedBlocks; b++ {
		start := b * t.BlockSize
		end := start + t.BlockSize
		if end > t.NumElements {
			end = t.NumElements
		}
		scale := t.Scales[b]
		for i := start; i < end; i++ {
			out[i] = DequantizeFP8E4M3(t.Data[i]) * scale
		}
	}
	return out, nil
}
