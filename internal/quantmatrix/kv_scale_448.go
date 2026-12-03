package quantmatrix

import (
	"fmt"
	"math"
)

// KVScale448Divisor is the shared FP8 E4M3 max finite value used as the single
// KV cache quantization scale denominator (amax / 448) for FP8 and NVFP4.
const KVScale448Divisor = 448.0

// KVScaleFormat identifies KV cache formats sharing the amax/448 scale convention.
type KVScaleFormat string

const (
	KVScaleFormatFP8   KVScaleFormat = "fp8"
	KVScaleFormatNVFP4 KVScaleFormat = "nvfp4"
)

// ComputeKVScale448 returns the single KV quantization scale amax / 448.0.
func ComputeKVScale448(amax float64) (float64, error) {
	if math.IsNaN(amax) || math.IsInf(amax, 0) || amax < 0 {
		return 0, fmt.Errorf("quantmatrix: invalid amax %v", amax)
	}
	return amax / KVScale448Divisor, nil
}

// ComputeKVScaleFromValues448 computes amax = max(|values|) and scale = amax / 448.0.
func ComputeKVScaleFromValues448(values []float64) (amax, scale float64, err error) {
	if len(values) == 0 {
		return 0, 0, fmt.Errorf("quantmatrix: empty values")
	}
	for _, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, 0, fmt.Errorf("quantmatrix: non-finite value %v", v)
		}
		if a := math.Abs(v); a > amax {
			amax = a
		}
	}
	return amax, amax / KVScale448Divisor, nil
}

// QuantizeKVWithScale448 quantizes and dequantizes values using the shared amax/448
// scale convention for FP8 or NVFP4 KV cache export.
func QuantizeKVWithScale448(values []float64, format KVScaleFormat) ([]float64, float64, error) {
	switch format {
	case KVScaleFormatFP8, KVScaleFormatNVFP4:
	default:
		return nil, 0, fmt.Errorf("quantmatrix: unsupported KV scale format %q", format)
	}
	amax, scale, err := ComputeKVScaleFromValues448(values)
	if err != nil {
		return nil, 0, err
	}
	out := make([]float64, len(values))
	if amax == 0 || scale == 0 {
		return out, 0, nil
	}
	for i, v := range values {
		q := math.Round(math.Max(-KVScale448Divisor, math.Min(KVScale448Divisor, v/scale)))
		out[i] = q * scale
	}
	return out, scale, nil
}
