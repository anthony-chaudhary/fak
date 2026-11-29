package ggufload

import "math"

// MMAPrecisionMode selects whether the f16-overflow amax guard runs.
type MMAPrecisionMode uint8

const (
	MMAPrecisionDefault MMAPrecisionMode = iota
	MMAPrecisionF32
)

const (
	amaxRescaleThreshold = 32768.0
	f16MaxFinite         = 65504.0
)

// ComputeAmaxPow2Rescale computes a power-of-two scale factor (<= 1.0) so that
// narrowing x to float16 does not overflow 65504. When mode is not
// MMAPrecisionF32, it returns 1.0 immediately with no scan overhead.
func ComputeAmaxPow2Rescale(x []float32, mode MMAPrecisionMode) float32 {
	if mode != MMAPrecisionF32 || len(x) == 0 {
		return 1.0
	}
	var amax float32
	for _, v := range x {
		av := float32(math.Abs(float64(v)))
		if math.IsNaN(float64(av)) {
			return 1.0
		}
		if av > amax {
			amax = av
		}
	}
	if amax <= amaxRescaleThreshold {
		return 1.0
	}
	scale := float32(1.0)
	for amax*scale > f16MaxFinite {
		scale *= 0.5
	}
	return scale
}
