package quantmatrix

import "fmt"

// QuantLayerSpec describes a weight tensor's quantization layout for compression estimation.
type QuantLayerSpec struct {
	Name          string
	NumParams     int64
	WeightBits    float64
	GroupSize     int
	ScaleBits     float64
	ZeroPointBits float64
}

// CompressionEstimate summarizes estimated memory footprint and effective bits per weight.
type CompressionEstimate struct {
	TotalParams      int64
	TotalBits        float64
	TotalBytes       int64
	EffectiveBPW     float64
	CompressionRatio float64
}

// EstimateQuantCompression computes closed-form bits-per-weight and byte footprint
// from layer specs against a baselineFPBits (e.g. 16 for FP16/BF16) without materializing weights.
func EstimateQuantCompression(layers []QuantLayerSpec, baselineFPBits float64) (CompressionEstimate, error) {
	if baselineFPBits <= 0 {
		return CompressionEstimate{}, fmt.Errorf("quantmatrix: baselineFPBits must be positive, got %v", baselineFPBits)
	}
	var est CompressionEstimate
	for _, l := range layers {
		if l.NumParams < 0 {
			return CompressionEstimate{}, fmt.Errorf("quantmatrix: layer %q has negative params %d", l.Name, l.NumParams)
		}
		if l.WeightBits <= 0 {
			return CompressionEstimate{}, fmt.Errorf("quantmatrix: layer %q has non-positive weight bits %v", l.Name, l.WeightBits)
		}
		if l.NumParams == 0 {
			continue
		}
		metaBitsPerParam := 0.0
		if l.GroupSize > 0 {
			metaBitsPerParam = (l.ScaleBits + l.ZeroPointBits) / float64(l.GroupSize)
		} else if l.ScaleBits > 0 || l.ZeroPointBits > 0 {
			metaBitsPerParam = (l.ScaleBits + l.ZeroPointBits) / float64(l.NumParams)
		}
		est.TotalParams += l.NumParams
		est.TotalBits += float64(l.NumParams) * (l.WeightBits + metaBitsPerParam)
	}
	if est.TotalParams == 0 {
		return est, nil
	}
	est.EffectiveBPW = est.TotalBits / float64(est.TotalParams)
	est.TotalBytes = int64((est.TotalBits + 7.0) / 8.0)
	if est.EffectiveBPW > 0 {
		est.CompressionRatio = baselineFPBits / est.EffectiveBPW
	}
	return est, nil
}
