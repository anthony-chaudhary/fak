package radixkv

import "sort"

// DecodeLookaheadConfig configures L+2 expert lookahead prefetching and barriers.
type DecodeLookaheadConfig struct {
	LayerOffset         int     // defaults to 2 (layer L+2)
	ScoreThreshold      float64 // defaults to 0.062
	TopKPerLayer        int     // defaults to 24
	MaxInFlight         int     // defaults to 32
	BarrierStride       int     // defaults to 4 layers
	MinPinMarginForFast int     // defaults to 2; below this falls back to barrier every 1 layer
}

// DefaultDecodeLookaheadConfig returns calibrated priors for streamed MoE lookahead.
func DefaultDecodeLookaheadConfig() DecodeLookaheadConfig {
	return DecodeLookaheadConfig{
		LayerOffset:         2,
		ScoreThreshold:      0.062,
		TopKPerLayer:        24,
		MaxInFlight:         32,
		BarrierStride:       4,
		MinPinMarginForFast: 2,
	}
}

// ExpertScore pairs an expert ID with its router score.
type ExpertScore struct {
	ExpertID int
	Score    float64
}

// SelectLookaheadExperts picks up to TopKPerLayer experts with score >= ScoreThreshold,
// capped by remaining in-flight capacity, sorted descending by score.
func SelectLookaheadExperts(cfg DecodeLookaheadConfig, scores []ExpertScore, currentInFlight int) []int {
	if currentInFlight >= cfg.MaxInFlight || len(scores) == 0 {
		return nil
	}
	filtered := make([]ExpertScore, 0, len(scores))
	for _, s := range scores {
		if s.Score >= cfg.ScoreThreshold {
			filtered = append(filtered, s)
		}
	}
	sort.Slice(filtered, func(i, j int) bool {
		if filtered[i].Score != filtered[j].Score {
			return filtered[i].Score > filtered[j].Score
		}
		return filtered[i].ExpertID < filtered[j].ExpertID
	})
	limit := min(cfg.TopKPerLayer, cfg.MaxInFlight-currentInFlight, len(filtered))
	out := make([]int, limit)
	for i := 0; i < limit; i++ {
		out[i] = filtered[i].ExpertID
	}
	return out
}

// EffectiveBarrierStride returns cfg.BarrierStride when pinMargin >= cfg.MinPinMarginForFast,
// otherwise falls back to 1 (drain every layer).
func EffectiveBarrierStride(cfg DecodeLookaheadConfig, pinMargin int) int {
	if pinMargin < cfg.MinPinMarginForFast || cfg.BarrierStride <= 1 {
		return 1
	}
	return cfg.BarrierStride
}
