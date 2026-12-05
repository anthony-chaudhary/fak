package model

import "math"

func ropeLongFactor(cfg Config) []float64 {
	if !cfg.isLongrope() {
		return nil
	}
	rs := cfg.LongRope
	if cfg.MaxPositionEmbeddings > rs.OriginalMaxPositionEmbeddings && len(rs.LongFactor) > 0 {
		return rs.LongFactor
	}
	return rs.ShortFactor
}

func longropeFactorPinned(cfg Config) bool {
	f := ropeLongFactor(cfg)
	if f == nil {
		return true // not longrope: nothing to pin
	}
	return len(f) == cfg.HeadDim/2
}

func longropeAttnScaleMul(cfg Config) float64 {
	if !cfg.isLongrope() {
		return 1.0
	}
	orig := cfg.LongRope.OriginalMaxPositionEmbeddings
	maxp := cfg.MaxPositionEmbeddings
	if orig <= 1 || maxp <= orig {
		return 1.0
	}
	rotaryScale := math.Sqrt(1.0 + math.Log(float64(maxp)/float64(orig))/math.Log(float64(orig)))
	return rotaryScale * rotaryScale
}
