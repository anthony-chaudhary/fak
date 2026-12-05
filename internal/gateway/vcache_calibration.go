package gateway

import "strings"

type VCacheRuntimeCalibration struct {
	Provider          string
	Model             string
	Source            string
	TS                string
	TTLMillis         int64
	TTLMeasured       bool
	MinPrefixTokens   int64
	MinPrefixMeasured bool
	ReadMult          float64
	ReadMultMeasured  bool
	Write5mMult       float64
	Write5mMeasured   bool
	Write1hMult       float64
	Write1hMeasured   bool
}

func cloneVCacheRuntimeCalibration(in *VCacheRuntimeCalibration) *VCacheRuntimeCalibration {
	if in == nil {
		return nil
	}
	out := *in
	return &out
}

func (c *VCacheRuntimeCalibration) matchesModel(model string) bool {
	return c == nil || strings.TrimSpace(c.Model) == "" || strings.EqualFold(strings.TrimSpace(c.Model), strings.TrimSpace(model))
}

func (c *VCacheRuntimeCalibration) admitsAnchor(model string, estimatedTokens int) bool {
	if !c.matchesModel(model) {
		return true
	}
	if c == nil || !c.MinPrefixMeasured || c.MinPrefixTokens <= 0 {
		return true
	}
	return int64(estimatedTokens) >= c.MinPrefixTokens
}

func (c *VCacheRuntimeCalibration) wantsExplicitOneHourTTL(model string) bool {
	if !c.matchesModel(model) || c == nil || !c.TTLMeasured || c.TTLMillis <= 0 {
		return true
	}
	return c.TTLMillis < 60*60*1000
}

func (c *VCacheRuntimeCalibration) ApplyCachePricing(p CachePricing) CachePricing {
	if c != nil && c.ReadMultMeasured && c.ReadMult > 0 {
		p.CacheReadMultiplier = c.ReadMult
	}
	if c != nil && c.Write5mMeasured && c.Write5mMult > 0 {
		p.CacheWrite5mMultiplier = c.Write5mMult
	}
	if c != nil && c.Write1hMeasured && c.Write1hMult > 0 {
		p.CacheWrite1hMultiplier = c.Write1hMult
	}
	return p
}
