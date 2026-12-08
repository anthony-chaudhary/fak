package model

import (
	"math"
	"sync"
)

func invFreq(cfg Config, layer int) []float64 {
	rotaryDim := cfg.rotaryDim()
	half := rotaryDim / 2
	if cfg.layerIsNoPE(layer) {
		return make([]float64, half)
	}
	factor := ropeLongFactor(cfg) // nil unless longrope
	theta := cfg.ropeThetaForLayer(layer)
	denom := cfg.invFreqDenom()
	inv := make([]float64, half)
	for j := 0; j < half; j++ {
		inv[j] = 1.0 / math.Pow(theta, float64(2*j)/float64(denom))
		if factor != nil && j < len(factor) && factor[j] != 0 {
			inv[j] /= factor[j]
		}
	}
	applyRopeScaling(cfg, inv)
	return inv
}

func (c Config) invFreqDenom() int {
	if c.IsQwen35Hybrid() || c.isMiniMax() {
		return c.rotaryDim()
	}
	if c.usesMLAMoELayout() && c.QKRopeHeadDim > 0 {
		return c.QKRopeHeadDim
	}
	return c.rotaryDim()
}

func (c Config) rotaryDim() int {
	if c.PartialRotaryFactor <= 0 || c.PartialRotaryFactor >= 1 {
		return c.HeadDim
	}
	dim := int(float64(c.HeadDim) * c.PartialRotaryFactor)
	if dim < 2 {
		dim = 2
	}
	if dim > c.HeadDim {
		dim = c.HeadDim
	}
	if dim%2 != 0 {
		dim--
	}
	return dim
}

type ropeInvKey struct {
	headDim                       int
	rotaryDim                     int
	denom                         int // the inv_freq denominator (head_dim / rotary_dim / qk_rope_head_dim) — see invFreqDenom
	thetaBits                     uint64
	layer                         int
	scaling                       string
	factorBits, lowBits, highBits uint64
	origCtx                       int
	correctionThetaBits           uint64
	betaFastBits, betaSlowBits    uint64
	truncate                      bool
	truncateSet                   bool
	longropeFactorHash            uint64
	nope                          bool
}

var ropeInvCache sync.Map // map[ropeInvKey][]float64

func cachedInvFreq(cfg Config, layer int) []float64 {
	rp, factor, origCtx, correctionThetaBits := cfg.ropeInvCacheParams()
	truncate := false
	truncateSet := false
	if rp.Truncate != nil {
		truncate = *rp.Truncate
		truncateSet = true
	}
	key := ropeInvKey{
		headDim:             cfg.HeadDim,
		rotaryDim:           cfg.rotaryDim(),
		denom:               cfg.invFreqDenom(),
		thetaBits:           math.Float64bits(cfg.ropeThetaForLayer(layer)),
		layer:               layer,
		scaling:             cfg.RopeScaling,
		factorBits:          math.Float64bits(factor),
		lowBits:             math.Float64bits(cfg.RopeLowFreqFactor),
		highBits:            math.Float64bits(cfg.RopeHighFreqFactor),
		origCtx:             origCtx,
		correctionThetaBits: correctionThetaBits,
		betaFastBits:        math.Float64bits(rp.BetaFast),
		betaSlowBits:        math.Float64bits(rp.BetaSlow),
		truncate:            truncate,
		truncateSet:         truncateSet,
		longropeFactorHash:  ropeFactorHash(cfg),
		nope:                cfg.layerIsNoPE(layer),
	}
	if inv, ok := ropeInvCache.Load(key); ok {
		return inv.([]float64)
	}
	inv := invFreq(cfg, layer)
	actual, _ := ropeInvCache.LoadOrStore(key, inv)
	return actual.([]float64)
}

func (c Config) ropeThetaForLayer(layer int) float64 {
	if layer >= 0 && layer < len(c.RopeThetaPerLayer) && c.RopeThetaPerLayer[layer] != 0 {
		return c.RopeThetaPerLayer[layer]
	}
	return c.RopeTheta
}

func ropeFactorHash(cfg Config) uint64 {
	f := ropeLongFactor(cfg)
	if f == nil {
		return 0
	}
	// FNV-1a over the factor bits.
	h := uint64(1469598103934665603)
	for _, v := range f {
		b := math.Float64bits(v)
		for s := 0; s < 64; s += 8 {
			h ^= (b >> uint(s)) & 0xff
			h *= 1099511628211
		}
	}
	return h
}

// ropeRow returns cos/sin (length head_dim/2) for absolute position p.
func ropeRow(cfg Config, p int) (cos, sin []float32) {
	return ropeRowForLayer(cfg, 0, p)
}

func ropeRowForLayer(cfg Config, layer, p int) (cos, sin []float32) {
	return ropeRowFromInvScaled(cachedInvFreq(cfg, layer), p, cfg.ropeAttentionFactor())
}

func ropeRowFromInv(inv []float64, p int) (cos, sin []float32) {
	return ropeRowFromInvScaled(inv, p, 1)
}

func ropeRowFromInvScaled(inv []float64, p int, scale float64) (cos, sin []float32) {
	cos = make([]float32, len(inv))
	sin = make([]float32, len(inv))
	ropeRowIntoScaled(cos, sin, inv, p, scale)
	return
}

func ropeRowIntoScaled(cos, sin []float32, inv []float64, p int, scale float64) {
	ropeRowInto(cos, sin, inv, p)
	if scale != 0 && scale != 1 {
		s := float32(scale)
		for i := range cos {
			cos[i] *= s
			sin[i] *= s
		}
	}
}

func ropeRowInto(cos, sin []float32, inv []float64, p int) {
	for j := range inv {
		a := float64(p) * inv[j]
		cos[j] = float32(math.Cos(a))
		sin[j] = float32(math.Sin(a))
	}
}

func applyRopeRow(hv, cos, sin []float32) {
	half := len(cos)
	for j := 0; j < half; j++ {
		a, b := hv[j], hv[j+half]
		hv[j] = float32(a*cos[j]) - float32(b*sin[j])
		hv[j+half] = float32(b*cos[j]) + float32(a*sin[j])
	}
}

func applyRopeTailInterleaved(hv, cos, sin []float32, ropeDim int) {
	tail := len(hv) - ropeDim
	for j := 0; j < ropeDim/2; j++ {
		i := tail + 2*j
		a, b := hv[i], hv[i+1]
		hv[i] = float32(a*cos[j]) - float32(b*sin[j])
		hv[i+1] = float32(b*cos[j]) + float32(a*sin[j])
	}
}

func v41RopeThetaForLayer(cfg Config, layer int) float64 {
	if v41CompressRatioAt(cfg, layer) > 0 {
		return cfg.DeepSeekV41.CompressRopeTheta
	}
	return cfg.ropeThetaForLayer(layer)
}

func v41RopeTableForLayer(cfg Config, layer, p int) (cos, sin []float32) {
	n := cfg.QKRopeHeadDim / 2
	theta := v41RopeThetaForLayer(cfg, layer)
	if v41CompressRatioAt(cfg, layer) > 0 {
		if cfg.RopeScaling == "yarn" {
			inv := make([]float64, n)
			for j := range inv {
				inv[j] = 1 / math.Pow(theta, float64(2*j)/float64(cfg.QKRopeHeadDim))
			}
			rp := cfg.effectiveRopeParameters()
			rp.RopeTheta = theta
			rp.Truncate = nil // the reference always floors/ceils the correction range
			cfg.HeadDim = cfg.QKRopeHeadDim
			cfg.PartialRotaryFactor = 0
			cfg.RopeTheta = theta
			cfg.RopeParameters = RopeParameters{"default": rp}
			applyRopeScaling(cfg, inv)
			return ropeRowFromInv(inv, p)
		}
	}
	cos = make([]float32, n)
	sin = make([]float32, n)
	for j := 0; j < n; j++ {
		a := float64(p) / math.Pow(theta, float64(2*j)/float64(cfg.QKRopeHeadDim))
		cv := float32(math.Cos(a))
		sv := float32(math.Sin(a))
		cos[j] = cv
		sin[j] = sv
	}
	return cos, sin
}
