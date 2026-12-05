package model

import (
	"math"
	"sync"
)

type gemma4InvKey struct {
	layer        int
	thetaBits    uint64
	ropeDim      int
	half         int
	sliding      bool
	skipFreqs    bool
	ropeFreqsLen int
	ropeFreqHash uint64
}

var gemma4InvCache sync.Map // map[gemma4InvKey][]float64

func (m *Model) gemma4InvFreq(l, ropeDim int, ropeFreqs []float64) []float64 {
	cfg := m.Cfg
	half := ropeDim / 2
	theta := cfg.ropeThetaForLayer(l)
	sliding := cfg.gemma4LayerIsSliding(l)
	skip := gemma4SkipRopeFreqs()
	useFreqs := !sliding && ropeFreqs != nil && !skip

	key := gemma4InvKey{
		layer:        l,
		thetaBits:    math.Float64bits(theta),
		ropeDim:      ropeDim,
		half:         half,
		sliding:      sliding,
		skipFreqs:    skip,
		ropeFreqsLen: len(ropeFreqs),
	}
	if useFreqs {
		key.ropeFreqHash = gemma4RopeFreqsHash(ropeFreqs)
	}
	if inv, ok := gemma4InvCache.Load(key); ok {
		return inv.([]float64)
	}

	inv := make([]float64, half)
	for j := 0; j < half; j++ {
		inv[j] = 1.0 / math.Pow(theta, float64(2*j)/float64(ropeDim))
	}
	if useFreqs {
		for j := 0; j < half && j < len(ropeFreqs); j++ {
			if ropeFreqs[j] != 0 {
				inv[j] /= ropeFreqs[j]
			}
		}
	}
	actual, _ := gemma4InvCache.LoadOrStore(key, inv)
	return actual.([]float64)
}

func gemma4RopeFreqsHash(f []float64) uint64 {
	h := uint64(1469598103934665603)
	for _, v := range f {
		b := math.Float64bits(v)
		for i := 0; i < 8; i++ {
			h ^= (b >> (uint(i) * 8)) & 0xff
			h *= 1099511628211
		}
	}
	return h
}
