package model

import (
	"fmt"
	"math"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
)

func (c Config) KVCacheShape() kvbudget.Shape {
	if s, ok := c.v4FlashCompressedKVShape(); ok {
		return s
	}
	if c.KVLoraRank > 0 {
		s := kvbudget.Shape{
			Kind:          kvbudget.MLA,
			Layers:        c.NumLayers,
			KVLoraRank:    c.KVLoraRank,
			QKRopeHeadDim: c.QKRopeHeadDim,
		}
		if c.IndexNHeads > 0 && c.IndexHeadDim > 0 {
			s.IndexLayers = c.NumLayers
			s.IndexHeadDim = c.IndexHeadDim
		}
		if w := c.kvWindowPerLayer(); w != nil {
			s.PerLayer = &kvbudget.LayerProfile{Window: w}
		}
		return s
	}
	vHeadDim := c.VHeadDim
	if vHeadDim == 0 {
		vHeadDim = c.HeadDim
	}
	s := kvbudget.Shape{
		Kind:       kvbudget.MHA,
		Layers:     c.NumLayers,
		NumKVHeads: c.NumKVHeads,
		HeadDim:    c.HeadDim,
		VHeadDim:   vHeadDim,
	}
	window := c.kvWindowPerLayer()
	kvHeads := kvPerLayerOverride(c.NumKVHeadsPerLayer, c.NumLayers, c.NumKVHeads)
	headDim := kvPerLayerOverride(c.HeadDimPerLayer, c.NumLayers, c.HeadDim)
	var vPerLayer []int
	if c.VHeadDim == 0 {
		vPerLayer = headDim
	}
	if window != nil || kvHeads != nil || headDim != nil {
		s.PerLayer = &kvbudget.LayerProfile{
			Window:     window,
			NumKVHeads: kvHeads,
			HeadDim:    headDim,
			VHeadDim:   vPerLayer,
		}
	}
	return s
}

func (c Config) kvWindowPerLayer() []int {
	if c.hasKVCompressionSchedule() {
		return nil
	}
	n := c.NumLayers
	if n <= 0 || len(c.Window) == 0 {
		return nil
	}
	if n > len(c.Window) {
		n = len(c.Window)
	}
	out, windowed := make([]int, n), false
	for l := 0; l < n; l++ {
		if w := c.Window[l]; w > 0 {
			out[l], windowed = w, true
		}
	}
	if !windowed {
		return nil
	}
	return out
}

func (c Config) hasKVCompressionSchedule() bool {
	return len(c.CompressRatios) > 0 ||
		(c.DeepSeekV41 != nil && len(c.DeepSeekV41.CompressRatios) > 0)
}

func (c Config) v4FlashCompressedKVShape() (kvbudget.Shape, bool) {
	if !isDeepSeekV4FlashProfile(c) || !isDeepSeekV4FlashCompressSchedule(c.CompressRatios) ||
		c.HeadDim != 512 || c.IndexHeadDim != 128 || c.IndexNHeads != 64 {
		return kvbudget.Shape{}, false
	}
	p := &kvbudget.LayerProfile{
		Window:        make([]int, c.NumLayers),
		CompressRatio: append([]int(nil), c.CompressRatios[:c.NumLayers]...),
		IndexHeadDim:  make([]int, c.NumLayers),
	}
	for l, ratio := range p.CompressRatio {
		p.Window[l] = V4FlashWindowSize
		if ratio == 4 {
			p.IndexHeadDim[l] = c.IndexHeadDim
		}
	}
	return kvbudget.Shape{Kind: kvbudget.MLA, Layers: c.NumLayers, KVLoraRank: c.HeadDim, PerLayer: p}, true
}

func kvPerLayerOverride(xs []int, layers, uniform int) []int {
	if layers <= 0 || len(xs) == 0 {
		return nil
	}
	n := layers
	if n > len(xs) {
		n = len(xs)
	}
	out, differs := make([]int, n), false
	for l := 0; l < n; l++ {
		out[l] = xs[l]
		if xs[l] > 0 && xs[l] != uniform {
			differs = true
		}
	}
	if !differs {
		return nil
	}
	return out
}

func (c Config) PostSpillKVBlockCap(budgetBytes int64, fit ExpertSpillFit, blockTokens int, q kvbudget.Quant) (int, bool, error) {
	if fit.SpillLayers <= 0 {
		return 0, false, nil
	}
	if blockTokens <= 0 {
		return 0, false, fmt.Errorf("model: blockTokens = %d, want > 0", blockTokens)
	}
	bytesPerBlockFloat := c.KVCacheShape().KVBytesPerStream(blockTokens, q)
	if bytesPerBlockFloat <= 0 {
		return 0, false, fmt.Errorf("model: zero KV bytes per block for config")
	}
	bytesPerBlock := uint64(math.Ceil(bytesPerBlockFloat))
	rem := budgetBytes - fit.DeviceResidentBytes
	if rem <= 0 {
		return 0, true, nil
	}
	blocks, err := kvbudget.DeriveMaxBlocks(uint64(rem), 0, 1.0, bytesPerBlock)
	if err != nil {
		return 0, false, err
	}
	return blocks, true, nil
}

func (c Config) LowerKVCapFromSpill(pool *PagedKVPool, budgetBytes int64, fit ExpertSpillFit, blockTokens int, q kvbudget.Quant) (int, bool, error) {
	blocks, ok, err := c.PostSpillKVBlockCap(budgetBytes, fit, blockTokens, q)
	if err != nil || !ok {
		return blocks, false, err
	}
	return blocks, fit.LowerPagedKVCap(pool, blocks), nil
}
