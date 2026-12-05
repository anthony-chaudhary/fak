package model

import "fmt"

// loadOptions is the resolved option set the lean loaders consult.
type loadOptions struct {
	window layerWindow
}

type layerWindow struct {
	lo      int
	hi      int
	hiUnset bool
}

func defaultLoadOptions() loadOptions {
	return loadOptions{window: layerWindow{lo: 0, hi: 0, hiUnset: true}}
}

func (w layerWindow) keepsLayer(n int) bool {
	if n < 0 {
		return true
	}
	if n < w.lo {
		return false
	}
	if w.hiUnset {
		return true
	}
	return n < w.hi
}

// LoadOption configures a lean quant load. The zero set keeps all layers.
type LoadOption func(*loadOptions)

func WithLayerWindow(lo, hi int) LoadOption {
	return func(o *loadOptions) {
		o.window = layerWindow{lo: lo, hi: hi, hiUnset: false}
	}
}

func resolveLoadOptions(opts []LoadOption) loadOptions {
	o := defaultLoadOptions()
	for _, opt := range opts {
		if opt != nil {
			opt(&o)
		}
	}
	return o
}

func tensorLayerForWindow(name string) int {
	if layer, _, ok := parseLayerTensorSuffix(name); ok {
		return layer
	}
	return -1
}

func (m *Model) embedBand(ids []int) [][]float32 {
	cfg := m.Cfg
	H := cfg.HiddenSize
	embed := m.embedRows()
	x := make([][]float32, len(ids))
	for t, id := range ids {
		x[t] = append([]float32(nil), embed[id*H:(id+1)*H]...)
		scaleEmbedInPlace(x[t], cfg)
	}
	return x
}

func (m *Model) ForwardBand(x [][]float32, lo, hi int, isLast bool) ([][]float32, [][]float32, error) {
	cfg := m.Cfg
	if lo < 0 || hi <= lo || hi > cfg.NumLayers {
		return nil, nil, fmt.Errorf("model: ForwardBand range [%d,%d) invalid for %d layers", lo, hi, cfg.NumLayers)
	}
	if cfg.isGLMMoeDsa() && !glmDsaBandStartOK(cfg, lo) {
		return nil, nil, fmt.Errorf("model: ForwardBand cannot start at GLM IndexShare shared layer %d (band must begin on a full- or dense-indexer layer)", lo)
	}
	var glmDsaSharedTopK [][]int
	for l := lo; l < hi; l++ {
		rp := newRopeForLayer(cfg, l, len(x))
		if cfg.isGLMMoeDsa() {
			m.layerGLMDsa(l, x, rp, &glmDsaSharedTopK)
		} else {
			m.layer(l, x, rp)
		}
	}
	if !isLast {
		return x, nil, nil
	}
	mat := residentKernel{m}
	H := cfg.HiddenSize
	logits := make([][]float32, len(x))
	for t := 0; t < len(x); t++ {
		xf := m.finalNorm(x[t])
		row := mat.mul(m.headName(), mat.prep(xf), cfg.VocabSize, H)
		logitScaleInPlace(row, cfg)
		logits[t] = row
	}
	return x, logits, nil
}
