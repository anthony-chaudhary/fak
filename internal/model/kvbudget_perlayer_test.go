package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
)

func gemma4WindowCadence(layers, window int) []int {
	w := make([]int, layers)
	for l := range w {
		if (l+1)%6 == 0 { // every sixth layer is global
			w[l] = -1
			continue
		}
		w[l] = window
	}
	return w
}

func gemma4ShapedConfig() Config {
	return Config{
		NumLayers:  30,
		NumKVHeads: 2,
		HeadDim:    512,
		Window:     gemma4WindowCadence(30, 1024),
	}
}

func TestKVCacheShapeCarriesPerLayerWindow(t *testing.T) {
	got := gemma4ShapedConfig().KVCacheShape()
	if got.PerLayer == nil {
		t.Fatalf("PerLayer = nil, want a profile: the per-layer window is not wired into KVCacheShape")
	}
	if n := len(got.PerLayer.Window); n != 30 {
		t.Fatalf("len(PerLayer.Window) = %d, want 30 (one entry per layer)", n)
	}
	if w := got.PerLayer.Window[0]; w != 1024 {
		t.Errorf("PerLayer.Window[0] = %d, want 1024 (sliding layer keeps its bound)", w)
	}
	if w := got.PerLayer.Window[5]; w > 0 {
		t.Errorf("PerLayer.Window[5] = %d, want a non-positive 'no window' entry (the -1 sentinel must not survive as a bound)", w)
	}
	const ctx = 16384
	if got.LayerTokens(5, ctx) != ctx {
		t.Errorf("LayerTokens(5, %d) = %d, want %d (global layer attends over the full context)", ctx, got.LayerTokens(5, ctx), ctx)
	}
	if got.LayerTokens(0, ctx) != 1024 {
		t.Errorf("LayerTokens(0, %d) = %d, want 1024 (local layer is window-bounded)", ctx, got.LayerTokens(0, ctx))
	}
	if got == (kvbudget.Shape{}) {
		t.Fatalf("Shape compared equal to its zero value")
	}
}

func TestKVCacheShapePerLayerHeadGeometry(t *testing.T) {
	cfg := gemma4ShapedConfig()
	cfg.HeadDimPerLayer = make([]int, cfg.NumLayers)
	for l := range cfg.HeadDimPerLayer {
		if (l+1)%6 == 0 {
			cfg.HeadDimPerLayer[l] = 512 // global
			continue
		}
		cfg.HeadDimPerLayer[l] = 256 // local
	}
	got := cfg.KVCacheShape()
	if got.PerLayer == nil {
		t.Fatalf("PerLayer = nil, want a profile")
	}
	if got.PerLayer.HeadDim[0] != 256 || got.PerLayer.HeadDim[5] != 512 {
		t.Errorf("PerLayer.HeadDim[0,5] = %d,%d, want 256,512", got.PerLayer.HeadDim[0], got.PerLayer.HeadDim[5])
	}
	if got.PerLayer.VHeadDim == nil {
		t.Fatalf("PerLayer.VHeadDim = nil for a square-headed config, want K's per-layer width mirrored")
	}
	if got.PerLayer.VHeadDim[0] != 256 || got.PerLayer.VHeadDim[5] != 512 {
		t.Errorf("PerLayer.VHeadDim[0,5] = %d,%d, want 256,512", got.PerLayer.VHeadDim[0], got.PerLayer.VHeadDim[5])
	}
	const ctx = 16384
	if e, want := got.KVElemsPerStream(ctx), 25*1024*2*(256+256)+5*ctx*2*(512+512); e != want {
		t.Errorf("KVElemsPerStream(%d) = %d, want %d", ctx, e, want)
	}
	if g, want := got.KVGiBPerStream(ctx, kvbudget.F16), 0.361328125; g != want {
		t.Errorf("KVGiBPerStream(%d, F16) = %v, want %v", ctx, g, want)
	}
	rect := cfg
	rect.VHeadDim = 64
	if p := rect.KVCacheShape().PerLayer; p == nil || p.VHeadDim != nil {
		t.Errorf("rectangular-head PerLayer.VHeadDim = %v, want nil (no per-layer V data to carry)", p)
	}
}

func TestKVCacheShapePerLayerShrinksPerStreamBudget(t *testing.T) {
	const ctx = 16384
	got := gemma4ShapedConfig().KVCacheShape()

	uniform := float64(ctx) * got.KVBytesPerToken(kvbudget.F16) / (1 << 30)
	if uniform != 1.875 {
		t.Fatalf("uniform GiB/stream = %v, want 1.875 (the pre-wiring figure)", uniform)
	}
	windowed := got.KVGiBPerStream(ctx, kvbudget.F16)
	if windowed >= uniform {
		t.Fatalf("KVGiBPerStream = %v, want STRICTLY smaller than the uniform %v: the per-layer window is not reaching the byte figure", windowed, uniform)
	}
	if want := 0.41015625; windowed != want {
		t.Errorf("KVGiBPerStream(%d, F16) = %v, want %v", ctx, windowed, want)
	}

	rawUniform := kvbudget.MaxStreams(kvbudget.FreeVRAMGiB, uniform)
	rawWindowed := got.FitRow(ctx, kvbudget.F16).MaxStreamsRaw
	if rawWindowed <= rawUniform {
		t.Fatalf("MaxStreamsRaw windowed=%d uniform=%d, want windowed strictly larger", rawWindowed, rawUniform)
	}
	if rawUniform != 109 || rawWindowed != 502 {
		t.Errorf("MaxStreamsRaw = %d -> %d, want 109 -> 502", rawUniform, rawWindowed)
	}
}

func TestKVCacheShapeNoPerLayerDataStaysNil(t *testing.T) {
	const ctx = 16384
	cases := []struct {
		name string
		cfg  Config
	}{
		{"llama-3-8b: no per-layer slices at all",
			Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128}},
		{"every layer global: the all-sentinel window declares no bound",
			Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128,
				Window: []int{-1, -1, -1, -1, -1, -1, -1, -1}}},
		{"per-layer slices that merely restate the scalars",
			Config{NumLayers: 4, NumKVHeads: 8, HeadDim: 128,
				HeadDimPerLayer:    []int{128, 128, 128, 128},
				NumKVHeadsPerLayer: []int{8, 8, 8, 8}}},
		{"MLA with no window (GLM-5.2 shape)",
			Config{NumLayers: 92, KVLoraRank: 512, QKRopeHeadDim: 64,
				IndexNHeads: 64, IndexHeadDim: 128}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.cfg.KVCacheShape()
			if got.PerLayer != nil {
				t.Fatalf("PerLayer = %+v, want nil (no per-layer refinement is declared)", got.PerLayer)
			}
			for _, q := range []kvbudget.Quant{kvbudget.F16, kvbudget.Q8_0, kvbudget.Q4} {
				want := float64(ctx) * got.KVBytesPerToken(q)
				if b := got.KVBytesPerStream(ctx, q); b != want {
					t.Errorf("KVBytesPerStream(%d, %+v) = %v, want the bit-identical %v", ctx, q, b, want)
				}
			}
		})
	}
}

func TestKVCacheShapeStaysComparable(t *testing.T) {
	a := gemma4ShapedConfig().KVCacheShape()
	b := gemma4ShapedConfig().KVCacheShape()
	if a == b {
		t.Errorf("two independently built Shapes compared ==; each carries its own profile pointer")
	}
	if a != a {
		t.Errorf("a Shape did not compare == to itself")
	}
	uniform := Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128}.KVCacheShape()
	if uniform != (Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128}.KVCacheShape()) {
		t.Errorf("two unrefined Shapes from the same header did not compare ==")
	}
}
