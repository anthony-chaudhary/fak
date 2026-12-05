package model

import (
	"reflect"
	"testing"
)

func TestPrefillQ4KLazyQ8Panel(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := Config{
		HiddenSize: 256, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 64,
		IntermediateSize: 512, VocabSize: 64, RMSNormEps: 1e-6, AttnSoftcap: 50.0, RopeTheta: 10000.0,
	}
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	all := []string{"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
		"self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}
	outOf := map[string]int{
		"self_attn.q_proj.weight": cfg.NumHeads * cfg.HeadDim,
		"self_attn.k_proj.weight": cfg.NumKVHeads * cfg.HeadDim,
		"self_attn.v_proj.weight": cfg.NumKVHeads * cfg.HeadDim,
		"self_attn.o_proj.weight": H, "mlp.gate_proj.weight": I, "mlp.up_proj.weight": I,
		"mlp.down_proj.weight": H,
	}
	cases := []struct {
		name string
		q8   func(l int, proj string) bool
		want []int
	}{
		{"all-q4k-resident", func(int, string) bool { return false }, nil},
		{"qk-q8-minority", func(_ int, p string) bool {
			return p == "self_attn.q_proj.weight" || p == "self_attn.k_proj.weight"
		}, []int{H, H}}, // one shared q/k panel per layer, NOT one per projection
		{"qk-plus-layer0-down-q8", func(l int, p string) bool {
			return p == "self_attn.q_proj.weight" || p == "self_attn.k_proj.weight" ||
				(l == 0 && p == "mlp.down_proj.weight")
		}, []int{H, I, H}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := NewSynthetic(cfg)
			var projs [][2]any
			for l := 0; l < cfg.NumLayers; l++ {
				for _, p := range all {
					if !tc.q8(l, p) {
						projs = append(projs, [2]any{layerPrefix(l) + p, outOf[p]})
					}
				}
			}
			fillQ4KW(t, m, projs, 13694)
			var got []int
			q8PanelBuildHook = func(P, width int) { got = append(got, width) }
			defer func() { q8PanelBuildHook = nil }()
			s := m.NewSession()
			defer s.Close()
			s.Q4K = true
			if s.MetalQ4K {
				t.Fatal("requires native CPU dispatch")
			}
			ids := []int{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33}
			s.prefillBatchedQ4K(ids)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("panel widths built = %v (%d builds), want %v", got, len(got), tc.want)
			}
		})
	}
}
