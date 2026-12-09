package model

import (
	"context"
	"errors"
	"testing"
)

// fak-test:runtime fast est=1s lane=default
func TestPrefillNoLogitsContextCancelsMidLoop(t *testing.T) {
	for _, quant := range []bool{false, true} {
		name := "f32"
		if quant {
			name = "quant"
		}
		t.Run(name, func(t *testing.T) {
			cfg := Config{
				VocabSize:             64,
				HiddenSize:            32,
				IntermediateSize:      64,
				NumLayers:             1,
				NumHeads:              2,
				NumKVHeads:            2,
				HeadDim:               16,
				MaxPositionEmbeddings: 64,
				BlockTopology:         PreNorm,
				DenseMLP:              true,
				EnableResidualHook:    true,
			}
			m := NewSynthetic(cfg)

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			steps := 0
			m.SetResidualHook(func(layer int, _ []float32) {
				if layer == 0 {
					steps++
					if steps == 2 {
						cancel()
					}
				}
			})

			s := m.NewSession()
			s.Quant = quant

			ids := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
			err := s.PrefillNoLogitsContext(ctx, ids)
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("PrefillNoLogitsContext err = %v, want context.Canceled", err)
			}
			if steps != 2 {
				t.Fatalf("prefill processed %d tokens after cancel at token 2, want 2", steps)
			}
			if got := s.Cache.Len(); got != 2 {
				t.Fatalf("Cache.Len() = %d after mid-prefill cancel, want 2", got)
			}
		})
	}
}
