package main

import (
	"testing"

	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// TestServeQwen35SplitAlignGPULayers proves the automatic device band rounds down to a whole
// number of 4-layer groups only for a qwen35-hybrid model with the switch on.
func TestServeQwen35SplitAlignGPULayers(t *testing.T) {
	qwen35 := fakmodel.Config{NumLayers: 64, LayerTypes: []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"}}
	dense := fakmodel.Config{NumLayers: 64}

	cases := []struct {
		name string
		n    int
		cfg  fakmodel.Config
		on   bool
		want int
	}{
		{"on qwen35 rounds 38 to 36", 38, qwen35, true, 36},
		{"on qwen35 aligned stays", 36, qwen35, true, 36},
		{"on qwen35 under one group kept for typed decline", 3, qwen35, true, 3},
		{"off qwen35 unchanged", 38, qwen35, false, 38},
		{"on non-qwen35 unchanged", 38, dense, true, 38},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := serveQwen35SplitAlignGPULayers(tc.n, tc.cfg, tc.on); got != tc.want {
				t.Fatalf("serveQwen35SplitAlignGPULayers(%d, on=%v) = %d, want %d", tc.n, tc.on, got, tc.want)
			}
		})
	}
}
