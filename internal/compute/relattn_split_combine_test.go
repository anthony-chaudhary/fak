package compute

import (
	"math"
	"testing"
)

func TestRelAttnLastSplitCombineMatchesReference(t *testing.T) {
	cases := []struct {
		name      string
		cfg       RelAttnSplitConfig
		metaPos   int
		wantSplit int
	}{
		{
			name: "single_split_short",
			cfg: RelAttnSplitConfig{
				Heads: 4, KVHeads: 2, HeadDim: 8, RelLen: 4,
				Extent: 16, Window: 0, Cap: 32, NumSplits: 1, Scale: 0.35,
			},
			metaPos:   10,
			wantSplit: 1,
		},
		{
			name: "multi_split_gqa_causal",
			cfg: RelAttnSplitConfig{
				Heads: 6, KVHeads: 2, HeadDim: 16, RelLen: 4,
				Extent: 32, Window: 0, Cap: 64, NumSplits: 4, Scale: 0.25,
			},
			metaPos:   45,
			wantSplit: 4,
		},
		{
			name: "ring_wrap_sliding_window",
			cfg: RelAttnSplitConfig{
				Heads: 4, KVHeads: 1, HeadDim: 8, RelLen: 4,
				Extent: 20, Window: 16, Cap: 24, NumSplits: 5, Scale: 0.35,
			},
			metaPos:   40,
			wantSplit: 5,
		},
		{
			name: "splits_clamped_to_keys",
			cfg: RelAttnSplitConfig{
				Heads: 2, KVHeads: 2, HeadDim: 8, RelLen: 2,
				Extent: 8, Window: 0, Cap: 16, NumSplits: 16, Scale: 0.5,
			},
			metaPos:   3,
			wantSplit: 4,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := tc.cfg
			q := makeTestFloats(c.Heads*c.HeadDim, 1.0)
			r := makeTestFloats(c.Heads*c.RelLen, 0.5)
			sinks := makeTestFloats(c.Heads, 0.1)
			relBias := makeTestFloats(c.Extent*c.RelLen, 0.2)
			kCache := makeTestFloats(c.Cap*c.KVHeads*c.HeadDim, 0.3)
			vCache := makeTestFloats(c.Cap*c.KVHeads*c.HeadDim, 0.7)

			ref, err := RelAttnReference(q, r, sinks, relBias, kCache, vCache, tc.metaPos, c)
			if err != nil {
				t.Fatalf("RelAttnReference error: %v", err)
			}
			got, plan, err := DispatchRelAttnSinglePass(q, r, sinks, relBias, kCache, vCache, tc.metaPos, c)
			if err != nil {
				t.Fatalf("DispatchRelAttnSinglePass error: %v", err)
			}
			if plan.Launches != 1 {
				t.Fatalf("Launches = %d, want 1", plan.Launches)
			}
			if plan.EffectiveSplits != tc.wantSplit {
				t.Fatalf("EffectiveSplits = %d, want %d", plan.EffectiveSplits, tc.wantSplit)
			}
			if tc.wantSplit > 1 && !plan.UsedLastBlockCombine {
				t.Fatalf("UsedLastBlockCombine = false, want true for EffectiveSplits=%d", tc.wantSplit)
			}
			if len(got) != len(ref) {
				t.Fatalf("len(got)=%d != len(ref)=%d", len(got), len(ref))
			}
			for i := range ref {
				if diff := math.Abs(float64(got[i] - ref[i])); diff > 1e-5 {
					t.Fatalf("idx %d: got=%v ref=%v diff=%v", i, got[i], ref[i], diff)
				}
			}
		})
	}
}

func TestRelAttnLastSplitCombineValidation(t *testing.T) {
	bad := RelAttnSplitConfig{Heads: 5, KVHeads: 2, HeadDim: 8, RelLen: 2, Cap: 16, NumSplits: 2}
	if _, _, err := DispatchRelAttnSinglePass(nil, nil, nil, nil, nil, nil, 0, bad); err == nil {
		t.Fatal("expected error for non-divisible heads/kvHeads")
	}
	badSplits := RelAttnSplitConfig{Heads: 2, KVHeads: 2, HeadDim: 8, RelLen: 2, Cap: 16, NumSplits: 0}
	if _, _, err := DispatchRelAttnSinglePass(nil, nil, nil, nil, nil, nil, 0, badSplits); err == nil {
		t.Fatal("expected error for zero NumSplits")
	}
}

func makeTestFloats(n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = scale * float32(math.Sin(float64(i)*0.37+0.11))
	}
	return out
}
