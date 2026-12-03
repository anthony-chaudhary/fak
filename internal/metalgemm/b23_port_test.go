package metalgemm

import (
	"errors"
	"math"
	"testing"
)

func TestB23FoldSignsIntoNormGainExact(t *testing.T) {
	spec := SignFoldSpec{
		LayerName: "blk.0.attn_norm",
		Width:     4,
		Consumers: []SignFoldConsumer{
			{Name: "wq", Width: 4, Rotated: true},
			{Name: "wk", Width: 4, Rotated: true},
			{Name: "wv", Width: 4, Rotated: true},
		},
	}
	gain := []float32{1.25, 0.75, 1.5, 0.5}
	signs := []float32{1, -1, -1, 1}

	folded, receipt, err := FoldSignsIntoNormGain(spec, gain, signs)
	if err != nil {
		t.Fatalf("FoldSignsIntoNormGain failed: %v", err)
	}
	if !receipt.Folded || receipt.EliminatedSignPasses != 3 {
		t.Fatalf("unexpected receipt: %+v", receipt)
	}

	// Verify exact equivalence: RMSNorm(x, folded, eps) == RMSNorm(x, gain, eps) * signs
	x := []float32{0.5, -1.2, 2.0, 0.3}
	eps := 1e-6
	var sumSq float64
	for _, v := range x {
		sumSq += float64(v) * float64(v)
	}
	invRMS := float32(1.0 / math.Sqrt(sumSq/float64(len(x))+eps))
	for i := range x {
		got := x[i] * invRMS * folded[i]
		want := (x[i] * invRMS * gain[i]) * signs[i]
		if got != want {
			t.Fatalf("idx %d: got %v want %v", i, got, want)
		}
	}
}

func TestB23FoldSignsRefusesKeepNormedAndUnrotatedConsumers(t *testing.T) {
	gain := []float32{1, 1, 1, 1}
	signs := []float32{1, -1, 1, -1}

	cases := []struct {
		name      string
		consumers []SignFoldConsumer
	}{
		{
			name: "gdn_keep_normed",
			consumers: []SignFoldConsumer{
				{Name: "qkvz", Width: 4, Rotated: true, KeepNormed: true},
			},
		},
		{
			name: "mixed_unrotated",
			consumers: []SignFoldConsumer{
				{Name: "wq", Width: 4, Rotated: true},
				{Name: "aux_head", Width: 4, Rotated: false},
			},
		},
		{
			name: "width_mismatch",
			consumers: []SignFoldConsumer{
				{Name: "wq", Width: 8, Rotated: true},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out, receipt, err := FoldSignsIntoNormGain(SignFoldSpec{
				LayerName: tc.name,
				Width:     4,
				Consumers: tc.consumers,
			}, gain, signs)
			if !errors.Is(err, ErrSignFoldUnsafe) {
				t.Fatalf("expected ErrSignFoldUnsafe, got %v", err)
			}
			if receipt.Folded || receipt.RefusalReason == "" {
				t.Fatalf("expected refused receipt, got %+v", receipt)
			}
			for i := range gain {
				if out[i] != gain[i] {
					t.Fatalf("expected unmutated gain on refusal at %d: got %v want %v", i, out[i], gain[i])
				}
			}
		})
	}
}
