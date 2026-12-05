package v41

import (
	"math"
	"testing"
)

func TestHotpathNext20V4FlashSparseAttnHeadOverflow(t *testing.T) {
	t.Run("finite_q_k_overflow_returns_error_not_nan", func(t *testing.T) {
		q := []float32{1e20, 1e20}
		keys := [][]float32{{1e20, 1e20}}
		got, err := v4FlashSparseAttnHead(q, keys, 0, 1)
		if err == nil {
			t.Fatalf("v4FlashSparseAttnHead() error = nil, got = %v, want error on float32 overflow", got)
		}
	})

	t.Run("non_finite_input_returns_error", func(t *testing.T) {
		if _, err := v4FlashSparseAttnHead([]float32{float32(math.NaN()), 1}, [][]float32{{1, 1}}, 0, 1); err == nil {
			t.Fatalf("expected error for NaN q")
		}
		if _, err := v4FlashSparseAttnHead([]float32{1, 1}, [][]float32{{float32(math.Inf(1)), 1}}, 0, 1); err == nil {
			t.Fatalf("expected error for Inf key")
		}
		if _, err := v4FlashSparseAttnHead([]float32{1, 1}, [][]float32{{1, 1}}, float32(math.NaN()), 1); err == nil {
			t.Fatalf("expected error for NaN sink")
		}
		if _, err := v4FlashSparseAttnHead([]float32{1, 1}, [][]float32{{1, 1}}, 0, float32(math.Inf(1))); err == nil {
			t.Fatalf("expected error for Inf scale")
		}
	})
}

func TestHotpathNext20V41MHCSplitOverflow(t *testing.T) {
	t.Run("finite_mixes_scale_overflow_comb_returns_error_not_nan", func(t *testing.T) {
		hc := 4
		n := (2 + hc) * hc
		mixes := make([]float32, n)
		base := make([]float32, n)
		mixes[2*hc] = 1e20
		scale := []float32{1, 1, 1e20}
		out, err := v41MHCSplit(mixes, scale, base, hc, 1, 1e-6)
		if err == nil {
			t.Fatalf("v41MHCSplit() error = nil, out.comb = %v, want error on float32 overflow", out.comb)
		}
	})

	t.Run("finite_mixes_scale_overflow_pre_post_returns_error", func(t *testing.T) {
		hc := 4
		n := (2 + hc) * hc
		mixes := make([]float32, n)
		base := make([]float32, n)
		mixes[0] = 1e20
		scale := []float32{1e20, 1, 1}
		if _, err := v41MHCSplit(mixes, scale, base, hc, 1, 1e-6); err == nil {
			t.Fatalf("expected error on pre overflow")
		}
		mixes[0] = 0
		mixes[hc] = 1e20
		scale = []float32{1, 1e20, 1}
		if _, err := v41MHCSplit(mixes, scale, base, hc, 1, 1e-6); err == nil {
			t.Fatalf("expected error on post overflow")
		}
	})
}
