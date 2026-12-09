package compute

import (
	"math"
	"math/rand"
	"testing"
)

func TestCascadeDecodeReferenceParity(t *testing.T) {
	cases := []struct {
		name    string
		head    int
		kvHeads int
		headDim int
		prefLen int
		sufLens []int
		seed    int64
	}{
		{"multi-lane GQA non-empty", 4, 2, 8, 5, []int{3, 0, 2}, 1},
		{"empty suffix", 4, 2, 8, 5, []int{0, 0, 0}, 2},
		{"empty prefix", 4, 2, 8, 0, []int{3, 2, 1}, 3},
		{"both empty", 4, 2, 8, 0, []int{0, 0, 0}, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.sufLens)
			head, kvHeads, headDim := tc.head, tc.kvHeads, tc.headDim
			scale := float32(1.0 / math.Sqrt(float64(headDim)))
			rng := rand.New(rand.NewSource(tc.seed))
			q := make([]float32, n*head*headDim)
			for i := range q {
				q[i] = float32(rng.NormFloat64())
			}
			prefK := make([]float32, tc.prefLen*kvHeads*headDim)
			prefV := make([]float32, tc.prefLen*kvHeads*headDim)
			for i := range prefK {
				prefK[i] = float32(rng.NormFloat64())
				prefV[i] = float32(rng.NormFloat64())
			}
			sufK := make([][]float32, n)
			sufV := make([][]float32, n)
			for lane := 0; lane < n; lane++ {
				sufK[lane] = make([]float32, tc.sufLens[lane]*kvHeads*headDim)
				sufV[lane] = make([]float32, tc.sufLens[lane]*kvHeads*headDim)
				for i := range sufK[lane] {
					sufK[lane][i] = float32(rng.NormFloat64())
					sufV[lane][i] = float32(rng.NormFloat64())
				}
			}
			out, lse := cascadeDecodeReference(q, prefK, prefV, tc.prefLen, sufK, sufV, tc.sufLens, head, kvHeads, headDim, scale)
			monoOut, monoLSE := monolithicDecodeAttentionReference(q, prefK, prefV, tc.prefLen, sufK, sufV, tc.sufLens, head, kvHeads, headDim, scale)
			for i := range out {
				if math.IsNaN(float64(out[i])) || math.IsInf(float64(out[i]), 0) {
					t.Errorf("out[%d] not finite: %v", i, out[i])
				}
				if math.Abs(float64(out[i]-monoOut[i])) > 1e-5 {
					t.Errorf("out[%d] = %v, want %v", i, out[i], monoOut[i])
				}
			}
			for i := range lse {
				if math.IsNaN(float64(lse[i])) || math.IsInf(float64(lse[i]), 1) {
					t.Errorf("lse[%d] not finite: %v", i, lse[i])
				}
				if math.IsInf(float64(monoLSE[i]), -1) {
					if !math.IsInf(float64(lse[i]), -1) {
						t.Errorf("lse[%d] = %v, want -Inf", i, lse[i])
					}
					continue
				}
				want := monoLSE[i] * float32(math.Log2E)
				if math.Abs(float64(lse[i]-want)) > 1e-5 {
					t.Errorf("lse[%d] = %v, want %v", i, lse[i], want)
				}
			}
		})
	}
}

func TestLSEMergeEdgeCases(t *testing.T) {
	t.Run("two-way all -Inf", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: float32(math.Inf(-1))}
		b := lseStateBase2{Out: []float32{4, 5, 6}, LSE: float32(math.Inf(-1))}
		merged := mergeTwoLSEStatesBase2(a, b)
		if !math.IsInf(float64(merged.LSE), -1) {
			t.Errorf("LSE = %v, want -Inf", merged.LSE)
		}
		if len(merged.Out) != 3 {
			t.Fatalf("Out len = %d, want 3", len(merged.Out))
		}
		for i, v := range merged.Out {
			if v != 0 {
				t.Errorf("Out[%d] = %v, want 0", i, v)
			}
		}
	})
	t.Run("two-way left -Inf", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: float32(math.Inf(-1))}
		b := lseStateBase2{Out: []float32{4, 5, 6}, LSE: 3.5}
		merged := mergeTwoLSEStatesBase2(a, b)
		if merged.LSE != 3.5 {
			t.Errorf("LSE = %v, want 3.5", merged.LSE)
		}
		for i, v := range merged.Out {
			if v != b.Out[i] {
				t.Errorf("Out[%d] = %v, want %v", i, v, b.Out[i])
			}
		}
	})
	t.Run("two-way right -Inf", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: 2.5}
		b := lseStateBase2{Out: []float32{4, 5, 6}, LSE: float32(math.Inf(-1))}
		merged := mergeTwoLSEStatesBase2(a, b)
		if merged.LSE != 2.5 {
			t.Errorf("LSE = %v, want 2.5", merged.LSE)
		}
		for i, v := range merged.Out {
			if v != a.Out[i] {
				t.Errorf("Out[%d] = %v, want %v", i, v, a.Out[i])
			}
		}
	})
	t.Run("two-way large spread", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: 1000}
		b := lseStateBase2{Out: []float32{4, 5, 6}, LSE: -1000}
		merged := mergeTwoLSEStatesBase2(a, b)
		if math.IsNaN(float64(merged.LSE)) || math.IsInf(float64(merged.LSE), 0) {
			t.Errorf("LSE not finite: %v", merged.LSE)
		}
		if merged.LSE != 1000 {
			t.Errorf("LSE = %v, want 1000", merged.LSE)
		}
		for i, v := range merged.Out {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Errorf("Out[%d] not finite: %v", i, v)
			}
			if v != a.Out[i] {
				t.Errorf("Out[%d] = %v, want %v", i, v, a.Out[i])
			}
		}
	})
	t.Run("n-way 0 partials", func(t *testing.T) {
		merged := mergeNWayLSEStatesBase2(nil)
		if !math.IsInf(float64(merged.LSE), -1) {
			t.Errorf("LSE = %v, want -Inf", merged.LSE)
		}
		if len(merged.Out) != 0 {
			t.Errorf("Out len = %d, want 0", len(merged.Out))
		}
	})
	t.Run("n-way 1 partial", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: 2.5}
		merged := mergeNWayLSEStatesBase2([]lseStateBase2{a})
		if merged.LSE != 2.5 {
			t.Errorf("LSE = %v, want 2.5", merged.LSE)
		}
		for i, v := range merged.Out {
			if v != a.Out[i] {
				t.Errorf("Out[%d] = %v, want %v", i, v, a.Out[i])
			}
		}
	})
	t.Run("n-way all -Inf", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: float32(math.Inf(-1))}
		b := lseStateBase2{Out: []float32{4, 5, 6}, LSE: float32(math.Inf(-1))}
		merged := mergeNWayLSEStatesBase2([]lseStateBase2{a, b})
		if !math.IsInf(float64(merged.LSE), -1) {
			t.Errorf("LSE = %v, want -Inf", merged.LSE)
		}
		if len(merged.Out) != 3 {
			t.Fatalf("Out len = %d, want 3", len(merged.Out))
		}
		for i, v := range merged.Out {
			if v != 0 {
				t.Errorf("Out[%d] = %v, want 0", i, v)
			}
		}
	})
	t.Run("n-way large spread", func(t *testing.T) {
		a := lseStateBase2{Out: []float32{1, 2, 3}, LSE: 1000}
		b := lseStateBase2{Out: []float32{4, 5, 6}, LSE: -1000}
		merged := mergeNWayLSEStatesBase2([]lseStateBase2{a, b})
		if math.IsNaN(float64(merged.LSE)) || math.IsInf(float64(merged.LSE), 0) {
			t.Errorf("LSE not finite: %v", merged.LSE)
		}
		if merged.LSE != 1000 {
			t.Errorf("LSE = %v, want 1000", merged.LSE)
		}
		for i, v := range merged.Out {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Errorf("Out[%d] not finite: %v", i, v)
			}
			if v != a.Out[i] {
				t.Errorf("Out[%d] = %v, want %v", i, v, a.Out[i])
			}
		}
	})
}
