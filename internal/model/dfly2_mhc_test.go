// SPDX-License-Identifier: Apache-2.0

package model

import (
	"math"
	"testing"
)

func TestDFly2MHC(t *testing.T) {
	const rows = 2
	const hidden = 8
	const hc = 4
	mixDim := (2 + hc) * hc

	w := DFly2MHCWeights{
		HCMult:        hc,
		SinkhornIters: 20,
		HCEps:         1e-6,
		NormEps:       1e-6,
		Fn:            make([]float32, mixDim*hc*hidden),
		Scale:         []float32{0.1, 0.2, 0.3},
		Base:          make([]float32, mixDim),
	}
	for i := range w.Fn {
		w.Fn[i] = float32(math.Sin(float64(i)*0.19)) * 0.1
	}
	for i := range w.Base {
		w.Base[i] = float32(i%5-2) * 0.05
	}

	h := make([]float32, rows*hc*hidden)
	for i := range h {
		h[i] = float32(math.Cos(float64(i)*0.23)) * 0.5
	}

	mixes, err := DFly2MHCMixes(h, rows, hidden, w)
	if err != nil {
		t.Fatalf("DFly2MHCMixes: %v", err)
	}
	if len(mixes) != rows {
		t.Fatalf("len(mixes)=%d, want %d", len(mixes), rows)
	}

	// Verify Sinkhorn doubly-stochastic row and column sums on comb.
	for r, m := range mixes {
		if len(m.Pre) != hc || len(m.Post) != hc || len(m.Comb) != hc*hc {
			t.Fatalf("row %d: unexpected mix lengths", r)
		}
		for i := 0; i < hc; i++ {
			var rowSum, colSum float32
			for j := 0; j < hc; j++ {
				rowSum += m.Comb[i*hc+j]
				colSum += m.Comb[j*hc+i]
			}
			if math.Abs(float64(rowSum-1.0)) > 1e-3 {
				t.Fatalf("row %d comb row %d sum=%g, want ~1.0", r, i, rowSum)
			}
			if math.Abs(float64(colSum-1.0)) > 1e-3 {
				t.Fatalf("row %d comb col %d sum=%g, want ~1.0", r, i, colSum)
			}
		}
	}

	out, err := DFly2MHCStep(h, rows, hidden, w, func(collapsed []float32) ([]float32, error) {
		if len(collapsed) != rows*hidden {
			t.Fatalf("collapsed len=%d, want %d", len(collapsed), rows*hidden)
		}
		delta := make([]float32, len(collapsed))
		for i, v := range collapsed {
			delta[i] = v * 0.25
		}
		return delta, nil
	})
	if err != nil {
		t.Fatalf("DFly2MHCStep: %v", err)
	}
	if len(out) != rows*hc*hidden {
		t.Fatalf("out len=%d, want %d", len(out), rows*hc*hidden)
	}
	for i, v := range out {
		if !finite32(v) {
			t.Fatalf("non-finite mHC output at %d", i)
		}
	}

	// Error guard: invalid hc_mult != 4.
	badW := w
	badW.HCMult = 2
	if _, err := DFly2MHCMixes(h, rows, hidden, badW); err == nil {
		t.Fatal("expected error for hc_mult=2")
	}
}
