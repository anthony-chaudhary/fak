package model

import (
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// TestHostIQLayerSwiGLULimitMatchesClampedReference drives gate and up past
// swiglu_limit = 10 and checks the limited forward against a step reference that
// applies the device clamp (hostiq.SwiGLUClamped) before the q8c SwiGLU.
func TestHostIQLayerSwiGLULimitMatchesClampedReference(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	const dModel, ffn, tokens, k, nExp = 512, 256, 2, 2, 2
	const limit = float32(10)
	gate := make([]hostiq.Matrix, nExp)
	up := make([]hostiq.Matrix, nExp)
	down := make([]hostiq.Matrix, nExp)
	for e := 0; e < nExp; e++ {
		gate[e] = hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dModel)
		up[e] = hostiqRandMatrix(rng, hostiq.IQ2XXS, ffn, dModel)
		down[e] = hostiqRandMatrix(rng, hostiq.IQ2XXS, dModel, ffn)
	}
	x := make([]float32, tokens*dModel)
	for i := range x {
		x[i] = float32(rng.NormFloat64()) * 8
	}
	ids := make([]int32, tokens*k)
	weights := make([]float32, tokens*k)
	for i := range ids {
		ids[i] = int32(rng.Intn(nExp))
		weights[i] = float32(rng.Float64())
	}

	got := make([]float32, tokens*dModel)
	if err := hostiqLayerForwardLimitScratch(nil, limit, hostiq.NewPool(2), hostiq.ModeQ8K, gate, up, down, ids, weights, x, tokens, k, got); err != nil {
		t.Fatal(err)
	}
	unclamped := make([]float32, tokens*dModel)
	if err := hostiqLayerForward(hostiq.NewPool(2), hostiq.ModeQ8K, gate, up, down, ids, weights, x, tokens, k, unclamped); err != nil {
		t.Fatal(err)
	}

	// Step reference: the q8 contract of CONTRACT.md section 4 with the device clamp.
	nb := dModel / hostiq.BlockWeights
	xq, err := hostiq.QuantizeTokens(x, tokens, dModel)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, tokens*dModel)
	for tok := 0; tok < tokens; tok++ {
		row := want[tok*dModel : (tok+1)*dModel]
		for j := 0; j < k; j++ {
			pi := tok*k + j
			e := ids[pi]
			h1 := make([]float32, ffn)
			h2 := make([]float32, ffn)
			if err := hostiq.MulMatIDQ8(nil, gate, []int32{e}, xq[tok*nb:(tok+1)*nb], 1, 1, h1); err != nil {
				t.Fatal(err)
			}
			if err := hostiq.MulMatIDQ8(nil, up, []int32{e}, xq[tok*nb:(tok+1)*nb], 1, 1, h2); err != nil {
				t.Fatal(err)
			}
			a := make([]float32, ffn)
			for i := range a {
				a[i] = hostiq.SwiGLUClamped(h1[i], h2[i], limit)
			}
			aq, err := hostiq.QuantizeTokens(a, 1, ffn)
			if err != nil {
				t.Fatal(err)
			}
			r := make([]float32, dModel)
			if err := hostiq.MulMatIDQ8(nil, down, []int32{e}, aq, 1, 1, r); err != nil {
				t.Fatal(err)
			}
			for i := range row {
				row[i] += weights[pi] * r[i]
			}
		}
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("limited forward[%d]=%v want clamped reference %v", i, got[i], want[i])
		}
	}
	differs := false
	for i := range got {
		if got[i] != unclamped[i] {
			differs = true
			break
		}
	}
	if !differs {
		t.Fatal("swiglu_limit 10 left the output unchanged; the test inputs never exceed the clamp")
	}
}

// TestHostIQLayerSwiGLULimitZeroAndLargeAreNoClamp checks that limit 0 matches the
// unclamped forward and a limit above every activation does too.
func TestHostIQLayerSwiGLULimitZeroAndLargeAreNoClamp(t *testing.T) {
	rng := rand.New(rand.NewSource(12))
	const dModel, ffn, tokens, k, nExp = 512, 256, 2, 2, 2
	gate := []hostiq.Matrix{hostiqRandMatrix(rng, hostiq.IQ2XS, ffn, dModel), hostiqRandMatrix(rng, hostiq.IQ2XS, ffn, dModel)}
	up := []hostiq.Matrix{hostiqRandMatrix(rng, hostiq.IQ2XS, ffn, dModel), hostiqRandMatrix(rng, hostiq.IQ2XS, ffn, dModel)}
	down := []hostiq.Matrix{hostiqRandMatrix(rng, hostiq.IQ2XS, dModel, ffn), hostiqRandMatrix(rng, hostiq.IQ2XS, dModel, ffn)}
	x := make([]float32, tokens*dModel)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	ids := make([]int32, tokens*k)
	weights := make([]float32, tokens*k)
	for i := range ids {
		ids[i] = int32(rng.Intn(nExp))
		weights[i] = float32(rng.Float64())
	}
	base := make([]float32, tokens*dModel)
	if err := hostiqLayerForward(nil, hostiq.ModeQ8K, gate, up, down, ids, weights, x, tokens, k, base); err != nil {
		t.Fatal(err)
	}
	for _, limit := range []float32{0, 1e30} {
		got := make([]float32, tokens*dModel)
		if err := hostiqLayerForwardLimitScratch(nil, limit, nil, hostiq.ModeQ8K, gate, up, down, ids, weights, x, tokens, k, got); err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if got[i] != base[i] {
				t.Fatalf("limit %v out[%d]=%v want unclamped %v", limit, i, got[i], base[i])
			}
		}
	}
}
