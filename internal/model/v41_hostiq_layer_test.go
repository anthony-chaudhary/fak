package model

import (
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// hostiqRandMatrix returns a Rows x Cols matrix of random super-block bytes. Random
// scales are pinned finite; the comparison below is bitwise.
func hostiqRandMatrix(rng *rand.Rand, f hostiq.Format, rows, cols int) hostiq.Matrix {
	bb := f.BlockBytes()
	raw := make([]byte, rows*(cols/hostiq.BlockWeights)*bb)
	rng.Read(raw)
	// Pin the super-block scale to f16 1.0 so most outputs are finite and the bitwise
	// comparison exercises real arithmetic. IQ2 scale: bytes 0-1. IQ1_M scale: the top
	// nibbles of scale words 0..3 (bytes 48+2k+1) spell 0x3C00.
	for b := 0; b+bb <= len(raw); b += bb {
		switch f {
		case hostiq.IQ2XXS, hostiq.IQ2XS:
			raw[b], raw[b+1] = 0x00, 0x3C
		case hostiq.IQ1M:
			for k, nib := range []byte{0x0, 0x0, 0xC, 0x3} {
				i := b + 48 + 2*k + 1
				raw[i] = raw[i]&0x0f | nib<<4
			}
		}
	}
	return hostiq.Matrix{Format: f, Rows: rows, Cols: cols, Raw: raw}
}

// TestHostIQLayerForwardMatchesStepReference checks hostiqLayerForward against the
// step-by-step contract in CONTRACT.md section 4, built from the exported reference
// row dot. Bit-identical, for every format and a mixed-format expert set.
func TestHostIQLayerForwardMatchesStepReference(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const dModel, ffn, tokens, k, nExp = 512, 256, 3, 2, 3
	formats := []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M}
	gate := make([]hostiq.Matrix, nExp)
	up := make([]hostiq.Matrix, nExp)
	down := make([]hostiq.Matrix, nExp)
	for e := 0; e < nExp; e++ {
		f := formats[e]
		gate[e] = hostiqRandMatrix(rng, f, ffn, dModel)
		up[e] = hostiqRandMatrix(rng, f, ffn, dModel)
		down[e] = hostiqRandMatrix(rng, f, dModel, ffn)
	}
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

	for _, mode := range []hostiq.Mode{hostiq.ModeQ8K, hostiq.ModeExact} {
		got := make([]float32, tokens*dModel)
		if err := hostiqLayerForward(hostiq.NewPool(3), mode, gate, up, down, ids, weights, x, tokens, k, got); err != nil {
			t.Fatal(err)
		}
		if mode != hostiq.ModeQ8K {
			continue // the step reference below is the q8 contract only
		}
		want := make([]float32, tokens*dModel)
		xq := make([]hostiq.Q8KBlock, dModel/hostiq.BlockWeights)
		aq := make([]hostiq.Q8KBlock, ffn/hostiq.BlockWeights)
		for tk := 0; tk < tokens; tk++ {
			if err := hostiq.QuantizeQ8K(xq, x[tk*dModel:(tk+1)*dModel]); err != nil {
				t.Fatal(err)
			}
			for j := 0; j < k; j++ {
				pi := tk*k + j
				e := ids[pi]
				h1 := make([]float32, ffn)
				h2 := make([]float32, ffn)
				rbG := gate[e].RowBytes()
				rbU := up[e].RowBytes()
				for i := 0; i < ffn; i++ {
					h1[i] = hostiq.RefQ8KRow(gate[e].Format, gate[e].Raw[i*rbG:(i+1)*rbG], xq)
					h2[i] = hostiq.RefQ8KRow(up[e].Format, up[e].Raw[i*rbU:(i+1)*rbU], xq)
				}
				a := make([]float32, ffn)
				for i := range a {
					a[i] = silu(h1[i]) * h2[i]
				}
				if err := hostiq.QuantizeQ8K(aq, a); err != nil {
					t.Fatal(err)
				}
				rbD := down[e].RowBytes()
				for i := 0; i < dModel; i++ {
					r := hostiq.RefQ8KRow(down[e].Format, down[e].Raw[i*rbD:(i+1)*rbD], aq)
					want[tk*dModel+i] += float32(weights[pi] * r)
				}
			}
		}
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("q8 layer out[%d]=%v want %v", i, got[i], want[i])
			}
		}
	}
}

// TestHostIQLayerForwardRejectsBadShapes covers the argument checks.
func TestHostIQLayerForwardRejectsBadShapes(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	gate := []hostiq.Matrix{hostiqRandMatrix(rng, hostiq.IQ2XS, 256, 512)}
	down := []hostiq.Matrix{hostiqRandMatrix(rng, hostiq.IQ2XS, 512, 256)}
	x := make([]float32, 512)
	out := make([]float32, 512)
	ids := []int32{0}
	w := []float32{1}
	if err := hostiqLayerForward(nil, hostiq.ModeQ8K, gate, nil, down, ids, w, x, 1, 1, out); err == nil {
		t.Fatal("want error for mismatched up list")
	}
	if err := hostiqLayerForward(nil, hostiq.ModeQ8K, gate, gate, down, ids, []float32{1, 2}, x, 1, 1, out); err == nil {
		t.Fatal("want error for weights length")
	}
}

// TestHostIQLayerForwardScratchReuse pins that a reused scratch gives the same bits
// as a fresh call, for both modes, across two different activations.
func TestHostIQLayerForwardScratchReuse(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	const dModel, ffn, tokens, k, nExp = 512, 256, 2, 2, 2
	formats := []hostiq.Format{hostiq.IQ2XS, hostiq.IQ1M}
	gate := make([]hostiq.Matrix, nExp)
	up := make([]hostiq.Matrix, nExp)
	down := make([]hostiq.Matrix, nExp)
	for e := 0; e < nExp; e++ {
		gate[e] = hostiqRandMatrix(rng, formats[e], ffn, dModel)
		up[e] = hostiqRandMatrix(rng, formats[e], ffn, dModel)
		down[e] = hostiqRandMatrix(rng, formats[e], dModel, ffn)
	}
	ids := []int32{0, 1, 1, 0}
	weights := []float32{0.25, 0.75, 0.5, 0.5}
	var s hostiqLayerScratch
	for _, mode := range []hostiq.Mode{hostiq.ModeQ8K, hostiq.ModeExact} {
		for round := 0; round < 2; round++ {
			x := make([]float32, tokens*dModel)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			want := make([]float32, len(x))
			got := make([]float32, len(x))
			if err := hostiqLayerForward(nil, mode, gate, up, down, ids, weights, x, tokens, k, want); err != nil {
				t.Fatal(err)
			}
			if err := hostiqLayerForwardScratch(&s, nil, mode, gate, up, down, ids, weights, x, tokens, k, got); err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("mode %d round %d: out[%d]=%v want %v", mode, round, i, got[i], want[i])
				}
			}
		}
	}
}
