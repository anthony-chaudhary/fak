//go:build arm64 && !(fakaccel && darwin && cgo)

package model

import (
	"math"
	"testing"
)

func TestQGemm8Tile478Gate(t *testing.T) {
	if !detectDotProd() {
		t.Skip("FEAT_DotProd (asimddp) not available — NEON tile inactive")
	}
	const cosFloor = 0.9999 // RECORDED argmax-exact + cosine floor (bit-identity makes it exact here)
	cases := []struct{ out, in, P int }{
		{4, 32, 4},     // exact tile, single block
		{8, 64, 8},     // 2×2 tiles
		{6, 576, 5},    // row + token remainder
		{13, 192, 7},   // odd rows and tokens
		{7, 64, 3},     // P < NR (all-remainder tokens)
		{1, 32, 1},     // degenerate 1×1
		{17, 256, 9},   // out%4 and P%4 both nonzero
		{64, 1536, 16}, // Qwen-ish projection, aligned tokens
		{66, 320, 11},  // both remainders at a larger row count
	}
	worstCos := 1.0
	argmaxMismatch := 0
	for _, c := range cases {
		w := mkVec(c.out*c.in, uint64(c.out*73+c.in*5+c.P*3+1))
		qt := quantizeQ8(w, c.out, c.in)
		X := mkVec(c.P*c.in, uint64(c.out*131+c.in*17+c.P*7+9))
		qp := quantizeBatchPanel(X, c.P, c.in)

		want := qGemm8scalar(qt, qp, 4)
		got := make([]float32, c.P*c.out)
		qGemm8TileInto(qt, qp, got)

		for k := range got {
			if math.Float32bits(got[k]) != math.Float32bits(want[k]) {
				t.Fatalf("out=%d in=%d P=%d idx=%d: tile %v (%08x) != scalar %v (%08x) — bit-identity broken",
					c.out, c.in, c.P, k, got[k], math.Float32bits(got[k]), want[k], math.Float32bits(want[k]))
			}
		}

		for tok := 0; tok < c.P; tok++ {
			g := got[tok*c.out : tok*c.out+c.out]
			r := want[tok*c.out : tok*c.out+c.out]
			if argmax(g) != argmax(r) {
				argmaxMismatch++
				t.Fatalf("out=%d in=%d P=%d token=%d: argmax tile=%d != scalar=%d — greedy token would differ",
					c.out, c.in, c.P, tok, argmax(g), argmax(r))
			}
			if cos := cosine(g, r); cos < worstCos {
				worstCos = cos
			}
		}
	}
	if worstCos < cosFloor {
		t.Fatalf("#478 tile gate: worst cosine %.8f < recorded floor %.4f", worstCos, cosFloor)
	}
	t.Logf("#478 tile gate: qGemm8TileInto bit-identical to qGemm8scalar across %d shapes; argmax-exact (mismatches=%d); min cosine RECORDED = %.8f (floor %.4f)",
		len(cases), argmaxMismatch, worstCos, cosFloor)
}
