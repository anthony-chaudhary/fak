package hostiq_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// TestMulMatIDQ8PreQuantizedMatchesMulMatID pins the quantize-once path: a grouped
// product on activations quantized by QuantizeTokens must match MulMatID in ModeQ8K
// bit for bit, for every format and a down-projection shape.
func TestMulMatIDQ8PreQuantizedMatchesMulMatID(t *testing.T) {
	shapes := []struct{ rows, cols int }{{96, 512}, {512, 256}}
	for _, sh := range shapes {
		for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M} {
			rng := rand.New(rand.NewSource(int64(f) + int64(sh.rows)))
			mats := make([]hostiq.Matrix, 3)
			for e := range mats {
				raw := finiteRaw(rng, f, sh.rows*sh.cols/hostiq.BlockWeights)
				mats[e] = hostiq.Matrix{Format: f, Rows: sh.rows, Cols: sh.cols, Raw: raw}
			}
			const tokens, k = 4, 2
			x := make([]float32, tokens*sh.cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			ids := make([]int32, tokens*k)
			for i := range ids {
				ids[i] = int32(rng.Intn(len(mats)))
			}
			want := make([]float32, tokens*k*sh.rows)
			if err := hostiq.MulMatID(nil, hostiq.ModeQ8K, mats, ids, x, tokens, k, want); err != nil {
				t.Fatal(err)
			}
			q, err := hostiq.QuantizeTokens(x, tokens, sh.cols)
			if err != nil {
				t.Fatal(err)
			}
			got := make([]float32, len(want))
			if err := hostiq.MulMatIDQ8(nil, mats, ids, q, tokens, k, got); err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("%s %dx%d: y[%d]=%v want %v", f, sh.rows, sh.cols, i, got[i], want[i])
				}
			}
		}
	}
}

// TestMulMatIDQ8RejectsBadBlocks checks the block count and id guards.
func TestMulMatIDQ8RejectsBadBlocks(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	m := hostiq.Matrix{Format: hostiq.IQ2XS, Rows: 8, Cols: 256, Raw: finiteRaw(rng, hostiq.IQ2XS, 8)}
	y := make([]float32, 8)
	if err := hostiq.MulMatIDQ8(nil, []hostiq.Matrix{m}, []int32{0}, make([]hostiq.Q8KBlock, 2), 1, 1, y); err == nil {
		t.Fatal("want error for wrong q block count")
	}
	if err := hostiq.MulMatIDQ8(nil, []hostiq.Matrix{m}, []int32{3}, make([]hostiq.Q8KBlock, 1), 1, 1, y); err == nil {
		t.Fatal("want error for expert id out of range")
	}
	if _, err := hostiq.QuantizeTokens(make([]float32, 300), 1, 300); err == nil {
		t.Fatal("want error for cols not a multiple of BlockWeights")
	}
}
