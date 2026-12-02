package hostiq

import (
	"math/rand"
	"testing"
)

// TestISALevelsAreBitIdentical pins the VNNI and whole-sub-block AVX2 kernels to the
// scalar q8_K path bit for bit, for every format, several row widths (so the block
// loop runs with a prefetch horizon) and seeds. It also reports which levels ran, so a
// run on a CPU without VNNI is visible in -v output rather than silently skipped.
func TestISALevelsAreBitIdentical(t *testing.T) {
	t.Logf("avx2=%v vnni=%v levels=%v", HaveAVX2(), HaveVNNI(), isaModes())
	for seed := int64(1); seed <= 3; seed++ {
		for _, cols := range []int{256, 1024, 2304} {
			rng := rand.New(rand.NewSource(seed*1000 + int64(cols)))
			for _, f := range allFormats {
				const rows = 37
				m := randMatrix(rng, f, rows, cols)
				x := randVec(rng, cols)
				q := make([]Q8KBlock, cols/BlockWeights)
				if err := QuantizeQ8K(q, x); err != nil {
					t.Fatal(err)
				}
				want := make([]float32, rows)
				runQ8KISA(&m, q, 0, rows, want, isaScalar)
				for _, isa := range isaModes() {
					got := make([]float32, rows)
					runQ8KISA(&m, q, 0, rows, got, isa)
					for o := range want {
						if !sameBits(got[o], want[o]) {
							t.Fatalf("seed %d cols %d %s isa=%d row %d: got %v want %v", seed, cols, f, isa, o, got[o], want[o])
						}
					}
				}
			}
		}
	}
}
