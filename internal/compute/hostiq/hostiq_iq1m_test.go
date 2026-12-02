package hostiq

import (
	"math/rand"
	"testing"
)

// TestIQ1MExtremeBlocksMatchScalarAtEveryLevel runs IQ1_M super-blocks with every grid
// index bit set, every high bit set, and the scale fields at their extremes. The
// vector kernels must return the scalar bits at each level.
func TestIQ1MExtremeBlocksMatchScalarAtEveryLevel(t *testing.T) {
	const cols, rows = 1024, 9
	patterns := []func(b []byte, row, blk int){
		func(b []byte, _, _ int) {
			for i := range b {
				b[i] = 0xff
			}
			b[55] = 0x3c // finite f16 scale with scale fields 0xf
		},
		func(b []byte, _, _ int) {
			for i := range b {
				b[i] = 0
			}
			b[55] = 0x3c
		},
		func(b []byte, row, blk int) {
			for i := range b[:48] {
				b[i] = byte(row*131 + blk*17 + i*29)
			}
			for i := 48; i < 56; i++ {
				b[i] = byte(0xa5 ^ (i * 7))
			}
			b[55] &= 0xbf
		},
	}
	rng := rand.New(rand.NewSource(11))
	x := randVec(rng, cols)
	q := make([]Q8KBlock, cols/BlockWeights)
	if err := QuantizeQ8K(q, x); err != nil {
		t.Fatal(err)
	}
	for pi, fill := range patterns {
		m := Matrix{Format: IQ1M, Rows: rows, Cols: cols, Raw: make([]byte, rows*(cols/BlockWeights)*IQ1M.BlockBytes())}
		for r := 0; r < rows; r++ {
			for blk := 0; blk < cols/BlockWeights; blk++ {
				off := (r*(cols/BlockWeights) + blk) * IQ1M.BlockBytes()
				fill(m.Raw[off:off+IQ1M.BlockBytes()], r, blk)
			}
		}
		want := make([]float32, rows)
		runQ8KISA(&m, q, 0, rows, want, isaScalar)
		for _, isa := range isaModes() {
			got := make([]float32, rows)
			runQ8KISA(&m, q, 0, rows, got, isa)
			for o := range want {
				if !sameBits(got[o], want[o]) {
					t.Fatalf("pattern %d isa=%d row %d: got %v want %v", pi, isa, o, got[o], want[o])
				}
			}
		}
	}
}

// TestQuantizeTokensIntoReusesCapacity pins the reuse contract: the result equals
// QuantizeTokens, and a warm call into the returned slice allocates nothing.
func TestQuantizeTokensIntoReusesCapacity(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	const tokens, cols = 3, 1024
	x := randVec(rng, tokens*cols)
	want, err := QuantizeTokens(x, tokens, cols)
	if err != nil {
		t.Fatal(err)
	}
	var dst []Q8KBlock
	dst, err = QuantizeTokensInto(dst, x, tokens, cols)
	if err != nil {
		t.Fatal(err)
	}
	if len(dst) != len(want) {
		t.Fatalf("len %d want %d", len(dst), len(want))
	}
	for i := range want {
		if want[i] != dst[i] {
			t.Fatalf("block %d differs", i)
		}
	}
	allocs := testing.AllocsPerRun(50, func() {
		dst, _ = QuantizeTokensInto(dst, x, tokens, cols)
	})
	if allocs != 0 {
		t.Fatalf("warm QuantizeTokensInto allocs/op = %v, want 0", allocs)
	}
}

// TestMulMatIDQ8WarmCallAllocatesNothing pins the decode hot path: a warm grouped
// product on pre-quantized activations makes no heap allocation.
func TestMulMatIDQ8WarmCallAllocatesNothing(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	const rows, cols, pool, picks = 64, 1024, 6, 3
	mats := make([]Matrix, pool)
	for e := range mats {
		mats[e] = randMatrix(rng, IQ1M, rows, cols)
	}
	x := randVec(rng, cols)
	q, err := QuantizeTokens(x, 1, cols)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int32{0, 2, 5}
	y := make([]float32, picks*rows)
	p := NewPool(4)
	defer p.Close()
	if err := MulMatIDQ8(p, mats, ids, q, 1, picks, y); err != nil {
		t.Fatal(err)
	}
	allocs := testing.AllocsPerRun(50, func() {
		_ = MulMatIDQ8(p, mats, ids, q, 1, picks, y)
	})
	if allocs != 0 {
		t.Fatalf("warm MulMatIDQ8 allocs/op = %v, want 0", allocs)
	}
}

// TestISALevelsMatchGoReference checks every instruction level the CPU has against the
// pure-Go reference RefQ8KRow, for all three formats. The reference fixes the float
// order, so a match is the contract, not just self-consistency between C levels.
func TestISALevelsMatchGoReference(t *testing.T) {
	rng := rand.New(rand.NewSource(21))
	for _, f := range allFormats {
		for _, cols := range []int{256, 2304} {
			const rows = 13
			m := randMatrix(rng, f, rows, cols)
			x := randVec(rng, cols)
			q := make([]Q8KBlock, cols/BlockWeights)
			if err := QuantizeQ8K(q, x); err != nil {
				t.Fatal(err)
			}
			rb := m.RowBytes()
			for _, isa := range isaModes() {
				got := make([]float32, rows)
				runQ8KISA(&m, q, 0, rows, got, isa)
				for o := 0; o < rows; o++ {
					want := RefQ8KRow(f, m.Raw[o*rb:(o+1)*rb], q)
					if !sameBits(got[o], want) {
						t.Fatalf("%s cols %d isa=%d row %d: got %v want %v", f, cols, isa, o, got[o], want)
					}
				}
			}
		}
	}
}
