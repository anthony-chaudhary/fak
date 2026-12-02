package hostiq

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// finiteBlock fills one super-block with random bits and clears the exponent bit
// that would make the header scale (f16) non-finite.
func finiteBlock(rng *rand.Rand, f Format) []byte {
	b := make([]byte, f.BlockBytes())
	for i := range b {
		b[i] = byte(rng.Uint32())
	}
	switch f {
	case IQ2XXS, IQ2XS:
		b[1] &= 0xbf
	case IQ1M:
		b[55] &= 0xbf
	}
	return b
}

func randMatrix(rng *rand.Rand, f Format, rows, cols int) Matrix {
	m := Matrix{Format: f, Rows: rows, Cols: cols}
	for i := 0; i < rows*(cols/BlockWeights); i++ {
		m.Raw = append(m.Raw, finiteBlock(rng, f)...)
	}
	return m
}

func randVec(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64()) * 0.5
	}
	return v
}

var allFormats = []Format{IQ2XXS, IQ2XS, IQ1M}

// avxModes lists the AVX2 settings to exercise: scalar always, AVX2 when the CPU has it.
func avxModes() []bool {
	if HaveAVX2() {
		return []bool{false, true}
	}
	return []bool{false}
}

// isaModes lists the q8_K instruction levels to exercise: scalar, AVX2 and VNNI as the
// CPU has them. Every level must return the reference bits.
func isaModes() []int {
	modes := []int{isaScalar}
	if HaveAVX2() {
		modes = append(modes, isaAVX2)
	}
	if HaveVNNI() {
		modes = append(modes, isaVNNI)
	}
	return modes
}

func sameBits(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }

func TestExactRowsMatchReferenceBitForBit(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, f := range allFormats {
		for _, cols := range []int{256, 1024, 2304} {
			const rows = 37
			m := randMatrix(rng, f, rows, cols)
			x := randVec(rng, cols)
			rb := m.RowBytes()
			for _, avx := range avxModes() {
				out := make([]float32, rows)
				runExact(&m, x, 0, rows, out, avx)
				for o := 0; o < rows; o++ {
					want := RefExactRow(f, m.Raw[o*rb:(o+1)*rb], x)
					if !sameBits(out[o], want) {
						t.Fatalf("%s cols=%d avx=%v row %d: got %v want %v", f, cols, avx, o, out[o], want)
					}
				}
			}
		}
	}
}

func TestExactRowsSubRangeWritesRelativeOutput(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	m := randMatrix(rng, IQ2XXS, 40, 512)
	x := randVec(rng, 512)
	rb := m.RowBytes()
	out := make([]float32, 7)
	runExact(&m, x, 13, 20, out, false)
	for i := range out {
		if want := RefExactRow(IQ2XXS, m.Raw[(13+i)*rb:(14+i)*rb], x); !sameBits(out[i], want) {
			t.Fatalf("row %d: got %v want %v", 13+i, out[i], want)
		}
	}
}

func TestQ8KRowsMatchReference(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	for _, f := range allFormats {
		const rows, cols = 29, 768
		m := randMatrix(rng, f, rows, cols)
		x := randVec(rng, cols)
		q := make([]Q8KBlock, cols/BlockWeights)
		if err := QuantizeQ8K(q, x); err != nil {
			t.Fatal(err)
		}
		rb := m.RowBytes()
		for _, isa := range isaModes() {
			out := make([]float32, rows)
			runQ8KISA(&m, q, 0, rows, out, isa)
			for o := 0; o < rows; o++ {
				want := RefQ8KRow(f, m.Raw[o*rb:(o+1)*rb], q)
				if !sameBits(out[o], want) {
					t.Fatalf("%s isa=%d row %d: got %v want %v", f, isa, o, out[o], want)
				}
			}
		}
	}
}

func TestQuantizeQ8KErrorBound(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	x := randVec(rng, 4*BlockWeights)
	q := make([]Q8KBlock, 4)
	if err := QuantizeQ8K(q, x); err != nil {
		t.Fatal(err)
	}
	for b := range q {
		d := math.Abs(float64(q[b].D))
		for j := 0; j < BlockWeights; j++ {
			x0 := float64(x[b*BlockWeights+j])
			back := float64(q[b].D) * float64(q[b].Qs[j])
			if math.Abs(back-x0) > 0.5*d*(1+1e-6)+1e-7 {
				t.Fatalf("block %d elem %d: |%g - %g| exceeds half a step %g", b, j, back, x0, 0.5*d)
			}
		}
	}
	zero := make([]Q8KBlock, 1)
	if err := QuantizeQ8K(zero, make([]float32, BlockWeights)); err != nil || zero[0].D != 0 {
		t.Fatalf("zero block: err=%v D=%v", err, zero[0].D)
	}
	if err := QuantizeQ8K(q, x[:10]); err == nil {
		t.Fatal("want size error")
	}
}

func TestMulMatIDGroupedMatchesPerPairReference(t *testing.T) {
	rng := rand.New(rand.NewSource(21))
	const rows, cols, tokens, k = 50, 512, 5, 3
	mats := []Matrix{
		randMatrix(rng, IQ2XXS, rows, cols),
		randMatrix(rng, IQ2XS, rows, cols),
		randMatrix(rng, IQ1M, rows, cols),
	}
	x := randVec(rng, tokens*cols)
	ids := make([]int32, tokens*k)
	for i := range ids {
		ids[i] = int32(rng.Intn(len(mats)))
	}
	for _, workers := range []int{1, 4} {
		p := NewPool(workers)
		for _, mode := range []Mode{ModeExact, ModeQ8K} {
			y := make([]float32, tokens*k*rows)
			if err := MulMatID(p, mode, mats, ids, x, tokens, k, y); err != nil {
				t.Fatal(err)
			}
			nb := cols / BlockWeights
			q := make([]Q8KBlock, tokens*nb)
			for tk := 0; tk < tokens; tk++ {
				if err := QuantizeQ8K(q[tk*nb:(tk+1)*nb], x[tk*cols:(tk+1)*cols]); err != nil {
					t.Fatal(err)
				}
			}
			for tk := 0; tk < tokens; tk++ {
				for j := 0; j < k; j++ {
					pi := tk*k + j
					m := mats[ids[pi]]
					rb := m.RowBytes()
					for o := 0; o < rows; o++ {
						row := m.Raw[o*rb : (o+1)*rb]
						var want float32
						if mode == ModeExact {
							want = RefExactRow(m.Format, row, x[tk*cols:(tk+1)*cols])
						} else {
							want = RefQ8KRow(m.Format, row, q[tk*nb:(tk+1)*nb])
						}
						if got := y[pi*rows+o]; !sameBits(got, want) {
							t.Fatalf("workers=%d mode=%d token %d slot %d row %d: got %v want %v", workers, mode, tk, j, o, got, want)
						}
					}
				}
			}
		}
		p.Close()
	}
}

func TestMatVecEqualsSingleTokenGrouped(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	m := randMatrix(rng, IQ1M, 64, 256)
	x := randVec(rng, 256)
	y := make([]float32, 64)
	if err := MatVec(nil, ModeExact, m, x, y); err != nil {
		t.Fatal(err)
	}
	for o := range y {
		if want := RefExactRow(IQ1M, m.Raw[o*m.RowBytes():(o+1)*m.RowBytes()], x); !sameBits(y[o], want) {
			t.Fatalf("row %d: got %v want %v", o, y[o], want)
		}
	}
}

func TestMulMatIDRejectsBadShapes(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	m := randMatrix(rng, IQ2XS, 4, 256)
	x := make([]float32, 256)
	y := make([]float32, 4)
	if err := MulMatID(nil, ModeExact, []Matrix{m}, []int32{1}, x, 1, 1, y); err == nil {
		t.Fatal("want expert id range error")
	}
	bad := m
	bad.Cols = 300
	if err := bad.Validate(); err == nil {
		t.Fatal("want cols multiple-of-256 error")
	}
	if err := MulMatID(nil, ModeExact, []Matrix{m}, []int32{0}, x[:10], 1, 1, y); err == nil {
		t.Fatal("want x size error")
	}
}

func TestPoolRunsEveryTaskOnceAndPropagatesPanics(t *testing.T) {
	p := NewPool(4)
	defer p.Close()
	counts := make([]int, 1000)
	p.run(len(counts), func(i int) { counts[i]++ })
	for i, c := range counts {
		if c != 1 {
			t.Fatalf("task %d ran %d times", i, c)
		}
	}
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("want panic to propagate to caller")
		}
	}()
	p.run(8, func(i int) {
		if i == 5 {
			panic(fmt.Sprint("boom ", i))
		}
	})
}

func TestAgreementMetrics(t *testing.T) {
	ref := []float32{1, 2, 3, 0.5}
	if a := CompareLogits(ref, ref); a.MaxAbsDiff != 0 || a.KL != 0 || !a.Top1Match {
		t.Fatalf("identical: %+v", a)
	}
	got := []float32{1, 2.5, 3.1, 0.5}
	a := CompareLogits(ref, got)
	if a.MaxAbsDiff < 0.49 || a.MaxAbsDiff > 0.51 || a.KL <= 0 || !a.Top1Match {
		t.Fatalf("drift: %+v", a)
	}
	flip := CompareLogits(ref, []float32{9, 0, 0, 0})
	if flip.Top1Match {
		t.Fatalf("top-1 flip not detected: %+v", flip)
	}
}
