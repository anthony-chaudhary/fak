package hostiq_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
	"github.com/anthony-chaudhary/fak/internal/mathx"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// finiteRaw returns nblk random super-blocks of f with a finite header scale.
func finiteRaw(rng *rand.Rand, f hostiq.Format, nblk int) []byte {
	raw := make([]byte, 0, nblk*f.BlockBytes())
	for b := 0; b < nblk; b++ {
		blk := make([]byte, f.BlockBytes())
		for i := range blk {
			blk[i] = byte(rng.Uint32())
		}
		switch f {
		case hostiq.IQ2XXS, hostiq.IQ2XS:
			blk[1] &= 0xbf
		case hostiq.IQ1M:
			blk[55] &= 0xbf
		}
		raw = append(raw, blk...)
	}
	return raw
}

// modelDequant returns the model's scalar dequant of raw, the packed-path reference.
func modelDequant(f hostiq.Format, raw []byte) []float32 {
	out := make([]float32, len(raw)/f.BlockBytes()*hostiq.BlockWeights)
	switch f {
	case hostiq.IQ2XXS:
		model.DequantIQ2XXS(out, raw)
	case hostiq.IQ2XS:
		model.DequantIQ2XS(out, raw)
	case hostiq.IQ1M:
		model.DequantIQ1M(out, raw)
	}
	return out
}

// TestReferenceMatchesModelPackedContract pins RefExactRow to the packed host GEMV
// contract: fdot(model dequant of the row, x), bit for bit, for every format.
func TestReferenceMatchesModelPackedContract(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M} {
		for _, nblk := range []int{1, 4, 9, 20} {
			raw := finiteRaw(rng, f, nblk)
			x := make([]float32, nblk*hostiq.BlockWeights)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			want := mathx.FDot(modelDequant(f, raw), x)
			got := hostiq.RefExactRow(f, raw, x)
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("%s nblk=%d: RefExactRow=%v model fdot=%v", f, nblk, got, want)
			}
		}
	}
}

// TestMatVecMatchesModelPackedContract checks the public kernel against the same
// contract on a realistic row count, for both modes' exact path.
func TestMatVecMatchesModelPackedContract(t *testing.T) {
	rng := rand.New(rand.NewSource(77))
	const rows, cols = 33, 2048
	for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M} {
		rb := cols / hostiq.BlockWeights * f.BlockBytes()
		raw := finiteRaw(rng, f, rows*cols/hostiq.BlockWeights)
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		m := hostiq.Matrix{Format: f, Rows: rows, Cols: cols, Raw: raw}
		y := make([]float32, rows)
		if err := hostiq.MatVec(hostiq.NewPool(3), hostiq.ModeExact, m, x, y); err != nil {
			t.Fatal(err)
		}
		for o := 0; o < rows; o++ {
			want := mathx.FDot(modelDequant(f, raw[o*rb:(o+1)*rb]), x)
			if math.Float32bits(y[o]) != math.Float32bits(want) {
				t.Fatalf("%s row %d: got %v want %v", f, o, y[o], want)
			}
		}
	}
}

// TestQ8KAgreesWithExactWithinTolerance checks that the fast mode stays close to
// the exact reference on a row, with a small relative error. It is not bit-exact.
func TestQ8KAgreesWithExactWithinTolerance(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for _, f := range []hostiq.Format{hostiq.IQ2XXS, hostiq.IQ2XS, hostiq.IQ1M} {
		const rows, cols = 64, 5120
		raw := finiteRaw(rng, f, rows*cols/hostiq.BlockWeights)
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64()) * 0.1
		}
		m := hostiq.Matrix{Format: f, Rows: rows, Cols: cols, Raw: raw}
		exact := make([]float32, rows)
		fast := make([]float32, rows)
		if err := hostiq.MatVec(nil, hostiq.ModeExact, m, x, exact); err != nil {
			t.Fatal(err)
		}
		if err := hostiq.MatVec(nil, hostiq.ModeQ8K, m, x, fast); err != nil {
			t.Fatal(err)
		}
		var sumAbs, sumDiff float64
		for o := 0; o < rows; o++ {
			sumAbs += math.Abs(float64(exact[o]))
			sumDiff += math.Abs(float64(exact[o]) - float64(fast[o]))
		}
		if rel := sumDiff / sumAbs; rel > 0.02 {
			t.Fatalf("%s: q8k mean relative drift %.4f exceeds 2%%", f, rel)
		}
	}
}

// TestTopOneAgreementGate exercises the agreement helper on fast-vs-exact vectors:
// the gate that would have to pass before ModeQ8K is used by default.
func TestTopOneAgreementGate(t *testing.T) {
	ref := []float32{0.1, 3.0, -1.0, 2.9}
	if a := hostiq.CompareLogits(ref, []float32{0.1, 2.95, -1.0, 2.9}); !a.Top1Match || a.KL > 0.05 {
		t.Fatalf("small drift should pass gate: %+v", a)
	}
	if a := hostiq.CompareLogits(ref, []float32{0.1, 1.0, -1.0, 2.9}); a.Top1Match {
		t.Fatalf("top-1 flip should fail gate: %+v", a)
	}
}
