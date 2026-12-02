package model

import (
	"math"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/hostiq"
)

// hostiqRandRaw returns nblk random super-blocks of kind with a finite header scale.
func hostiqRandRaw(rng *rand.Rand, kind kQuantKind, nblk int) []byte {
	bb := kind.blockBytes()
	raw := make([]byte, 0, nblk*bb)
	for b := 0; b < nblk; b++ {
		blk := make([]byte, bb)
		for i := range blk {
			blk[i] = byte(rng.Uint32())
		}
		switch kind {
		case kindIQ2XXS, kindIQ2XS:
			blk[1] &= 0xbf
		case kindIQ1M:
			blk[55] &= 0xbf
		}
		raw = append(raw, blk...)
	}
	return raw
}

func hostiqCoveredKinds() []kQuantKind {
	return []kQuantKind{kindIQ2XXS, kindIQ2XS, kindIQ1M}
}

// TestHostIQAdapterExactMatchesPackedGEMV pins the adapter's exact mode to the
// production packed host GEMV, bit for bit, for every covered kind and worker count.
// IQ2_XXS is the exception: the packed GEMV reduces it in the device kernel's order
// (iq2xxsDeviceOrderRowDot, commit 8e81b440c6), while hostiq ModeExact keeps the
// FDot order of RefExactRow. For IQ2_XXS the oracle is therefore RefExactRow.
func TestHostIQAdapterExactMatchesPackedGEMV(t *testing.T) {
	rng := rand.New(rand.NewSource(31))
	const rows, cols = 40, 1024
	for _, kind := range hostiqCoveredKinds() {
		q := &kQuantTensor{out: rows, in: cols, nblk: cols / 256, kind: kind,
			raw: hostiqRandRaw(rng, kind, rows*cols/256)}
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		want := make([]float32, rows)
		if kind == kindIQ2XXS {
			rb := q.rowBytes()
			for o := range want {
				want[o] = hostiq.RefExactRow(hostiq.IQ2XXS, q.raw[o*rb:(o+1)*rb], x)
			}
		} else {
			kQuantPackedRowsInto(q, x, want, 1, nil)
		}
		for _, workers := range []int{1, 4} {
			got := make([]float32, rows)
			ok, err := kQuantHostIQRowsInto(q, x, got, hostiq.NewPool(workers), hostiq.ModeExact)
			if err != nil || !ok {
				t.Fatalf("kind %d workers %d: ok=%v err=%v", kind, workers, ok, err)
			}
			for o := range got {
				if math.Float32bits(got[o]) != math.Float32bits(want[o]) {
					t.Fatalf("kind %d workers %d row %d: hostiq %v packed %v", kind, workers, o, got[o], want[o])
				}
			}
		}
	}
}

// TestHostIQAdapterDeclinesUncoveredKinds keeps every other kind on the packed path.
func TestHostIQAdapterDeclinesUncoveredKinds(t *testing.T) {
	q := &kQuantTensor{out: 2, in: 256, nblk: 1, kind: kindIQ4XS, raw: make([]byte, 2*kindIQ4XS.blockBytes())}
	ok, err := kQuantHostIQRowsInto(q, make([]float32, 256), make([]float32, 2), nil, hostiq.ModeExact)
	if ok || err != nil {
		t.Fatalf("uncovered kind: ok=%v err=%v, want declined with no error", ok, err)
	}
}

// TestHostIQModeDefaultsToExact checks that the fast mode is strictly opt-in.
func TestHostIQModeDefaultsToExact(t *testing.T) {
	t.Setenv(hostiqEnvQ8, "")
	if hostiqModeFromEnv() != hostiq.ModeExact {
		t.Fatal("default mode must be exact")
	}
	t.Setenv(hostiqEnvQ8, "1")
	if hostiqModeFromEnv() != hostiq.ModeQ8K {
		t.Fatal("FAK_V41_HOSTIQ_Q8=1 must select the q8_K mode")
	}
}

// TestHostIQQ8KPassesAgreementGate runs the opt-in fast mode against the exact
// reference and applies the top-1 and KL gate to a projected logit vector. The gate
// is the condition that must hold before ModeQ8K is ever made a default.
func TestHostIQQ8KPassesAgreementGate(t *testing.T) {
	rng := rand.New(rand.NewSource(63))
	const rows, cols = 256, 2048
	for _, kind := range hostiqCoveredKinds() {
		q := &kQuantTensor{out: rows, in: cols, nblk: cols / 256, kind: kind,
			raw: hostiqRandRaw(rng, kind, rows*cols/256)}
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64()) * 0.2
		}
		exact := make([]float32, rows)
		fast := make([]float32, rows)
		if _, err := kQuantHostIQRowsInto(q, x, exact, nil, hostiq.ModeExact); err != nil {
			t.Fatal(err)
		}
		if _, err := kQuantHostIQRowsInto(q, x, fast, nil, hostiq.ModeQ8K); err != nil {
			t.Fatal(err)
		}
		a := hostiq.CompareLogits(exact, fast)
		if !a.Top1Match || a.KL > 0.01 {
			t.Fatalf("kind %d: q8k gate failed: %+v", kind, a)
		}
	}
}
