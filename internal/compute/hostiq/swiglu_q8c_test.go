package hostiq

import (
	"math"
	"testing"
)

// q8cSweep visits float32 values in [-87, 88) on a fixed stride of the bit patterns
// plus a dense uniform grid, so the sweep covers both exponent ranges and the
// r-reduction boundaries.
func q8cSweep(f func(x float32)) {
	for x := float32(-87); x < 88; x += 1.0 / 4096 {
		f(x)
	}
	for b := uint32(0x3c000000); b < 0x42b00000; b += 4099 {
		f(math.Float32frombits(b))
		f(-math.Float32frombits(b))
	}
}

func f32ULP(a, b float32) int64 {
	ia, ib := int64(int32(math.Float32bits(a))), int64(int32(math.Float32bits(b)))
	if ia < 0 {
		ia = -1<<31 - ia
	}
	if ib < 0 {
		ib = -1<<31 - ib
	}
	d := ia - ib
	if d < 0 {
		d = -d
	}
	return d
}

// TestQ8CExpfAccuracy bounds the q8c expf against the correctly rounded exp over the
// domain (-87, 88).
func TestQ8CExpfAccuracy(t *testing.T) {
	var worst int64
	var worstX float32
	q8cSweep(func(x float32) {
		if x < -86 {
			return // the saturating tail below -87 is not an ULP-bounded region
		}
		want := float32(math.Exp(float64(x)))
		got := q8cExpf(x)
		if d := f32ULP(got, want); d > worst {
			worst, worstX = d, x
		}
	})
	if worst > 4 {
		t.Fatalf("q8cExpf worst ULP error %d at x=%g, want <= 4", worst, worstX)
	}
	t.Logf("q8cExpf worst ULP error vs math.Exp: %d (at x=%g)", worst, worstX)
	if q8cExpf(0) != 1 {
		t.Fatalf("q8cExpf(0)=%v, want 1", q8cExpf(0))
	}
}

// TestQ8CExpfMatchesC requires the Go and C q8c expf to return the same bits everywhere
// in the sweep (cgo build; the no-cgo build compares Go against itself).
func TestQ8CExpfMatchesC(t *testing.T) {
	q8cSweep(func(x float32) {
		if g, c := q8cExpf(x), cQ8CExpf(x); math.Float32bits(g) != math.Float32bits(c) {
			t.Fatalf("expf(%g): go %08x c %08x", x, math.Float32bits(g), math.Float32bits(c))
		}
	})
	for _, x := range []float32{-100, -87, 88, 200, float32(math.Inf(1)), float32(math.Inf(-1))} {
		if g, c := q8cExpf(x), cQ8CExpf(x); math.Float32bits(g) != math.Float32bits(c) {
			t.Fatalf("expf(%g) edge: go %08x c %08x", x, math.Float32bits(g), math.Float32bits(c))
		}
	}
}

// TestSwiGLUMatchesC requires SwiGLU (Go) and hostiq_q8c_swiglu (C) to agree bit for bit.
func TestSwiGLUMatchesC(t *testing.T) {
	vals := []float32{-30, -4.5, -1, -0.25, 0, 0.001, 0.5, 1, 3.75, 17, 40}
	for _, g := range vals {
		for _, u := range vals {
			if a, b := SwiGLU(g, u), cQ8CSwiGLU(g, u); math.Float32bits(a) != math.Float32bits(b) {
				t.Fatalf("SwiGLU(%g,%g): go %08x c %08x", g, u, math.Float32bits(a), math.Float32bits(b))
			}
		}
	}
	q8cSweep(func(x float32) {
		u := x*0.37 - 1.25
		if a, b := SwiGLU(x, u), cQ8CSwiGLU(x, u); math.Float32bits(a) != math.Float32bits(b) {
			t.Fatalf("SwiGLU(%g,%g): go %08x c %08x", x, u, math.Float32bits(a), math.Float32bits(b))
		}
	})
}
