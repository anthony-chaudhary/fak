package hostiq

import (
	"math"
	"testing"
)

// TestClampSwiGLUMatchesDeviceClamp checks the clamp against the device rule:
// g is capped above at limit; u is clamped to [-limit, limit]; limit <= 0 is a no-op.
func TestClampSwiGLUMatchesDeviceClamp(t *testing.T) {
	nan := float32(math.NaN())
	cases := []struct {
		g, u, limit float32
		wg, wu      float32
	}{
		{20, -15, 10, 10, -10},
		{-20, 15, 10, -20, 10},
		{3, 4, 10, 3, 4},
		{20, 20, 0, 20, 20},
		{20, -20, -1, 20, -20},
		{nan, nan, 10, 10, -10},
	}
	for _, c := range cases {
		g, u := ClampSwiGLU(c.g, c.u, c.limit)
		if !sameF32(g, c.wg) || !sameF32(u, c.wu) {
			t.Errorf("ClampSwiGLU(%v,%v,%v) = (%v,%v), want (%v,%v)", c.g, c.u, c.limit, g, u, c.wg, c.wu)
		}
	}
}

// TestSwiGLUClampedIsClampThenSwiGLU checks that SwiGLUClamped is the clamp followed by
// SwiGLU, and that a limit above the values leaves SwiGLU unchanged.
func TestSwiGLUClampedIsClampThenSwiGLU(t *testing.T) {
	for _, g := range []float32{-30, -10.5, -1, 0, 2.5, 10, 11, 40} {
		for _, u := range []float32{-30, -10.5, -1, 0, 2.5, 10, 11, 40} {
			cg, cu := ClampSwiGLU(g, u, 10)
			if got, want := SwiGLUClamped(g, u, 10), SwiGLU(cg, cu); !sameF32(got, want) {
				t.Fatalf("SwiGLUClamped(%v,%v,10)=%v want %v", g, u, got, want)
			}
			if got, want := SwiGLUClamped(g, u, 1e30), SwiGLU(g, u); !sameF32(got, want) {
				t.Fatalf("SwiGLUClamped(%v,%v,1e30)=%v want unclamped %v", g, u, got, want)
			}
		}
	}
	if SwiGLUClamped(40, 40, 10) == SwiGLU(40, 40) {
		t.Fatal("clamp at 10 did not change SwiGLU(40,40)")
	}
}

func sameF32(a, b float32) bool {
	if a != a || b != b {
		return a != a && b != b
	}
	return math.Float32bits(a) == math.Float32bits(b)
}
