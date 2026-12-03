package activation

import (
	"math"
	"testing"
)

// Independent literal re-statements of the original formulas.
func refSiLU(z float32) float32 { return z / (1 + float32(math.Exp(float64(-z)))) }
func refTanh(x float32) float32 {
	x64 := float64(x)
	inner := 0.7978845608028654 * (x64 + 0.044715*x64*x64*x64)
	return float32(0.5 * x64 * (1 + math.Tanh(inner)))
}
func refErf(x float32) float32 {
	x64 := float64(x)
	return float32(0.5 * x64 * (1 + math.Erf(x64/math.Sqrt2)))
}

func TestScalarActivationsBitExact(t *testing.T) {
	nan := math.Float32frombits(0x7fc00001)
	negNaN := math.Float32frombits(0xffc00123)
	inputs := []float32{
		0, float32(math.Copysign(0, -1)), 1, -1, 0.5, -0.5, 3.14159, -3.14159, 10, -10, 20, -20,
		88, -88, 100, -100, math.MaxFloat32, -math.MaxFloat32,
		math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, 1e-30, -1e-30,
		float32(math.Inf(1)), float32(math.Inf(-1)), nan, negNaN,
	}
	for i := 0; i < 2000; i++ {
		inputs = append(inputs, float32(i-1000)*0.0123)
	}
	type fn struct {
		name      string
		got, want func(float32) float32
	}
	for _, f := range []fn{{"SiLU", SiLU, refSiLU}, {"GeluTanh", GeluTanh, refTanh}, {"GeluErf", GeluErf, refErf}} {
		for _, x := range inputs {
			g, w := math.Float32bits(f.got(x)), math.Float32bits(f.want(x))
			if g != w {
				t.Fatalf("%s(%08x): got %08x want %08x", f.name, math.Float32bits(x), g, w)
			}
		}
	}
}
