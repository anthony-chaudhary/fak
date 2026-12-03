// Package activation holds the exact scalar MLP activation formulas used by the
// native model forward pass. It is dependency-light (math only): no Config or
// backend imports. Every float32/float64 conversion and operation order is
// preserved bit-for-bit from the original internal/model implementations.
package activation

import "math"

// SiLU is z * sigmoid(z) computed as z / (1 + exp(-z)) with a float32 divide.
func SiLU(z float32) float32 { return z / (1 + float32(math.Exp(float64(-z)))) }

// GeluTanh is the tanh-approximation GELU: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).
func GeluTanh(x float32) float32 {
	const c = 0.7978845608028654 // sqrt(2/pi)
	x64 := float64(x)
	inner := c * (x64 + 0.044715*x64*x64*x64)
	return float32(0.5 * x64 * (1 + math.Tanh(inner)))
}

// GeluErf is exact GELU: 0.5*x*(1+erf(x/sqrt(2))).
func GeluErf(x float32) float32 {
	x64 := float64(x)
	return float32(0.5 * x64 * (1 + math.Erf(x64/math.Sqrt2)))
}
