package hostiq

import "math"

// q8c expf: the exp used by the SwiGLU activation in the q8 integer-exact contract.
// It is the same float32 operation sequence as v41q8c_expf in
// internal/compute/cuda/v41_q8c_mmid.cuh and q8c_expf in hostiq.c. Every product is
// wrapped in float32(...) so the Go compiler cannot fuse it into an FMA, and the C
// build sets no -mfma, so both sides round every multiply and add separately.
//
// Domain: x in (-87, 88). x <= -87 returns 0 and x >= 88 returns +Inf (saturating
// rather than denormal or overflow handling); NaN returns NaN.

const (
	q8cLog2E float32 = 1.44269504
	q8cLn2Hi float32 = 0.693145751953125
	q8cLn2Lo float32 = 1.42860682e-6
	q8cP7    float32 = 1.98412698e-4 // 1/7!
	q8cP6    float32 = 1.38888889e-3 // 1/6!
	q8cP5    float32 = 8.33333333e-3 // 1/5!
	q8cP4    float32 = 4.16666667e-2 // 1/4!
	q8cP3    float32 = 1.66666667e-1 // 1/3!
	q8cP2    float32 = 0.5           // 1/2!
)

// q8cPow2 returns 2^e for e in [-126, 127] by building the float32 exponent bits.
func q8cPow2(e int) float32 {
	return math.Float32frombits(uint32(e+127) << 23)
}

// q8cExpf returns exp(x) with the q8c operation sequence (see the file comment).
func q8cExpf(x float32) float32 {
	if x != x {
		return x
	}
	if x >= 88 {
		return float32(math.Inf(1))
	}
	if x <= -87 {
		return 0
	}
	t := float32(x * q8cLog2E)
	n := float32(math.RoundToEven(float64(t)))
	r := x - float32(n*q8cLn2Hi)
	r = r - float32(n*q8cLn2Lo)
	p := q8cP7
	p = float32(p*r) + q8cP6
	p = float32(p*r) + q8cP5
	p = float32(p*r) + q8cP4
	p = float32(p*r) + q8cP3
	p = float32(p*r) + q8cP2
	p = float32(p*r) + 1
	p = float32(p*r) + 1
	ni := int(n)
	e1 := ni / 2
	e2 := ni - e1
	return float32(float32(p*q8cPow2(e1)) * q8cPow2(e2))
}

// SwiGLU returns silu(g) * u with silu(g) = g / (1 + exp(-g)) in the q8c expf.
// This is the device SwiGLU expression __fmul_rn(__fdiv_rn(g, 1+expf(-g)), u).
func SwiGLU(g, u float32) float32 {
	s := g / (1 + q8cExpf(-g))
	return float32(s * u)
}

// ClampSwiGLU applies the device clamp from k_v41q8c_gate_up before the activation.
// When limit > 0 it sets g = fminf(g, limit) and u = fminf(fmaxf(u, -limit), limit),
// with fminf and fmaxf returning the non-NaN operand. limit <= 0 returns g and u
// unchanged. DS4.1 config sets limit = swiglu_limit = 10.
func ClampSwiGLU(g, u, limit float32) (float32, float32) {
	if limit > 0 {
		g = fminf32(g, limit)
		u = fminf32(fmaxf32(u, -limit), limit)
	}
	return g, u
}

// SwiGLUClamped is ClampSwiGLU followed by SwiGLU. It is the activation of the q8
// path when the model sets swiglu_limit, and matches the device expression bit for bit.
func SwiGLUClamped(g, u, limit float32) float32 {
	g, u = ClampSwiGLU(g, u, limit)
	return SwiGLU(g, u)
}

func fminf32(a, b float32) float32 {
	if a != a {
		return b
	}
	if b != b {
		return a
	}
	if a < b {
		return a
	}
	return b
}

func fmaxf32(a, b float32) float32 {
	if a != a {
		return b
	}
	if b != b {
		return a
	}
	if a > b {
		return a
	}
	return b
}
