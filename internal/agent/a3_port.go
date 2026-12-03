package agent

import (
	"fmt"
	"math"
)

// SiLU32 computes x * sigmoid(x) in float64 precision and returns float32.
func SiLU32(x float32) float32 {
	xf := float64(x)
	if xf >= 0 {
		return float32(xf / (1.0 + math.Exp(-xf)))
	}
	ex := math.Exp(xf)
	return float32(xf * (ex / (1.0 + ex)))
}

// FusedSwiGLUInto computes dst[i] = silu(gate[i]) * up[i] in a single pass
// without allocating intermediate gate/up buffers. dst may alias gate or up.
func FusedSwiGLUInto(dst, gate, up []float32) error {
	if len(gate) != len(up) {
		return fmt.Errorf("a3 swiglu: gate len %d != up len %d", len(gate), len(up))
	}
	if len(dst) != len(gate) {
		return fmt.Errorf("a3 swiglu: dst len %d != gate len %d", len(dst), len(gate))
	}
	for i := range gate {
		dst[i] = SiLU32(gate[i]) * up[i]
	}
	return nil
}

// FusedSwiGLUMatVec computes dst[r] = silu(dot(gateWeight[r], input)) * dot(upWeight[r], input)
// keeping gate and up accumulators in-register and writing only the fused
// intermediate to dst.
func FusedSwiGLUMatVec(dst, input, gateWeight, upWeight []float32, outDim, inDim int) error {
	if outDim < 0 || inDim < 0 {
		return fmt.Errorf("a3 swiglu matvec: negative dims (%d, %d)", outDim, inDim)
	}
	if len(dst) != outDim {
		return fmt.Errorf("a3 swiglu matvec: dst len %d != outDim %d", len(dst), outDim)
	}
	if len(input) != inDim {
		return fmt.Errorf("a3 swiglu matvec: input len %d != inDim %d", len(input), inDim)
	}
	wantW := outDim * inDim
	if len(gateWeight) != wantW || len(upWeight) != wantW {
		return fmt.Errorf("a3 swiglu matvec: weight len mismatch (got %d/%d, want %d)", len(gateWeight), len(upWeight), wantW)
	}
	for r := 0; r < outDim; r++ {
		off := r * inDim
		var gateAcc, upAcc float64
		gw := gateWeight[off : off+inDim]
		uw := upWeight[off : off+inDim]
		for c := 0; c < inDim; c++ {
			x := float64(input[c])
			gateAcc += float64(gw[c]) * x
			upAcc += float64(uw[c]) * x
		}
		dst[r] = SiLU32(float32(gateAcc)) * float32(upAcc)
	}
	return nil
}
