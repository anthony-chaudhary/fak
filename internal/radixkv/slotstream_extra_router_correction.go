package radixkv

// MaxRouterCorrectionRank caps the learned low-rank logit correction.
const MaxRouterCorrectionRank = 128

// RouterTapCorrection applies a low-rank correction (x * A * B) from the
// post-attention state x to base router logits, improving L+2 expert forecast agreement.
type RouterTapCorrection struct {
	HiddenDim int
	Rank      int
	NumExpert int
	A         []float32 // [HiddenDim * Rank]
	B         []float32 // [Rank * NumExpert]
}

// Apply adds the rank-r correction to baseLogits and returns the corrected slice.
func (c *RouterTapCorrection) Apply(postAttnState []float32, baseLogits []float32) []float32 {
	out := append([]float32(nil), baseLogits...)
	if c == nil || c.Rank <= 0 || c.Rank > MaxRouterCorrectionRank {
		return out
	}
	if len(postAttnState) != c.HiddenDim || len(baseLogits) != c.NumExpert {
		return out
	}
	if len(c.A) != c.HiddenDim*c.Rank || len(c.B) != c.Rank*c.NumExpert {
		return out
	}
	latent := make([]float32, c.Rank)
	for h := 0; h < c.HiddenDim; h++ {
		xh := postAttnState[h]
		if xh == 0 {
			continue
		}
		row := c.A[h*c.Rank : (h+1)*c.Rank]
		for r := 0; r < c.Rank; r++ {
			latent[r] += xh * row[r]
		}
	}
	for r := 0; r < c.Rank; r++ {
		lr := latent[r]
		if lr == 0 {
			continue
		}
		row := c.B[r*c.NumExpert : (r+1)*c.NumExpert]
		for e := 0; e < c.NumExpert; e++ {
			out[e] += lr * row[e]
		}
	}
	return out
}
