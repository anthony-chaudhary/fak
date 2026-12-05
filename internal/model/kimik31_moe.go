package model

import "fmt"

type KimiK31ExpertWeights struct {
	W1 []float32 // [ExpertIntermediate x Latent]
	W3 []float32 // [ExpertIntermediate x Latent]
	W2 []float32 // [Latent x ExpertIntermediate]
}

type KimiK31MoEParams struct {
	Hidden             int // model hidden width (down_proj input / up_proj output)
	Latent             int // routed_expert_hidden_size (the experts' working width)
	ExpertIntermediate int // moe_intermediate_size (one expert's FFN width, in latent)
	SharedIntermediate int
	LatentUseNorm      bool
	RMSNormEps         float32

	// Latent front/norm/tail (the landed KimiK31LatentMoE oracle's weights).
	DownProj   []float32 // [Latent x Hidden]
	UpProj     []float32 // [Hidden x Latent]
	LatentNorm []float32 // [Latent] (required when LatentUseNorm)

	// Router geometry + weights.
	Experts     int
	TopK        int
	RouteScale  float32
	Renormalize bool
	GroupCount  int
	WGate       []float32 // [Experts x Hidden]
	ScoreBias   []float32 // [Experts], optional (e_score_correction_bias)

	// Expert1[E] is routed expert E's w1/w3/w2; len == Experts.
	Expert1 []KimiK31ExpertWeights

	SharedWGate []float32 // [SharedIntermediate x Hidden]
	SharedWUp   []float32 // [SharedIntermediate x Hidden]
	SharedWDown []float32 // [Hidden x SharedIntermediate]

	// SiTU constants (K3.1: beta 4.0, linear_beta 25.0).
	SituBeta       float32
	SituLinearBeta float32
}

var ErrKimiK31MoEShape = fmt.Errorf("model: kimi-k31 moe block shape mismatch")

func ValidateKimiK31MoEParams(p *KimiK31MoEParams) error {
	if p == nil {
		return fmt.Errorf("%w: nil params", ErrKimiK31MoEShape)
	}
	if p.Hidden <= 0 || p.Latent <= 0 || p.ExpertIntermediate <= 0 {
		return fmt.Errorf("%w: bad geometry hidden=%d latent=%d inter=%d",
			ErrKimiK31MoEShape, p.Hidden, p.Latent, p.ExpertIntermediate)
	}
	if p.Experts == 0 {
		if err := validateKimiK31DenseMLP(p); err != nil {
			return err
		}
		if p.SituBeta <= 0 {
			return fmt.Errorf("%w: situ beta %v must be > 0", ErrKimiK31MoEShape, p.SituBeta)
		}
		return nil
	}
	if p.TopK <= 0 || p.TopK > p.Experts {
		return fmt.Errorf("%w: router geometry experts=%d topk=%d", ErrKimiK31MoEShape, p.Experts, p.TopK)
	}
	if p.GroupCount < 1 {
		return fmt.Errorf("%w: group count %d must be >= 1", ErrKimiK31MoEShape, p.GroupCount)
	}
	if len(p.WGate) != p.Experts*p.Hidden {
		return fmt.Errorf("%w: WGate len %d != experts*hidden %d", ErrKimiK31MoEShape, len(p.WGate), p.Experts*p.Hidden)
	}
	if len(p.ScoreBias) != 0 && len(p.ScoreBias) != p.Experts {
		return fmt.Errorf("%w: ScoreBias len %d != experts %d", ErrKimiK31MoEShape, len(p.ScoreBias), p.Experts)
	}
	lf := KimiK31LatentMoEConfig{
		Hidden:             p.Hidden,
		Latent:             p.Latent,
		ExpertIntermediate: p.ExpertIntermediate,
		LatentUseNorm:      p.LatentUseNorm,
		RMSNormEps:         p.RMSNormEps,
	}
	lw := KimiK31LatentMoEWeights{DownProj: p.DownProj, UpProj: p.UpProj, LatentNorm: p.LatentNorm}
	if err := ValidateKimiK31LatentMoE(lf, lw); err != nil {
		return fmt.Errorf("%w: latent front/norm/tail: %v", ErrKimiK31MoEShape, err)
	}
	if len(p.Expert1) != p.Experts {
		return fmt.Errorf("%w: %d expert weight sets for %d experts", ErrKimiK31MoEShape, len(p.Expert1), p.Experts)
	}
	for e := range p.Expert1 {
		if len(p.Expert1[e].W1) != p.ExpertIntermediate*p.Latent {
			return fmt.Errorf("%w: expert %d W1 len %d != inter*latent %d", ErrKimiK31MoEShape, e, len(p.Expert1[e].W1), p.ExpertIntermediate*p.Latent)
		}
		if len(p.Expert1[e].W3) != p.ExpertIntermediate*p.Latent {
			return fmt.Errorf("%w: expert %d W3 len %d != inter*latent %d", ErrKimiK31MoEShape, e, len(p.Expert1[e].W3), p.ExpertIntermediate*p.Latent)
		}
		if len(p.Expert1[e].W2) != p.Latent*p.ExpertIntermediate {
			return fmt.Errorf("%w: expert %d W2 len %d != latent*inter %d", ErrKimiK31MoEShape, e, len(p.Expert1[e].W2), p.Latent*p.ExpertIntermediate)
		}
	}
	if p.SharedIntermediate > 0 {
		if err := validateKimiK31DenseMLP(p); err != nil {
			return err
		}
	}
	if p.SituBeta <= 0 {
		return fmt.Errorf("%w: situ beta %v must be > 0", ErrKimiK31MoEShape, p.SituBeta)
	}
	return nil
}

func validateKimiK31DenseMLP(p *KimiK31MoEParams) error {
	if p.SharedIntermediate <= 0 {
		return fmt.Errorf("%w: SharedIntermediate %d must be > 0", ErrKimiK31MoEShape, p.SharedIntermediate)
	}
	if len(p.SharedWGate) != p.SharedIntermediate*p.Hidden {
		return fmt.Errorf("%w: SharedWGate len %d != shared_inter*hidden %d", ErrKimiK31MoEShape, len(p.SharedWGate), p.SharedIntermediate*p.Hidden)
	}
	if len(p.SharedWUp) != p.SharedIntermediate*p.Hidden {
		return fmt.Errorf("%w: SharedWUp len %d != shared_inter*hidden %d", ErrKimiK31MoEShape, len(p.SharedWUp), p.SharedIntermediate*p.Hidden)
	}
	if len(p.SharedWDown) != p.Hidden*p.SharedIntermediate {
		return fmt.Errorf("%w: SharedWDown len %d != hidden*shared_inter %d", ErrKimiK31MoEShape, len(p.SharedWDown), p.Hidden*p.SharedIntermediate)
	}
	return nil
}

func ForwardKimiK31MoEToken(p *KimiK31MoEParams, xn []float32) []float32 {
	if p == nil {
		panic("model: kimi-k31 moe: nil params")
	}
	if len(xn) != p.Hidden {
		panic(fmt.Sprintf("model: kimi-k31 moe: input length %d != Hidden %d", len(xn), p.Hidden))
	}

	if p.Experts == 0 {
		return kimiK31SharedExpert(p, xn)
	}

	logits := kdaMatVecMul(p.WGate, xn, p.Experts, p.Hidden)
	picks, err := RouteKimiK31MoE(logits, p.ScoreBias, KimiK31RouterConfig{
		Experts:     p.Experts,
		TopK:        p.TopK,
		RouteScale:  p.RouteScale,
		Renormalize: p.Renormalize,
		GroupCount:  p.GroupCount,
	})
	if err != nil {
		panic(fmt.Sprintf("model: kimi-k31 moe: router refused validated params: %v", err))
	}

	// 2. Latent front: the routed experts read the down-projected latent.
	lf := KimiK31LatentMoEConfig{
		Hidden:             p.Hidden,
		Latent:             p.Latent,
		ExpertIntermediate: p.ExpertIntermediate,
		LatentUseNorm:      p.LatentUseNorm,
		RMSNormEps:         p.RMSNormEps,
	}
	lw := KimiK31LatentMoEWeights{DownProj: p.DownProj, UpProj: p.UpProj, LatentNorm: p.LatentNorm}
	routedInput := KimiK31LatentRoutedInput(lf, lw, xn)

	acc := make([]float32, p.Latent)
	gate := make([]float32, p.ExpertIntermediate)
	up := make([]float32, p.ExpertIntermediate)
	for _, pk := range picks {
		e := &p.Expert1[pk.Expert]
		projectExpertGateUp(e, routedInput, gate, up, p.ExpertIntermediate, p.Latent)
		SituAndMul(gate, up, p.SituBeta, p.SituLinearBeta)
		down := kdaMatVecMul(e.W2, gate, p.Latent, p.ExpertIntermediate)
		w := pk.Weight
		for i := range acc {
			acc[i] += w * down[i]
		}
	}

	// 4. Reduce-before-norm: normalise the already-reduced latent.
	normed := KimiK31LatentNorm(lf, lw, acc)

	// 5. Up-projection tail -> hidden width.
	out := KimiK31LatentTail(lf, lw, normed)

	// 6. Shared experts run on the ORIGINAL x, added after the routed tail.
	if p.SharedIntermediate > 0 {
		shared := kimiK31SharedExpert(p, xn)
		for i := range out {
			out[i] += shared[i]
		}
	}
	return out
}

func projectExpertGateUp(e *KimiK31ExpertWeights, x, gate, up []float32, inter, latent int) {
	for i := 0; i < inter; i++ {
		var g, u float32
		row := i * latent
		for j := 0; j < latent; j++ {
			xj := x[j]
			g += e.W1[row+j] * xj
			u += e.W3[row+j] * xj
		}
		gate[i] = g
		up[i] = u
	}
}

func kimiK31SharedExpert(p *KimiK31MoEParams, xn []float32) []float32 {
	gate := kdaMatVecMul(p.SharedWGate, xn, p.SharedIntermediate, p.Hidden)
	up := kdaMatVecMul(p.SharedWUp, xn, p.SharedIntermediate, p.Hidden)
	SituAndMul(gate, up, p.SituBeta, p.SituLinearBeta)
	return kdaMatVecMul(p.SharedWDown, gate, p.Hidden, p.SharedIntermediate)
}
