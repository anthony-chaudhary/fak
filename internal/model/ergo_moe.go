package model

import (
	"fmt"
	"math"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/model/ffn"
	"github.com/anthony-chaudhary/fak/internal/model/norm"
)

const (
	// ErgoDefaultRoutedScalingFactor is 8**0.5 from ErgoConfig (transformers#51575).
	ErgoDefaultRoutedScalingFactor float32 = 2.8284271247461903

	// ErgoDefaultRMSNormEps is the default rms_norm_eps for Amazon Ergo.
	ErgoDefaultRMSNormEps float32 = 1e-12

	ergoRouterNormEps float64 = 1e-20
)

// ErgoMoERouteResult holds the top-k routed expert indices and their
// normalized, scaled routing weights.
type ErgoMoERouteResult struct {
	ExpertIndices []int
	Weights       []float32
}

// ErgoSigmoidTopKRoute implements Amazon Ergo's sigmoid_topk routing with
// DeepSeek-style aux-loss-free load-balance bias (ErgoTopkRouter in
// huggingface/transformers#51575):
//  1. logits = W_router @ x (row-major [numExperts, hiddenSize])
//  2. scores = sigmoid(logits)
//  3. top-k indices selected on scores + e_score_correction_bias
//  4. weights gathered from un-biased scores
//  5. weights = (weights / (sum(weights) + 1e-20)) * routedScalingFactor
//
// If eScoreCorrectionBias is nil, zero bias is assumed. If routedScalingFactor <= 0,
// ErgoDefaultRoutedScalingFactor (2.8284271247461903) is used.
func ErgoSigmoidTopKRoute(
	x, wRouter, eScoreCorrectionBias []float32,
	numExperts, topK int,
	routedScalingFactor float32,
) (ErgoMoERouteResult, error) {
	if numExperts <= 0 {
		return ErgoMoERouteResult{}, fmt.Errorf("ergo moe: numExperts must be positive, got %d", numExperts)
	}
	hiddenSize := len(x)
	if hiddenSize == 0 {
		return ErgoMoERouteResult{}, fmt.Errorf("ergo moe: input x must be nonempty")
	}
	if len(wRouter) < numExperts*hiddenSize {
		return ErgoMoERouteResult{}, fmt.Errorf("ergo moe: wRouter length %d < numExperts*hiddenSize %d", len(wRouter), numExperts*hiddenSize)
	}

	logits := make([]float32, numExperts)
	for e := 0; e < numExperts; e++ {
		row := wRouter[e*hiddenSize : (e+1)*hiddenSize]
		var dot float32
		for j := 0; j < hiddenSize; j++ {
			dot += row[j] * x[j]
		}
		logits[e] = dot
	}
	return ErgoSigmoidTopKRouteLogits(logits, eScoreCorrectionBias, topK, routedScalingFactor)
}

// ErgoSigmoidTopKRouteLogits performs sigmoid_topk routing directly from
// precomputed router logits.
func ErgoSigmoidTopKRouteLogits(
	logits, eScoreCorrectionBias []float32,
	topK int,
	routedScalingFactor float32,
) (ErgoMoERouteResult, error) {
	numExperts := len(logits)
	if numExperts == 0 {
		return ErgoMoERouteResult{}, fmt.Errorf("ergo moe: logits must be nonempty")
	}
	if topK <= 0 {
		return ErgoMoERouteResult{}, fmt.Errorf("ergo moe: topK must be positive, got %d", topK)
	}
	if eScoreCorrectionBias != nil && len(eScoreCorrectionBias) != numExperts {
		return ErgoMoERouteResult{}, fmt.Errorf("ergo moe: eScoreCorrectionBias length %d != numExperts %d", len(eScoreCorrectionBias), numExperts)
	}
	if routedScalingFactor <= 0 {
		routedScalingFactor = ErgoDefaultRoutedScalingFactor
	}

	type candidate struct {
		idx         int
		score       float32
		biasedScore float32
	}

	cands := make([]candidate, numExperts)
	for e := 0; e < numExperts; e++ {
		score := float32(1.0 / (1.0 + math.Exp(-float64(logits[e]))))
		biased := score
		if eScoreCorrectionBias != nil {
			biased += eScoreCorrectionBias[e]
		}
		cands[e] = candidate{
			idx:         e,
			score:       score,
			biasedScore: biased,
		}
	}

	sort.Slice(cands, func(i, j int) bool {
		if cands[i].biasedScore == cands[j].biasedScore {
			return cands[i].idx < cands[j].idx
		}
		return cands[i].biasedScore > cands[j].biasedScore
	})

	k := min(topK, numExperts)
	res := ErgoMoERouteResult{
		ExpertIndices: make([]int, k),
		Weights:       make([]float32, k),
	}

	var sumWeights float64
	for i := 0; i < k; i++ {
		res.ExpertIndices[i] = cands[i].idx
		w := cands[i].score
		res.Weights[i] = w
		sumWeights += float64(w)
	}

	denom := sumWeights + ergoRouterNormEps
	scale := float64(routedScalingFactor) / denom
	for i := 0; i < k; i++ {
		res.Weights[i] = float32(float64(res.Weights[i]) * scale)
	}

	return res, nil
}

// ErgoExpertOutputRMSNorm applies per-expert output RMSNorm (ErgoExpertNorm)
// to an expert's output vector before weighted accumulation.
//
// If eps <= 0, ErgoDefaultRMSNormEps (1e-12) is used.
func ErgoExpertOutputRMSNorm(expertOut, normWeight []float32, eps float32) ([]float32, error) {
	if len(expertOut) == 0 {
		return nil, fmt.Errorf("ergo moe: expertOut must be nonempty")
	}
	if len(normWeight) < len(expertOut) {
		return nil, fmt.Errorf("ergo moe: normWeight length %d < expertOut length %d", len(normWeight), len(expertOut))
	}
	if eps <= 0 {
		eps = ErgoDefaultRMSNormEps
	}
	return norm.SerialRMSNorm(expertOut, normWeight, eps), nil
}

// ErgoMoELayerParams holds the weights and hyperparameters for a single-token
// host reference forward pass of an Amazon Ergo MoE layer.
//
// All projection matrices are row-major [outDim, inDim].
type ErgoMoELayerParams struct {
	HiddenSize             int
	NumExperts             int
	TopK                   int
	MoEIntermediateSize    int
	SharedIntermediateSize int
	RoutedScalingFactor    float32
	RMSNormEps             float32

	WRouter              []float32
	EScoreCorrectionBias []float32

	// Per-expert weights: len == NumExperts.
	ExpertUpProj            [][]float32 // each [MoEIntermediateSize, HiddenSize]
	ExpertDownProj          [][]float32 // each [HiddenSize, MoEIntermediateSize]
	ExpertOutputNormWeights [][]float32 // optional; if non-empty, len == NumExperts, each [HiddenSize]

	// Shared expert weights (when SharedIntermediateSize > 0).
	SharedUpProj     []float32 // [SharedIntermediateSize, HiddenSize]
	SharedDownProj   []float32 // [HiddenSize, SharedIntermediateSize]
	SharedNormWeight []float32 // optional [HiddenSize]; applied when non-empty
}

// ErgoMoELayerForward computes the host reference forward pass for one token
// through an Amazon Ergo MoE layer:
//  1. Route x via ErgoSigmoidTopKRoute.
//  2. For each selected expert e: W_down[e] @ ReLU2(W_up[e] @ x), apply
//     ErgoExpertOutputRMSNorm (when ExpertOutputNormWeights is provided), and
//     accumulate with ffn.AddScaled using the unbiased normalized router weight.
//  3. If SharedIntermediateSize > 0, evaluate the shared non-gated ReLU^2 FFN
//     (plus optional RMSNorm when SharedNormWeight is provided) and add it.
func ErgoMoELayerForward(x []float32, p ErgoMoELayerParams) ([]float32, error) {
	if p.HiddenSize <= 0 {
		return nil, fmt.Errorf("ergo moe: HiddenSize must be positive, got %d", p.HiddenSize)
	}
	if len(x) != p.HiddenSize {
		return nil, fmt.Errorf("ergo moe: x length %d != HiddenSize %d", len(x), p.HiddenSize)
	}
	if p.NumExperts <= 0 {
		return nil, fmt.Errorf("ergo moe: NumExperts must be positive, got %d", p.NumExperts)
	}
	if len(p.ExpertUpProj) != p.NumExperts || len(p.ExpertDownProj) != p.NumExperts {
		return nil, fmt.Errorf("ergo moe: expert projection slices must have length %d", p.NumExperts)
	}
	if len(p.ExpertOutputNormWeights) != 0 && len(p.ExpertOutputNormWeights) != p.NumExperts {
		return nil, fmt.Errorf("ergo moe: ExpertOutputNormWeights length %d != NumExperts %d", len(p.ExpertOutputNormWeights), p.NumExperts)
	}

	eps := p.RMSNormEps
	if eps <= 0 {
		eps = ErgoDefaultRMSNormEps
	}

	route, err := ErgoSigmoidTopKRoute(
		x,
		p.WRouter,
		p.EScoreCorrectionBias,
		p.NumExperts,
		p.TopK,
		p.RoutedScalingFactor,
	)
	if err != nil {
		return nil, err
	}

	out := make([]float32, p.HiddenSize)
	for i, expertIdx := range route.ExpertIndices {
		expertOut, err := ffn.NonGatedReLU2Forward(
			x,
			p.ExpertUpProj[expertIdx],
			p.ExpertDownProj[expertIdx],
			p.HiddenSize,
			p.MoEIntermediateSize,
			p.HiddenSize,
		)
		if err != nil {
			return nil, fmt.Errorf("ergo moe: expert %d forward: %w", expertIdx, err)
		}
		if len(p.ExpertOutputNormWeights) > 0 {
			expertOut, err = ErgoExpertOutputRMSNorm(expertOut, p.ExpertOutputNormWeights[expertIdx], eps)
			if err != nil {
				return nil, fmt.Errorf("ergo moe: expert %d norm: %w", expertIdx, err)
			}
		}
		if err := ffn.AddScaled(out, expertOut, route.Weights[i]); err != nil {
			return nil, fmt.Errorf("ergo moe: expert %d accumulate: %w", expertIdx, err)
		}
	}

	if p.SharedIntermediateSize > 0 {
		sharedOut, err := ffn.NonGatedReLU2Forward(
			x,
			p.SharedUpProj,
			p.SharedDownProj,
			p.HiddenSize,
			p.SharedIntermediateSize,
			p.HiddenSize,
		)
		if err != nil {
			return nil, fmt.Errorf("ergo moe: shared expert forward: %w", err)
		}
		if len(p.SharedNormWeight) > 0 {
			if len(p.SharedNormWeight) < p.HiddenSize {
				return nil, fmt.Errorf("ergo moe: SharedNormWeight length %d < HiddenSize %d", len(p.SharedNormWeight), p.HiddenSize)
			}
			sharedOut = norm.SerialRMSNorm(sharedOut, p.SharedNormWeight, eps)
		}
		if err := ffn.AddScaled(out, sharedOut, 1.0); err != nil {
			return nil, fmt.Errorf("ergo moe: shared expert accumulate: %w", err)
		}
	}

	return out, nil
}
