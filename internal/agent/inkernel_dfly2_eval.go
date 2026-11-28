// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"fmt"
	"math"
)

const defaultDFly2DPACEGamma = 0.9

// DFly2DPACEPositionWeights computes monotonically non-increasing D-PACE
// position weights for a block of size blockSize with survival factor gamma in [0, 1].
// Each position weight is the suffix sum of prefix survival products sum_{j=i}^{B-1} gamma^(j+1).
func DFly2DPACEPositionWeights(blockSize int, gamma float64) ([]float64, error) {
	if blockSize <= 0 {
		return nil, fmt.Errorf("dfly2 eval: blockSize must be > 0, got %d", blockSize)
	}
	if math.IsNaN(gamma) || gamma < 0 || gamma > 1 {
		return nil, fmt.Errorf("dfly2 eval: gamma must be in [0, 1], got %v", gamma)
	}

	prefix := make([]float64, blockSize)
	prod := 1.0
	for i := 0; i < blockSize; i++ {
		prod *= gamma
		prefix[i] = prod
	}

	weights := make([]float64, blockSize)
	acc := 0.0
	for i := blockSize - 1; i >= 0; i-- {
		acc += prefix[i]
		weights[i] = acc
	}
	return weights, nil
}

// DFly2DPACEPositionWeightsFromConfidences computes D-PACE position weights
// from per-position draft confidences in [0, 1] and smoothing factor alpha in [0, 1].
func DFly2DPACEPositionWeightsFromConfidences(confidences []float64, alpha float64) ([]float64, error) {
	if math.IsNaN(alpha) || alpha < 0 || alpha > 1 {
		return nil, fmt.Errorf("dfly2 eval: alpha must be in [0, 1], got %v", alpha)
	}
	if len(confidences) == 0 {
		return []float64{}, nil
	}

	prefix := make([]float64, len(confidences))
	prod := 1.0
	for i, c := range confidences {
		if math.IsNaN(c) || c < 0 || c > 1 {
			return nil, fmt.Errorf("dfly2 eval: confidence[%d]=%v must be in [0, 1]", i, c)
		}
		smoothed := (1.0-alpha)*c + alpha
		prod *= smoothed
		prefix[i] = prod
	}

	weights := make([]float64, len(confidences))
	acc := 0.0
	for i := len(confidences) - 1; i >= 0; i-- {
		acc += prefix[i]
		weights[i] = acc
	}
	return weights, nil
}

// DFly2OPDExpectedAcceptLength computes prefix survival probabilities
// prod_{j=0..i} a_j via -expm1(cumsum(log(a))) and the expected token yield
// per verify step (1 + sum_i survival_i).
func DFly2OPDExpectedAcceptLength(acceptProbs []float64) (expectedTau float64, survival []float64, err error) {
	if len(acceptProbs) == 0 {
		return 1.0, []float64{}, nil
	}
	survival = make([]float64, len(acceptProbs))
	cumLog := 0.0
	expectedDraft := 0.0
	zeroed := false

	for i, a := range acceptProbs {
		if math.IsNaN(a) || a < 0 || a > 1 {
			return 0, nil, fmt.Errorf("dfly2 eval: acceptProbs[%d]=%v must be in [0, 1]", i, a)
		}
		if zeroed || a == 0 {
			zeroed = true
			survival[i] = 0
			continue
		}
		cumLog += math.Log(a)
		// 1 - prod a_j = -expm1(sum log a_j) preserves precision when a_j is near 1.
		oneMinusSurv := -math.Expm1(cumLog)
		surv := 1.0 - oneMinusSurv
		if surv < 0 {
			surv = 0
		}
		survival[i] = surv
		expectedDraft += surv
	}

	return 1.0 + expectedDraft, survival, nil
}

// DFly2DPACEWeightedAcceptance returns the normalized D-PACE weighted acceptance
// score in [0, 1] for acceptedPrefix accepted tokens out of blockSize.
func DFly2DPACEWeightedAcceptance(acceptedPrefix, blockSize int, gamma float64) float64 {
	if acceptedPrefix <= 0 || blockSize <= 0 {
		return 0
	}
	weights, err := DFly2DPACEPositionWeights(blockSize, gamma)
	if err != nil {
		return 0
	}
	if acceptedPrefix > blockSize {
		acceptedPrefix = blockSize
	}

	var total, acceptedSum float64
	for i, w := range weights {
		total += w
		if i < acceptedPrefix {
			acceptedSum += w
		}
	}
	if total <= 0 {
		return 0
	}
	return acceptedSum / total
}

// EvalStats returns a snapshot of the runtime's speculative acceptance and
// D-PACE/OPD evaluation metrics.
func (r *DFly2DrafterRuntime) EvalStats() (DFly2AcceptanceStats, error) {
	if r == nil {
		return DFly2AcceptanceStats{}, errors.New("dfly2 eval: runtime not initialized")
	}
	return r.Stats(), nil
}
