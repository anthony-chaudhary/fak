package quantmatrix

import (
	"fmt"
	"math"
	"sort"
)

// MidpathSample records quantization damage (e.g., KL divergence) measured at
// an interpolation fraction alpha in [0, 1] between unquantized (0) and quantized (1).
type MidpathSample struct {
	Alpha float64
	Loss  float64
}

// FormatCandidateInput describes one candidate quantization format and its midpath samples.
type FormatCandidateInput struct {
	Format        string
	BitsPerWeight float64
	Samples       []MidpathSample
}

// FormatCandidateScore holds the monotonicity-clamped midpath and integrated Shapley score.
type FormatCandidateScore struct {
	Format         string
	BitsPerWeight  float64
	ShapleyScore   float64
	DamagePerBit   float64
	ClampedSamples []MidpathSample
}

// ClampMonotonicMidpath sorts samples by Alpha ascending, clamps negative losses to 0,
// and enforces non-decreasing monotonicity along the path from alpha=0 to alpha=1.
func ClampMonotonicMidpath(samples []MidpathSample) ([]MidpathSample, error) {
	if len(samples) == 0 {
		return nil, fmt.Errorf("quantmatrix: empty midpath samples")
	}
	cp := make([]MidpathSample, len(samples))
	for i, s := range samples {
		if math.IsNaN(s.Alpha) || math.IsInf(s.Alpha, 0) || s.Alpha < 0 || s.Alpha > 1 {
			return nil, fmt.Errorf("quantmatrix: alpha must be in [0, 1], got %v", s.Alpha)
		}
		if math.IsNaN(s.Loss) || math.IsInf(s.Loss, 0) {
			return nil, fmt.Errorf("quantmatrix: non-finite loss at alpha=%v", s.Alpha)
		}
		loss := s.Loss
		if loss < 0 {
			loss = 0
		}
		cp[i] = MidpathSample{Alpha: s.Alpha, Loss: loss}
	}
	sort.Slice(cp, func(i, j int) bool {
		return cp[i].Alpha < cp[j].Alpha
	})

	// Deduplicate identical alpha by taking the maximum loss, then enforce monotonicity.
	dedup := make([]MidpathSample, 0, len(cp))
	for _, s := range cp {
		if len(dedup) > 0 && math.Abs(dedup[len(dedup)-1].Alpha-s.Alpha) < 1e-12 {
			if s.Loss > dedup[len(dedup)-1].Loss {
				dedup[len(dedup)-1].Loss = s.Loss
			}
			continue
		}
		dedup = append(dedup, s)
	}
	for i := 1; i < len(dedup); i++ {
		if dedup[i].Loss < dedup[i-1].Loss {
			dedup[i].Loss = dedup[i-1].Loss
		}
	}
	return dedup, nil
}

// ScoreShapleyMidpath computes the Aumann-Shapley midpath integral over [0, 1]
// after monotonicity clamping. If alpha=0 is absent, it prepends (0, 0) so the
// unquantized origin anchors the trapezoidal integration.
func ScoreShapleyMidpath(samples []MidpathSample) (float64, []MidpathSample, error) {
	clamped, err := ClampMonotonicMidpath(samples)
	if err != nil {
		return 0, nil, err
	}
	if clamped[0].Alpha > 0 {
		clamped = append([]MidpathSample{{Alpha: 0, Loss: 0}}, clamped...)
	}
	if len(clamped) == 1 {
		return clamped[0].Loss, clamped, nil
	}
	integral := 0.0
	for i := 1; i < len(clamped); i++ {
		dx := clamped[i].Alpha - clamped[i-1].Alpha
		integral += 0.5 * (clamped[i-1].Loss + clamped[i].Loss) * dx
	}
	// Extend flat to alpha=1 if the caller stopped short.
	if clamped[len(clamped)-1].Alpha < 1.0 {
		dx := 1.0 - clamped[len(clamped)-1].Alpha
		integral += clamped[len(clamped)-1].Loss * dx
	}
	return integral, clamped, nil
}

// RankFormatsByShapley scores and sorts candidate formats by ascending ShapleyScore
// (lowest quantization damage first).
func RankFormatsByShapley(candidates []FormatCandidateInput) ([]FormatCandidateScore, error) {
	if len(candidates) == 0 {
		return nil, fmt.Errorf("quantmatrix: empty format candidates")
	}
	out := make([]FormatCandidateScore, 0, len(candidates))
	for _, c := range candidates {
		if c.Format == "" {
			return nil, fmt.Errorf("quantmatrix: candidate format name required")
		}
		if c.BitsPerWeight <= 0 || math.IsNaN(c.BitsPerWeight) || math.IsInf(c.BitsPerWeight, 0) {
			return nil, fmt.Errorf("quantmatrix: invalid bits per weight %v for %s", c.BitsPerWeight, c.Format)
		}
		score, clamped, err := ScoreShapleyMidpath(c.Samples)
		if err != nil {
			return nil, err
		}
		out = append(out, FormatCandidateScore{
			Format:         c.Format,
			BitsPerWeight:  c.BitsPerWeight,
			ShapleyScore:   score,
			DamagePerBit:   score / c.BitsPerWeight,
			ClampedSamples: clamped,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if math.Abs(out[i].ShapleyScore-out[j].ShapleyScore) > 1e-12 {
			return out[i].ShapleyScore < out[j].ShapleyScore
		}
		return out[i].BitsPerWeight < out[j].BitsPerWeight
	})
	return out, nil
}

// AllocateFormatsUnderBudget selects one format index per layer to minimize total
// ShapleyScore subject to average BitsPerWeight <= maxAvgBits using greedy
// marginal-damage-reduction per extra bit.
func AllocateFormatsUnderBudget(layerCandidates [][]FormatCandidateScore, maxAvgBits float64) ([]int, float64, error) {
	n := len(layerCandidates)
	if n == 0 {
		return nil, 0, fmt.Errorf("quantmatrix: empty layers")
	}
	if maxAvgBits <= 0 {
		return nil, 0, fmt.Errorf("quantmatrix: maxAvgBits must be positive, got %v", maxAvgBits)
	}

	// Start each layer at its lowest-bit candidate.
	chosen := make([]int, n)
	totalBits := 0.0
	for i, cands := range layerCandidates {
		if len(cands) == 0 {
			return nil, 0, fmt.Errorf("quantmatrix: layer %d has no candidates", i)
		}
		minIdx := 0
		for j := 1; j < len(cands); j++ {
			if cands[j].BitsPerWeight < cands[minIdx].BitsPerWeight {
				minIdx = j
			}
		}
		chosen[i] = minIdx
		totalBits += cands[minIdx].BitsPerWeight
	}
	budget := maxAvgBits * float64(n)
	if totalBits > budget+1e-12 {
		return nil, 0, fmt.Errorf("quantmatrix: minimum possible avg bits %v exceeds budget %v", totalBits/float64(n), maxAvgBits)
	}

	// Greedily upgrade the layer with the largest damage reduction per extra bit.
	for {
		bestLayer := -1
		bestCand := -1
		bestGainPerBit := 0.0
		for i, cands := range layerCandidates {
			cur := cands[chosen[i]]
			for j, cand := range cands {
				dBits := cand.BitsPerWeight - cur.BitsPerWeight
				if dBits <= 1e-12 || totalBits+dBits > budget+1e-12 {
					continue
				}
				dLoss := cur.ShapleyScore - cand.ShapleyScore
				if dLoss <= 0 {
					continue
				}
				ratio := dLoss / dBits
				if ratio > bestGainPerBit {
					bestGainPerBit = ratio
					bestLayer = i
					bestCand = j
				}
			}
		}
		if bestLayer < 0 {
			break
		}
		totalBits += layerCandidates[bestLayer][bestCand].BitsPerWeight - layerCandidates[bestLayer][chosen[bestLayer]].BitsPerWeight
		chosen[bestLayer] = bestCand
	}

	totalScore := 0.0
	for i, idx := range chosen {
		totalScore += layerCandidates[i][idx].ShapleyScore
	}
	return chosen, totalScore, nil
}
