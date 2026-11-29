package rsiloop

import "math"

// EvalWorldSplit separates recorded worlds into selection and held-out sets.
type EvalWorldSplit struct {
	Train []ReplayResult
	Held  []ReplayResult
}

// ScoreObjective computes V(beta) = bestScore - beta*work + parallelUtil for one world.
func ScoreObjective(r ReplayResult, beta, parallelWeight float64) float64 {
	util := 0.0
	if r.EffectiveRounds > 0 {
		util = float64(r.RevealedCount) / float64(r.EffectiveRounds)
	}
	return r.BestScore - beta*float64(r.RevealedCount) + parallelWeight*util
}

// SweepBetaAUC integrates ScoreObjective across beta in [0, 1] using
// trapezoidal rule over steps+1 grid points and subtracts parallel penalty.
func SweepBetaAUC(results []ReplayResult, steps int, parallelLambda float64) float64 {
	if len(results) == 0 || steps <= 0 {
		return 0
	}
	meanAt := func(beta float64) float64 {
		sum := 0.0
		penalty := 0.0
		for _, r := range results {
			sum += ScoreObjective(r, beta, 0)
			if r.RevealedCount > 0 {
				penalty += float64(r.EffectiveRounds) / float64(r.RevealedCount)
			}
		}
		n := float64(len(results))
		return (sum / n) - parallelLambda*(penalty/n)
	}
	auc := 0.0
	h := 1.0 / float64(steps)
	prev := meanAt(0)
	for i := 1; i <= steps; i++ {
		cur := meanAt(float64(i) * h)
		auc += 0.5 * (prev + cur) * h
		prev = cur
	}
	return auc
}

// SelectPolicyWithHeldOut picks the best policy from candidates (always
// including incumbent at index 0). A candidate that increases mean revealed work
// over incumbent is rejected unless its held-out best score strictly improves.
func SelectPolicyWithHeldOut(incumbent EvalWorldSplit, candidates []EvalWorldSplit, parallelLambda float64) int {
	bestIdx := -1
	bestScore := math.Inf(-1)

	incTrain := SweepBetaAUC(incumbent.Train, 10, parallelLambda)
	incHeldScore, incHeldWork := meanScoreAndWork(incumbent.Held)
	bestScore = incTrain

	for i, c := range candidates {
		candTrain := SweepBetaAUC(c.Train, 10, parallelLambda)
		candHeldScore, candHeldWork := meanScoreAndWork(c.Held)
		// Guard against work-increasing policies without held-out quality gain.
		if candHeldWork > incHeldWork && candHeldScore <= incHeldScore {
			continue
		}
		if candTrain > bestScore {
			bestScore = candTrain
			bestIdx = i
		}
	}
	return bestIdx
}

func meanScoreAndWork(results []ReplayResult) (float64, float64) {
	if len(results) == 0 {
		return 0, 0
	}
	var s, w float64
	for _, r := range results {
		s += r.BestScore
		w += float64(r.RevealedCount)
	}
	n := float64(len(results))
	return s / n, w / n
}
