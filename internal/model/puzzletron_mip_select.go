package model

import (
	"errors"
	"math"
	"sort"
)

var (
	// ErrPuzzletronInvalidInput refuses empty layer libraries, empty candidate sets, or invalid costs.
	ErrPuzzletronInvalidInput = errors.New("model: invalid puzzletron subblock library or constraints")
	// ErrPuzzletronInfeasible refuses budgets where no per-layer subblock combination satisfies constraints.
	ErrPuzzletronInfeasible = errors.New("model: puzzletron MIP selection infeasible under param/accuracy constraints")
)

// PuzzletronSubblockCandidate describes one scored replacement variant for a layer.
type PuzzletronSubblockCandidate struct {
	SubblockID  string
	Params      int64
	QualityLoss float64
}

// PuzzletronConstraints bounds the global per-layer subblock selection.
type PuzzletronConstraints struct {
	MaxParams             int64
	MaxQualityLoss        float64
	EnforceMaxQualityLoss bool
}

// PuzzletronSelectionPlan is the realized per-layer subblock configuration
// selected by the MIP solver.
type PuzzletronSelectionPlan struct {
	Choices          []PuzzletronSubblockCandidate
	TotalParams      int64
	TotalQualityLoss float64
	BaselineParams   int64
	SavedParams      int64
}

// SelectPuzzletronSubblocks solves the per-layer 0-1 multiple-choice knapsack /
// MIP problem to pick one subblock candidate per layer, minimizing total
// QualityLoss subject to TotalParams <= MaxParams (and optional MaxQualityLoss).
func SelectPuzzletronSubblocks(layers [][]PuzzletronSubblockCandidate, constraints PuzzletronConstraints) (PuzzletronSelectionPlan, error) {
	if len(layers) == 0 || constraints.MaxParams < 0 {
		return PuzzletronSelectionPlan{}, ErrPuzzletronInvalidInput
	}
	if constraints.EnforceMaxQualityLoss && (math.IsNaN(constraints.MaxQualityLoss) || math.IsInf(constraints.MaxQualityLoss, 0) || constraints.MaxQualityLoss < 0) {
		return PuzzletronSelectionPlan{}, ErrPuzzletronInvalidInput
	}

	var baselineParams int64
	pruned := make([][]PuzzletronSubblockCandidate, len(layers))
	for l, cands := range layers {
		if len(cands) == 0 {
			return PuzzletronSelectionPlan{}, ErrPuzzletronInvalidInput
		}
		var layerMaxParams int64
		for _, c := range cands {
			if c.SubblockID == "" || c.Params < 0 || math.IsNaN(c.QualityLoss) || math.IsInf(c.QualityLoss, 0) || c.QualityLoss < 0 {
				return PuzzletronSelectionPlan{}, ErrPuzzletronInvalidInput
			}
			if c.Params > layerMaxParams {
				layerMaxParams = c.Params
			}
		}
		baselineParams += layerMaxParams
		pruned[l] = paretoFilterSubblocks(cands)
	}

	n := len(pruned)
	suffixMinParams := make([]int64, n+1)
	suffixMinLoss := make([]float64, n+1)
	for l := n - 1; l >= 0; l-- {
		minP := pruned[l][0].Params
		minL := pruned[l][0].QualityLoss
		for _, c := range pruned[l][1:] {
			if c.Params < minP {
				minP = c.Params
			}
			if c.QualityLoss < minL {
				minL = c.QualityLoss
			}
		}
		suffixMinParams[l] = suffixMinParams[l+1] + minP
		suffixMinLoss[l] = suffixMinLoss[l+1] + minL
	}

	if suffixMinParams[0] > constraints.MaxParams {
		return PuzzletronSelectionPlan{}, ErrPuzzletronInfeasible
	}
	if constraints.EnforceMaxQualityLoss && suffixMinLoss[0] > constraints.MaxQualityLoss {
		return PuzzletronSelectionPlan{}, ErrPuzzletronInfeasible
	}

	bestLoss := math.Inf(1)
	if constraints.EnforceMaxQualityLoss {
		bestLoss = constraints.MaxQualityLoss
	}
	var bestParams int64
	bestChoices := make([]PuzzletronSubblockCandidate, n)
	found := false
	curChoices := make([]PuzzletronSubblockCandidate, n)

	var dfs func(layer int, curParams int64, curLoss float64)
	dfs = func(layer int, curParams int64, curLoss float64) {
		if layer == n {
			if !found || curLoss < bestLoss || (curLoss == bestLoss && curParams < bestParams) {
				found = true
				bestLoss = curLoss
				bestParams = curParams
				copy(bestChoices, curChoices)
			}
			return
		}
		for _, cand := range pruned[layer] {
			nextParams := curParams + cand.Params
			if nextParams+suffixMinParams[layer+1] > constraints.MaxParams {
				continue
			}
			nextLoss := curLoss + cand.QualityLoss
			if found && nextLoss+suffixMinLoss[layer+1] > bestLoss {
				continue
			}
			if !found && constraints.EnforceMaxQualityLoss && nextLoss+suffixMinLoss[layer+1] > constraints.MaxQualityLoss {
				continue
			}
			curChoices[layer] = cand
			dfs(layer+1, nextParams, nextLoss)
		}
	}

	dfs(0, 0, 0)
	if !found {
		return PuzzletronSelectionPlan{}, ErrPuzzletronInfeasible
	}

	return PuzzletronSelectionPlan{
		Choices:          bestChoices,
		TotalParams:      bestParams,
		TotalQualityLoss: bestLoss,
		BaselineParams:   baselineParams,
		SavedParams:      baselineParams - bestParams,
	}, nil
}

// paretoFilterSubblocks removes dominated candidates and orders survivors by
// ascending QualityLoss (then ascending Params) so branch-and-bound finds tight
// incumbents immediately.
func paretoFilterSubblocks(cands []PuzzletronSubblockCandidate) []PuzzletronSubblockCandidate {
	sorted := make([]PuzzletronSubblockCandidate, len(cands))
	copy(sorted, cands)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].QualityLoss != sorted[j].QualityLoss {
			return sorted[i].QualityLoss < sorted[j].QualityLoss
		}
		return sorted[i].Params < sorted[j].Params
	})
	out := make([]PuzzletronSubblockCandidate, 0, len(sorted))
	minParamsSeen := int64(math.MaxInt64)
	for _, c := range sorted {
		// Because QualityLoss is non-decreasing, any candidate with Params >= minParamsSeen
		// is dominated by an earlier candidate with <= QualityLoss and <= Params.
		if c.Params < minParamsSeen {
			out = append(out, c)
			minParamsSeen = c.Params
		}
	}
	return out
}
