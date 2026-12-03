package quantmatrix

import (
	"fmt"
	"math"
	"sort"
)

// KVCandidate describes one quantization option for a KV cache layer.
type KVCandidate struct {
	Name        string
	Sensitivity float64
	Cost        float64
}

// KVLayerSpec defines the candidate quantization choices for one KV cache layer.
type KVLayerSpec struct {
	LayerName  string
	Candidates []KVCandidate
}

// KVKnapsackSolution holds the selected candidate per layer under the cost budget.
type KVKnapsackSolution struct {
	Choices          []int
	Selected         []KVCandidate
	TotalSensitivity float64
	TotalCost        float64
	Exact            bool
}

type indexedKVCandidate struct {
	origIdx int
	cand    KVCandidate
}

// SolveKVSensitivityKnapsack solves the multiple-choice knapsack problem:
// pick one candidate per layer minimizing sum(Sensitivity) subject to sum(Cost) <= budget.
func SolveKVSensitivityKnapsack(layers []KVLayerSpec, budget float64) (*KVKnapsackSolution, error) {
	if len(layers) == 0 {
		return nil, fmt.Errorf("quantmatrix: layers must not be empty")
	}
	if math.IsNaN(budget) || math.IsInf(budget, 0) || budget < 0 {
		return nil, fmt.Errorf("quantmatrix: invalid budget %v", budget)
	}

	n := len(layers)
	pruned := make([][]indexedKVCandidate, n)
	minCostSum := 0.0
	for i, layer := range layers {
		if len(layer.Candidates) == 0 {
			return nil, fmt.Errorf("quantmatrix: layer %d (%s) has no candidates", i, layer.LayerName)
		}
		cands := make([]indexedKVCandidate, len(layer.Candidates))
		for j, c := range layer.Candidates {
			if math.IsNaN(c.Sensitivity) || math.IsInf(c.Sensitivity, 0) || c.Sensitivity < 0 {
				return nil, fmt.Errorf("quantmatrix: layer %d candidate %d has invalid sensitivity %v", i, j, c.Sensitivity)
			}
			if math.IsNaN(c.Cost) || math.IsInf(c.Cost, 0) || c.Cost < 0 {
				return nil, fmt.Errorf("quantmatrix: layer %d candidate %d has invalid cost %v", i, j, c.Cost)
			}
			cands[j] = indexedKVCandidate{origIdx: j, cand: c}
		}
		// Sort by ascending cost, then ascending sensitivity.
		sort.Slice(cands, func(a, b int) bool {
			if cands[a].cand.Cost != cands[b].cand.Cost {
				return cands[a].cand.Cost < cands[b].cand.Cost
			}
			if cands[a].cand.Sensitivity != cands[b].cand.Sensitivity {
				return cands[a].cand.Sensitivity < cands[b].cand.Sensitivity
			}
			return cands[a].origIdx < cands[b].origIdx
		})
		// Keep only Pareto-undominated candidates (strictly decreasing sensitivity as cost increases).
		var pareto []indexedKVCandidate
		bestSens := math.Inf(1)
		for _, ic := range cands {
			if ic.cand.Sensitivity < bestSens {
				pareto = append(pareto, ic)
				bestSens = ic.cand.Sensitivity
			}
		}
		pruned[i] = pareto
		minCostSum += pareto[0].cand.Cost
	}

	if minCostSum > budget+1e-12 {
		return nil, fmt.Errorf("quantmatrix: budget %v below minimum feasible cost %v", budget, minCostSum)
	}

	// Suffix lower bounds for branch-and-bound pruning.
	suffixMinSens := make([]float64, n+1)
	suffixMinCost := make([]float64, n+1)
	for i := n - 1; i >= 0; i-- {
		last := pruned[i][len(pruned[i])-1]
		first := pruned[i][0]
		suffixMinSens[i] = suffixMinSens[i+1] + last.cand.Sensitivity
		suffixMinCost[i] = suffixMinCost[i+1] + first.cand.Cost
	}

	// Greedy MCKP warm-start: start from lowest-cost choice per layer and
	// iteratively apply the steepest sensitivity reduction per unit extra cost.
	bestChoices := make([]int, n)
	curPrunedIdx := make([]int, n)
	curCost := minCostSum
	curSens := 0.0
	for i := 0; i < n; i++ {
		curSens += pruned[i][0].cand.Sensitivity
	}
	for {
		bestLayer := -1
		bestNextIdx := -1
		bestSlope := 0.0
		for i := 0; i < n; i++ {
			idx := curPrunedIdx[i]
			if idx+1 >= len(pruned[i]) {
				continue
			}
			cur := pruned[i][idx].cand
			for next := idx + 1; next < len(pruned[i]); next++ {
				cand := pruned[i][next].cand
				dc := cand.Cost - cur.Cost
				if curCost+dc > budget+1e-12 || dc <= 0 {
					continue
				}
				slope := (cur.Sensitivity - cand.Sensitivity) / dc
				if slope > bestSlope {
					bestSlope = slope
					bestLayer = i
					bestNextIdx = next
				}
			}
		}
		if bestLayer < 0 {
			break
		}
		prev := pruned[bestLayer][curPrunedIdx[bestLayer]].cand
		next := pruned[bestLayer][bestNextIdx].cand
		curCost += next.Cost - prev.Cost
		curSens += next.Sensitivity - prev.Sensitivity
		curPrunedIdx[bestLayer] = bestNextIdx
	}

	bestSens := curSens
	bestCost := curCost
	for i := 0; i < n; i++ {
		bestChoices[i] = curPrunedIdx[i]
	}

	// Exact branch-and-bound with node budget to guarantee termination on large inputs.
	const maxNodes = 250000
	nodes := 0
	aborted := false
	workChoices := make([]int, n)

	var dfs func(layer int, accSens, accCost float64)
	dfs = func(layer int, accSens, accCost float64) {
		if aborted {
			return
		}
		nodes++
		if nodes > maxNodes {
			aborted = true
			return
		}
		if layer == n {
			if accSens < bestSens-1e-12 || (math.Abs(accSens-bestSens) <= 1e-12 && accCost < bestCost) {
				bestSens = accSens
				bestCost = accCost
				copy(bestChoices, workChoices)
			}
			return
		}
		if accSens+suffixMinSens[layer] >= bestSens-1e-12 {
			return
		}
		if accCost+suffixMinCost[layer] > budget+1e-12 {
			return
		}
		// Explore higher-accuracy (lower-sensitivity) candidates first to tighten UB quickly.
		cands := pruned[layer]
		for j := len(cands) - 1; j >= 0; j-- {
			nextCost := accCost + cands[j].cand.Cost
			if nextCost+suffixMinCost[layer+1] > budget+1e-12 {
				continue
			}
			workChoices[layer] = j
			dfs(layer+1, accSens+cands[j].cand.Sensitivity, nextCost)
			if aborted {
				return
			}
		}
	}
	dfs(0, 0, 0)

	origChoices := make([]int, n)
	selected := make([]KVCandidate, n)
	for i := 0; i < n; i++ {
		ic := pruned[i][bestChoices[i]]
		origChoices[i] = ic.origIdx
		selected[i] = ic.cand
	}
	return &KVKnapsackSolution{
		Choices:          origChoices,
		Selected:         selected,
		TotalSensitivity: bestSens,
		TotalCost:        bestCost,
		Exact:            !aborted,
	}, nil
}
