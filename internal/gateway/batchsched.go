package gateway

import "sort"

const rectPrefillTokenCeiling = 512

type BatchPolicy struct {
	MaxBatch       int
	MaxPadOverhead float64
	MaxPromptLen   int
}

func DefaultBatchPolicy() BatchPolicy {
	return BatchPolicy{
		MaxBatch:       32,
		MaxPadOverhead: 0.10,
		MaxPromptLen:   rectPrefillTokenCeiling,
	}
}

func (p BatchPolicy) DynamicBatchSize(pending int) int {
	limit := p.MaxBatch
	if limit < 1 {
		limit = 1
	}
	if pending < 1 {
		return 1
	}
	if pending < limit {
		return pending
	}
	return limit
}

func PaddingOverhead(lengths []int) float64 {
	if len(lengths) == 0 {
		return 0
	}
	max, sum := 0, 0
	for _, l := range lengths {
		if l > max {
			max = l
		}
		sum += l
	}
	rows := max * len(lengths)
	if rows <= 0 {
		return 0
	}
	return float64(rows-sum) / float64(rows)
}

func (p BatchPolicy) ComposeBatches(lengths []int) [][]int {
	if len(lengths) == 0 {
		return nil
	}
	limit := p.DynamicBatchSize(len(lengths))
	maxLen := p.MaxPromptLen
	if maxLen < 1 {
		maxLen = rectPrefillTokenCeiling
	}

	var batches [][]int
	// Eligible (batchable) indices, sorted by (length, original index) for determinism.
	eligible := make([]int, 0, len(lengths))
	for i, l := range lengths {
		if l <= 0 || l > maxLen {
			batches = append(batches, []int{i}) // serial singleton: no padding by definition
			continue
		}
		eligible = append(eligible, i)
	}
	sort.SliceStable(eligible, func(a, b int) bool {
		if lengths[eligible[a]] != lengths[eligible[b]] {
			return lengths[eligible[a]] < lengths[eligible[b]]
		}
		return eligible[a] < eligible[b]
	})

	for i := 0; i < len(eligible); {
		batch := []int{eligible[i]}
		sum := lengths[eligible[i]]
		j := i + 1
		for j < len(eligible) && len(batch) < limit {
			cand := eligible[j]
			newMax := lengths[cand] // sorted: this is the new panel max
			newSum := sum + lengths[cand]
			newRows := newMax * (len(batch) + 1)
			over := float64(newRows-newSum) / float64(newRows)
			if over > p.MaxPadOverhead {
				break
			}
			batch = append(batch, cand)
			sum = newSum
			j++
		}
		batches = append(batches, batch)
		i = j
	}
	return batches
}

// BatchPlanStats summarises a composition for observability and for the witness.
type BatchPlanStats struct {
	NumRequests          int     // total requests scheduled
	NumBatches           int     // number of rectangular batches emitted (incl. singletons)
	NumBatched           int     // requests that landed in a batch of size ≥ 2 (got the batching win)
	AggregatePadOverhead float64 // Σ padding rows / Σ panel rows across all batches
	WorstPadOverhead     float64 // the largest single-batch padding overhead
}

func (s BatchPlanStats) BatchedFraction() float64 {
	if s.NumRequests == 0 {
		return 0
	}
	return float64(s.NumBatched) / float64(s.NumRequests)
}

// StatsFor computes the BatchPlanStats for a composition over the given lengths.
func StatsFor(lengths []int, batches [][]int) BatchPlanStats {
	st := BatchPlanStats{NumRequests: len(lengths), NumBatches: len(batches)}
	var totalRows, totalPad int
	for _, b := range batches {
		if len(b) >= 2 {
			st.NumBatched += len(b)
		}
		ls := make([]int, len(b))
		for k, idx := range b {
			ls[k] = lengths[idx]
		}
		over := PaddingOverhead(ls)
		if over > st.WorstPadOverhead {
			st.WorstPadOverhead = over
		}
		max := 0
		sum := 0
		for _, l := range ls {
			if l > max {
				max = l
			}
			sum += l
		}
		if rows := max * len(ls); rows > 0 {
			totalRows += rows
			totalPad += rows - sum
		}
	}
	if totalRows > 0 {
		st.AggregatePadOverhead = float64(totalPad) / float64(totalRows)
	}
	return st
}
