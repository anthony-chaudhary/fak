package quantmatrix

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
)

// VocabSwapReport summarizes the alignment of a draft embedding table to a target vocabulary.
type VocabSwapReport struct {
	TargetVocabSize     int
	CopiedRows          int
	RetargetedSpecials  int
	StatisticFilledRows int
}

// AlignDraftVocab aligns a draft embedding table [draftVocab][dim] to targetVocabSize:
//   - Rows mapped via draftToTarget[draftID] = targetID are copied directly.
//   - Named special tokens in draftSpecials/targetSpecials are retargeted onto target special IDs.
//   - Any remaining unmapped/resized target rows are filled using per-column mean and std
//     computed from the source draft embeddings.
func AlignDraftVocab(
	draftEmbed [][]float64,
	draftToTarget []int,
	targetVocabSize int,
	draftSpecials map[string]int,
	targetSpecials map[string]int,
	seed int64,
) ([][]float64, VocabSwapReport, error) {
	if len(draftEmbed) == 0 {
		return nil, VocabSwapReport{}, fmt.Errorf("quantmatrix: empty draft embedding table")
	}
	if targetVocabSize < 1 {
		return nil, VocabSwapReport{}, fmt.Errorf("quantmatrix: targetVocabSize must be >= 1, got %d", targetVocabSize)
	}
	if len(draftToTarget) != len(draftEmbed) {
		return nil, VocabSwapReport{}, fmt.Errorf("quantmatrix: draftToTarget len %d != draftEmbed len %d", len(draftToTarget), len(draftEmbed))
	}
	dim := len(draftEmbed[0])
	if dim == 0 {
		return nil, VocabSwapReport{}, fmt.Errorf("quantmatrix: embedding dim must be >= 1")
	}
	for i, row := range draftEmbed {
		if len(row) != dim {
			return nil, VocabSwapReport{}, fmt.Errorf("quantmatrix: ragged draft row %d (%d != %d)", i, len(row), dim)
		}
	}

	mean, std := columnMeanStd(draftEmbed, dim)
	aligned := make([][]float64, targetVocabSize)
	filled := make([]bool, targetVocabSize)
	report := VocabSwapReport{TargetVocabSize: targetVocabSize}

	// 1. Copy mapped vocabulary rows.
	for draftID, targetID := range draftToTarget {
		if targetID < 0 || targetID >= targetVocabSize {
			continue
		}
		if !filled[targetID] {
			aligned[targetID] = append([]float64(nil), draftEmbed[draftID]...)
			filled[targetID] = true
			report.CopiedRows++
		}
	}

	// 2. Retarget special tokens deterministically by sorted special name.
	specialNames := make([]string, 0, len(targetSpecials))
	for name := range targetSpecials {
		specialNames = append(specialNames, name)
	}
	sort.Strings(specialNames)
	for _, name := range specialNames {
		targetID := targetSpecials[name]
		draftID, ok := draftSpecials[name]
		if !ok || draftID < 0 || draftID >= len(draftEmbed) {
			continue
		}
		if targetID < 0 || targetID >= targetVocabSize {
			return nil, VocabSwapReport{}, fmt.Errorf("quantmatrix: target special %q id %d out of range [0,%d)", name, targetID, targetVocabSize)
		}
		if !filled[targetID] {
			report.RetargetedSpecials++
		}
		aligned[targetID] = append([]float64(nil), draftEmbed[draftID]...)
		filled[targetID] = true
	}

	// 3. Statistic-fill any remaining unmapped or newly resized rows.
	rng := rand.New(rand.NewSource(seed))
	for targetID := 0; targetID < targetVocabSize; targetID++ {
		if filled[targetID] {
			continue
		}
		row := make([]float64, dim)
		for d := 0; d < dim; d++ {
			row[d] = mean[d] + std[d]*rng.NormFloat64()
		}
		aligned[targetID] = row
		filled[targetID] = true
		report.StatisticFilledRows++
	}

	return aligned, report, nil
}

func columnMeanStd(rows [][]float64, dim int) (mean, std []float64) {
	mean = make([]float64, dim)
	std = make([]float64, dim)
	n := float64(len(rows))
	for _, r := range rows {
		for d := 0; d < dim; d++ {
			mean[d] += r[d]
		}
	}
	for d := 0; d < dim; d++ {
		mean[d] /= n
	}
	if len(rows) < 2 {
		return mean, std
	}
	for _, r := range rows {
		for d := 0; d < dim; d++ {
			diff := r[d] - mean[d]
			std[d] += diff * diff
		}
	}
	for d := 0; d < dim; d++ {
		std[d] = math.Sqrt(std[d] / n)
	}
	return mean, std
}
