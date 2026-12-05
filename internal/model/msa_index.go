package model

import (
	"math"
	"sort"
)

func msaBlockScores(keyScores []float64, keyPositions []int, queryPos, blockSize int) (map[int]float64, bool) {
	if blockSize <= 0 || queryPos < 0 || len(keyScores) != len(keyPositions) || len(keyPositions) == 0 {
		return nil, false
	}
	out := make(map[int]float64, len(keyPositions))
	for i, pos := range keyPositions {
		if pos < 0 {
			return nil, false
		}
		if pos > queryPos {
			continue // future key: block-causal pooling ignores it
		}
		if math.IsNaN(keyScores[i]) {
			continue
		}
		b := pos / blockSize
		if cur, ok := out[b]; !ok || keyScores[i] > cur {
			out[b] = keyScores[i]
		}
	}
	if len(out) == 0 {
		return nil, false
	}
	return out, true
}

func msaSelectBlocks(blockScores map[int]float64, queryPos, blockSize, topKBlocks, localBlocks int) ([]int, bool) {
	if blockSize <= 0 || queryPos < 0 || topKBlocks < 0 || localBlocks < 0 || len(blockScores) == 0 {
		return nil, false
	}
	cand := make([]int, 0, len(blockScores))
	for b := range blockScores {
		if b < 0 {
			return nil, false
		}
		cand = append(cand, b)
	}
	sort.Ints(cand) // ascending block order

	selected := make(map[int]struct{}, len(cand))

	for i := len(cand) - 1; i >= 0 && len(cand)-i <= localBlocks; i-- {
		selected[cand[i]] = struct{}{}
	}

	// Top-k by max-pooled score, tie-broken on the smaller block index.
	byScore := append([]int(nil), cand...)
	sort.SliceStable(byScore, func(i, j int) bool {
		si, sj := blockScores[byScore[i]], blockScores[byScore[j]]
		if si == sj {
			return byScore[i] < byScore[j]
		}
		return si > sj
	})
	for i := 0; i < topKBlocks && i < len(byScore); i++ {
		selected[byScore[i]] = struct{}{}
	}

	if len(selected) == 0 {
		return nil, false
	}
	out := make([]int, 0, len(selected))
	for b := range selected {
		out = append(out, b)
	}
	sort.Ints(out)
	return out, true
}

func msaSelectedKeyPositions(keyPositions []int, queryPos, blockSize int, selectedBlocks []int) ([]int, bool) {
	if blockSize <= 0 || queryPos < 0 || len(keyPositions) == 0 || len(selectedBlocks) == 0 {
		return nil, false
	}
	sel := make(map[int]struct{}, len(selectedBlocks))
	for _, b := range selectedBlocks {
		if b < 0 {
			return nil, false
		}
		sel[b] = struct{}{}
	}
	out := make([]int, 0, len(keyPositions))
	seen := make(map[int]struct{}, len(keyPositions))
	for _, pos := range keyPositions {
		if pos < 0 {
			return nil, false
		}
		if pos > queryPos {
			continue
		}
		if _, dup := seen[pos]; dup {
			return nil, false // duplicate cache position
		}
		seen[pos] = struct{}{}
		if _, ok := sel[pos/blockSize]; ok {
			out = append(out, pos)
		}
	}
	if len(out) == 0 {
		return nil, false
	}
	sort.Ints(out)
	return out, true
}

func msaAttention(query, key, value [][][]float64, keyScores [][]float64, queryPositions, keyPositions []int, blockSize, topKBlocks, localBlocks int, scale float64) ([][][]float64, bool) {
	if len(query) == 0 || len(query) != len(queryPositions) || len(keyScores) != len(query) {
		return nil, false
	}
	sel := make([][]int, len(query))
	for qi := range query {
		bs, ok := msaBlockScores(keyScores[qi], keyPositions, queryPositions[qi], blockSize)
		if !ok {
			return nil, false
		}
		blocks, ok := msaSelectBlocks(bs, queryPositions[qi], blockSize, topKBlocks, localBlocks)
		if !ok {
			return nil, false
		}
		keys, ok := msaSelectedKeyPositions(keyPositions, queryPositions[qi], blockSize, blocks)
		if !ok {
			return nil, false
		}
		sel[qi] = keys
	}
	return dsaSparseAttention(query, key, value, queryPositions, keyPositions, sel, scale)
}
