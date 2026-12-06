package model

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"slices"
)

func dsaIndexScores(indexQ [][][]float64, indexK [][]float64, indexWeights [][]float64, scale float64) ([][]float64, bool) {
	if len(indexQ) == 0 || len(indexK) == 0 || len(indexWeights) != len(indexQ) || scale <= 0 {
		return nil, false
	}
	nHeads := len(indexQ[0])
	dim := len(indexK[0])
	if nHeads == 0 || dim == 0 {
		return nil, false
	}
	out := make([][]float64, len(indexQ))
	for qi := range indexQ {
		if len(indexQ[qi]) != nHeads || len(indexWeights[qi]) != nHeads {
			return nil, false
		}
		out[qi] = make([]float64, len(indexK))
		for ki := range indexK {
			if len(indexK[ki]) != dim {
				return nil, false
			}
			var score float64
			for h := 0; h < nHeads; h++ {
				if len(indexQ[qi][h]) != dim {
					return nil, false
				}
				headScore := dot64(indexQ[qi][h], indexK[ki]) * scale
				if math.IsNaN(headScore) {
					return nil, false
				}
				if headScore < 0 {
					headScore = 0
				}
				score += indexWeights[qi][h] * headScore
			}
			out[qi][ki] = score
		}
	}
	return out, true
}

func dsaTopKIndices(scores [][]float64, queryPositions, keyPositions []int, topK int) ([][]int, bool) {
	if topK <= 0 || len(scores) != len(queryPositions) || len(keyPositions) == 0 {
		return nil, false
	}
	out := make([][]int, len(scores))
	useHeap := topK < len(keyPositions)/2
	var scratch []dsaCandidate
	if useHeap {
		scratch = make([]dsaCandidate, 0, topK)
	} else {
		scratch = make([]dsaCandidate, 0, len(keyPositions))
	}
	for qi, row := range scores {
		if len(row) != len(keyPositions) {
			return nil, false
		}
		scratch = scratch[:0]
		qPos := queryPositions[qi]
		if useHeap {
			for ki, keyPos := range keyPositions {
				if keyPos > qPos {
					continue
				}
				score := row[ki]
				if math.IsNaN(score) {
					continue
				}
				cand := dsaCandidate{keyPos: keyPos, score: score}
				if len(scratch) < topK {
					scratch = append(scratch, cand)
					dsaSiftUp(scratch, len(scratch)-1)
				} else if dsaCandBetter(cand, scratch[0]) {
					scratch[0] = cand
					dsaSiftDown(scratch, 0)
				}
			}
			if len(scratch) == 0 {
				return nil, false
			}
			slices.SortFunc(scratch, dsaCandCompareDesc)
			res := make([]int, len(scratch))
			for i, c := range scratch {
				res[i] = c.keyPos
			}
			out[qi] = res
			continue
		}
		for ki, keyPos := range keyPositions {
			if keyPos > qPos {
				continue
			}
			score := row[ki]
			if math.IsNaN(score) {
				continue
			}
			scratch = append(scratch, dsaCandidate{keyPos: keyPos, score: score})
		}
		if len(scratch) == 0 {
			return nil, false
		}
		slices.SortFunc(scratch, dsaCandCompareDesc)
		n := min(topK, len(scratch))
		res := make([]int, n)
		for i := 0; i < n; i++ {
			res[i] = scratch[i].keyPos
		}
		out[qi] = res
	}
	return out, true
}

type dsaCandidate struct {
	keyPos int
	score  float64
}

func dsaCandBetter(a, b dsaCandidate) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.keyPos < b.keyPos
}

func dsaCandWorse(a, b dsaCandidate) bool {
	if a.score != b.score {
		return a.score < b.score
	}
	return a.keyPos > b.keyPos
}

func dsaCandCompareDesc(a, b dsaCandidate) int {
	if a.score > b.score {
		return -1
	}
	if a.score < b.score {
		return 1
	}
	return cmp.Compare(a.keyPos, b.keyPos)
}

func dsaSiftUp(h []dsaCandidate, i int) {
	for i > 0 {
		p := (i - 1) / 2
		if !dsaCandWorse(h[i], h[p]) {
			break
		}
		h[i], h[p] = h[p], h[i]
		i = p
	}
}

func dsaSiftDown(h []dsaCandidate, i int) {
	n := len(h)
	for {
		c := 2*i + 1
		if c >= n {
			break
		}
		if c+1 < n && dsaCandWorse(h[c+1], h[c]) {
			c++
		}
		if !dsaCandWorse(h[c], h[i]) {
			break
		}
		h[i], h[c] = h[c], h[i]
		i = c
	}
}

func dsaSparseAttention(query, key, value [][][]float64, queryPositions, keyPositions []int, topK [][]int, scale float64) ([][][]float64, bool) {
	if len(query) == 0 || len(key) == 0 || len(key) != len(value) ||
		len(queryPositions) != len(query) || len(keyPositions) != len(key) ||
		len(topK) != len(query) || scale <= 0 {
		return nil, false
	}
	nHeads := len(query[0])
	if nHeads == 0 || len(value[0]) == 0 {
		return nil, false
	}
	qDim := len(query[0][0])
	vDim := len(value[0][0])
	if qDim == 0 || vDim == 0 {
		return nil, false
	}
	posToKey := make(map[int]int, len(keyPositions))
	for ki, pos := range keyPositions {
		if _, exists := posToKey[pos]; exists {
			return nil, false
		}
		posToKey[pos] = ki
		if len(key[ki]) != nHeads || len(value[ki]) != nHeads {
			return nil, false
		}
		for h := 0; h < nHeads; h++ {
			if len(key[ki][h]) != qDim || len(value[ki][h]) != vDim {
				return nil, false
			}
		}
	}

	out := make([][][]float64, len(query))
	for qi := range query {
		if len(query[qi]) != nHeads || len(topK[qi]) == 0 {
			return nil, false
		}
		selected := make([]int, 0, len(topK[qi]))
		seen := make(map[int]struct{}, len(topK[qi]))
		for _, keyPos := range topK[qi] {
			if keyPos > queryPositions[qi] {
				return nil, false
			}
			if _, dup := seen[keyPos]; dup {
				return nil, false
			}
			seen[keyPos] = struct{}{}
			ki, ok := posToKey[keyPos]
			if !ok {
				return nil, false
			}
			selected = append(selected, ki)
		}
		out[qi] = make([][]float64, nHeads)
		for h := 0; h < nHeads; h++ {
			if len(query[qi][h]) != qDim {
				return nil, false
			}
			scores := make([]float64, len(selected))
			maxScore := math.Inf(-1)
			for i, ki := range selected {
				score := dot64(query[qi][h], key[ki][h]) * scale
				if math.IsNaN(score) {
					return nil, false
				}
				scores[i] = score
				if score > maxScore {
					maxScore = score
				}
			}
			var denom float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - maxScore)
				denom += scores[i]
			}
			if denom == 0 || math.IsNaN(denom) {
				return nil, false
			}
			out[qi][h] = make([]float64, vDim)
			for i, ki := range selected {
				w := scores[i] / denom
				for d := 0; d < vDim; d++ {
					out[qi][h][d] += w * value[ki][h][d]
				}
			}
		}
	}
	return out, true
}

func dsaFoldedMTPTopK(queryPositions, priorSelection []int, reusePrior, crossLayerIndexShare bool) ([]int, bool) {
	if len(queryPositions) < 2 || len(queryPositions) > 8 || !reusePrior || crossLayerIndexShare || len(priorSelection) == 0 {
		return nil, false
	}
	earliest := queryPositions[0]
	for _, position := range queryPositions[1:] {
		if position < earliest {
			earliest = position
		}
	}
	seen := make(map[int]struct{}, len(priorSelection))
	for _, position := range priorSelection {
		if position < 0 || position > earliest {
			return nil, false
		}
		if _, duplicate := seen[position]; duplicate {
			return nil, false
		}
		seen[position] = struct{}{}
	}
	return append([]int(nil), priorSelection...), true
}

func dsaIndexShare(layerTypes []string, fullByLayer map[int][][]int) (map[int][][]int, bool) {
	out := make(map[int][][]int, len(layerTypes))
	var current [][]int
	for layer, typ := range layerTypes {
		switch typ {
		case "full":
			decision, ok := fullByLayer[layer]
			if !ok || len(decision) == 0 {
				return nil, false
			}
			current = cloneIndexDecision(decision)
			out[layer] = cloneIndexDecision(current)
		case "dense", "causal":
			current = nil
			out[layer] = nil
		case "shared":
			if current == nil {
				return nil, false
			}
			out[layer] = cloneIndexDecision(current)
		default:
			return nil, false
		}
	}
	return out, true
}

func dsaIndexDigest(indices [][]int) string {
	h := sha256.New()
	var buf [8]byte
	for _, row := range indices {
		binary.BigEndian.PutUint64(buf[:], uint64(len(row)))
		_, _ = h.Write(buf[:])
		for _, idx := range row {
			binary.BigEndian.PutUint64(buf[:], uint64(int64(idx)))
			_, _ = h.Write(buf[:])
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func cloneIndexDecision(in [][]int) [][]int {
	out := make([][]int, len(in))
	for i := range in {
		out[i] = append([]int(nil), in[i]...)
	}
	return out
}

func dot64(a, b []float64) float64 {
	var out float64
	for i := range a {
		out += a[i] * b[i]
	}
	return out
}
