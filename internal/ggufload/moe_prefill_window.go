package ggufload

import (
	"fmt"
	"math"
	"slices"
	"sort"
)

func PruneMoEExpertsByMass(ids []int32, wts []float32, tokens, topK int, massThreshold float64, minK int) (keptPairs int, totalPairs int) {
	if tokens <= 0 || topK <= 0 {
		return 0, 0
	}
	totalPairs = tokens * topK
	if len(ids) < totalPairs || len(wts) < totalPairs {
		return 0, 0
	}
	if massThreshold >= 1.0 || math.IsNaN(massThreshold) {
		return totalPairs, totalPairs
	}
	if minK <= 0 {
		minK = 2
	}
	if minK > topK {
		minK = topK
	}

	var stackOrder [64]int
	var order []int
	if topK <= len(stackOrder) {
		order = stackOrder[:topK]
	} else {
		order = make([]int, topK)
	}

	for t := 0; t < tokens; t++ {
		base := t * topK
		var totalW float64
		for j := 0; j < topK; j++ {
			order[j] = j
			w := wts[base+j]
			if w > 0 {
				totalW += float64(w)
			}
		}

		for i := 1; i < topK; i++ {
			cur := order[i]
			curW := wts[base+cur]
			j := i - 1
			for j >= 0 && wts[base+order[j]] < curW {
				order[j+1] = order[j]
				j--
			}
			order[j+1] = cur
		}

		if totalW <= 0 {
			for r := minK; r < topK; r++ {
				slot := base + order[r]
				wts[slot] = 0
				ids[slot] = -1
			}
			keptPairs += minK
			continue
		}

		target := massThreshold * totalW
		var keptW float64
		keepCount := 0
		for r := 0; r < topK; r++ {
			w := wts[base+order[r]]
			if w > 0 {
				keptW += float64(w)
			}
			keepCount = r + 1
			if keepCount >= minK && keptW >= target {
				break
			}
		}

		for r := keepCount; r < topK; r++ {
			slot := base + order[r]
			wts[slot] = 0
			ids[slot] = -1
		}

		if keptW > 0 {
			scale := float32(totalW / keptW)
			for r := 0; r < keepCount; r++ {
				slot := base + order[r]
				if wts[slot] > 0 {
					wts[slot] *= scale
				}
			}
		}
		keptPairs += keepCount
	}

	return keptPairs, totalPairs
}

type salientToken struct {
	idx    int
	energy float64
}

func SelectSalientTokens(states []float32, tokens, hidden int, keepRatio float64, sinkTokens, recentTokens int) []int {
	if tokens <= 0 {
		return nil
	}
	if keepRatio >= 1.0 || math.IsNaN(keepRatio) {
		all := make([]int, tokens)
		for i := range all {
			all[i] = i
		}
		return all
	}
	if sinkTokens < 0 {
		sinkTokens = 0
	}
	if recentTokens < 0 {
		recentTokens = 0
	}
	if sinkTokens+recentTokens >= tokens {
		all := make([]int, tokens)
		for i := range all {
			all[i] = i
		}
		return all
	}

	target := int(math.Ceil(keepRatio * float64(tokens)))
	mandatory := sinkTokens + recentTokens
	if target < mandatory {
		target = mandatory
	}
	if target > tokens {
		target = tokens
	}

	midStart := sinkTokens
	midEnd := tokens - recentTokens
	midCount := midEnd - midStart
	midKeep := target - mandatory

	if midKeep >= midCount {
		all := make([]int, tokens)
		for i := range all {
			all[i] = i
		}
		return all
	}

	active := make([]int, 0, target)
	for i := 0; i < sinkTokens; i++ {
		active = append(active, i)
	}

	if midKeep > 0 && hidden > 0 && len(states) >= midEnd*hidden {
		cands := make([]salientToken, midCount)
		for i := 0; i < midCount; i++ {
			tok := midStart + i
			row := states[tok*hidden : (tok+1)*hidden]
			var energy float64
			for _, v := range row {
				fv := float64(v)
				energy += fv * fv
			}
			cands[i] = salientToken{idx: tok, energy: energy}
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].energy != cands[j].energy {
				return cands[i].energy > cands[j].energy
			}
			return cands[i].idx < cands[j].idx
		})
		for i := 0; i < midKeep; i++ {
			active = append(active, cands[i].idx)
		}
	}

	for i := midEnd; i < tokens; i++ {
		active = append(active, i)
	}
	slices.Sort(active)
	return active
}

func ScatterPassResiduals(fullStates, activeOut []float32, activeIdx []int, hidden int) {
	if hidden <= 0 || len(activeIdx) == 0 {
		return
	}
	for i, tok := range activeIdx {
		if tok < 0 {
			continue
		}
		dstOff := tok * hidden
		srcOff := i * hidden
		if dstOff+hidden > len(fullStates) || srcOff+hidden > len(activeOut) {
			continue
		}
		copy(fullStates[dstOff:dstOff+hidden], activeOut[srcOff:srcOff+hidden])
	}
}

type ExpertStreamWindow struct {
	StartExp int
	EndExp   int
	Pairs    []int
	IDs      []int32
}

func PlanExpertWindows(hostIDs []int32, numExperts, windowSlots int) ([]ExpertStreamWindow, int, error) {
	if len(hostIDs) == 0 || numExperts <= 0 {
		return nil, 0, nil
	}
	if windowSlots <= 0 || windowSlots > numExperts {
		windowSlots = numExperts
	}
	nwin := (numExperts + windowSlots - 1) / windowSlots
	all := make([]ExpertStreamWindow, nwin)
	for w := 0; w < nwin; w++ {
		start := w * windowSlots
		end := start + windowSlots
		if end > numExperts {
			end = numExperts
		}
		all[w] = ExpertStreamWindow{StartExp: start, EndExp: end}
	}
	for i, raw := range hostIDs {
		eid := int(raw)
		if eid < 0 || eid >= numExperts {
			return nil, 0, fmt.Errorf("moe prefill stream: expert id %d out of range [0,%d)", eid, numExperts)
		}
		w := eid / windowSlots
		all[w].Pairs = append(all[w].Pairs, i)
		all[w].IDs = append(all[w].IDs, raw)
	}
	active := all[:0]
	maxPairs := 0
	for i := range all {
		if len(all[i].Pairs) == 0 {
			continue
		}
		if len(all[i].Pairs) > maxPairs {
			maxPairs = len(all[i].Pairs)
		}
		active = append(active, all[i])
	}
	return active, maxPairs, nil
}
