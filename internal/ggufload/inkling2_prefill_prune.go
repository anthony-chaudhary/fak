package ggufload

import (
	"math"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
)

func parseUnitIntervalEnv(name string) float64 {
	raw := strings.TrimSpace(os.Getenv(name))
	if raw == "" {
		return 1.0
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
		return 1.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

func inkling2PrefillExpertMass() float64 {
	return parseUnitIntervalEnv("FAK_INKLING2_PREFILL_EXPERT_MASS")
}

func inkling2PrefillLoopKeep() float64 {
	return parseUnitIntervalEnv("FAK_INKLING2_PREFILL_LOOP_KEEP")
}

func prunePrefillExpertsByMass(ids []int32, wts []float32, T, k int, tau float64, minK int) (keptPairs int, totalPairs int) {
	if T <= 0 || k <= 0 {
		return 0, 0
	}
	totalPairs = T * k
	if len(ids) < totalPairs || len(wts) < totalPairs {
		return 0, 0
	}
	if tau >= 1.0 || math.IsNaN(tau) {
		return totalPairs, totalPairs
	}
	if minK <= 0 {
		minK = 2
	}
	if minK > k {
		minK = k
	}

	var stackOrder [64]int
	var order []int
	if k <= len(stackOrder) {
		order = stackOrder[:k]
	} else {
		order = make([]int, k)
	}

	for t := 0; t < T; t++ {
		base := t * k
		var totalW float64
		for j := 0; j < k; j++ {
			order[j] = j
			w := wts[base+j]
			if w > 0 {
				totalW += float64(w)
			}
		}

		// Insertion sort over the k slots (stack buffer up to 64) avoids heap allocations on the prefill host path.
		for i := 1; i < k; i++ {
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
			for r := minK; r < k; r++ {
				slot := base + order[r]
				wts[slot] = 0
				ids[slot] = -1
			}
			keptPairs += minK
			continue
		}

		target := tau * totalW
		var keptW float64
		keepCount := 0
		for r := 0; r < k; r++ {
			w := wts[base+order[r]]
			if w > 0 {
				keptW += float64(w)
			}
			keepCount = r + 1
			if keepCount >= minK && keptW >= target {
				break
			}
		}

		for r := keepCount; r < k; r++ {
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

type tokenSalience struct {
	idx    int
	energy float64
}

func selectLoopCoreActiveTokens(states []float32, T, hidden int, keepRatio float64, sinkTokens, recentTokens int) []int {
	if T <= 0 {
		return nil
	}
	if keepRatio >= 1.0 || math.IsNaN(keepRatio) {
		all := make([]int, T)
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
	if sinkTokens+recentTokens >= T {
		all := make([]int, T)
		for i := range all {
			all[i] = i
		}
		return all
	}

	target := int(math.Ceil(keepRatio * float64(T)))
	mandatory := sinkTokens + recentTokens
	if target < mandatory {
		target = mandatory
	}
	if target > T {
		target = T
	}

	midStart := sinkTokens
	midEnd := T - recentTokens
	midCount := midEnd - midStart
	midKeep := target - mandatory

	if midKeep >= midCount {
		all := make([]int, T)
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
		cands := make([]tokenSalience, midCount)
		for i := 0; i < midCount; i++ {
			tok := midStart + i
			row := states[tok*hidden : (tok+1)*hidden]
			var energy float64
			for _, v := range row {
				fv := float64(v)
				energy += fv * fv
			}
			cands[i] = tokenSalience{idx: tok, energy: energy}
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

	for i := midEnd; i < T; i++ {
		active = append(active, i)
	}
	slices.Sort(active)
	return active
}

func scatterPass0Residuals(fullStates, activeOut []float32, activeIdx []int, hidden int) {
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
