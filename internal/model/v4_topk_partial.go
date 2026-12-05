package model

import "sort"

func v4PartialTopKIndices(choice []float32, k int) []int {
	if k <= 0 || k > len(choice) {
		indices := make([]int, len(choice))
		for i := range indices {
			indices[i] = i
		}
		sort.SliceStable(indices, func(i, j int) bool {
			return choice[indices[i]] > choice[indices[j]]
		})
		return indices
	}

	partialBetter := func(a, b int) bool {
		sa, sb := choice[a], choice[b]
		if sa != sb {
			return sa > sb
		}
		return a < b
	}

	heap := make([]int, 0, k)
	siftUp := func(at int) {
		for at > 0 {
			parent := (at - 1) / 2
			if !partialBetter(heap[parent], heap[at]) {
				break
			}
			heap[parent], heap[at] = heap[at], heap[parent]
			at = parent
		}
	}
	siftDown := func(at int) {
		for {
			left, right := 2*at+1, 2*at+2
			worst := at
			if left < len(heap) && partialBetter(heap[worst], heap[left]) {
				worst = left
			}
			if right < len(heap) && partialBetter(heap[worst], heap[right]) {
				worst = right
			}
			if worst == at {
				return
			}
			heap[at], heap[worst] = heap[worst], heap[at]
			at = worst
		}
	}

	for i := 0; i < len(choice); i++ {
		if len(heap) < k {
			heap = append(heap, i)
			siftUp(len(heap) - 1)
			continue
		}
		if partialBetter(i, heap[0]) {
			heap[0] = i
			siftDown(0)
		}
	}

	out := append([]int(nil), heap...)
	sort.SliceStable(out, func(i, j int) bool {
		return partialBetter(out[i], out[j])
	})
	return out
}
