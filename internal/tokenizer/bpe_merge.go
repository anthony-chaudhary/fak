package tokenizer

func (t *Tokenizer) bpe(encoded string) ([]string, error) {
	return t.getBPEEngine().bpeSymbols(t, encoded)
}

// mergeCandidate is a pending "merge the pair whose left symbol is node pos" entry. rank is
// the merge rank captured when queued; a stale entry (its boundary since moved) is caught
// at pop time by recomputing the live pair's rank and comparing.
type mergeCandidate struct {
	rank int
	pos  int
}

// mergeHeap is a binary min-heap of mergeCandidate ordered by (rank, pos), so equal-rank
// pairs — which, because each rank maps to exactly one pair-text, are repeat occurrences of
// the same pair — drain left-to-right, matching the naive pass's left-to-right batch. It is
// hand-rolled (not container/heap) to avoid the interface{} boxing on every push/pop of
// this hot inner loop.
type mergeHeap []mergeCandidate

func (h mergeHeap) less(i, j int) bool {
	if h[i].rank != h[j].rank {
		return h[i].rank < h[j].rank
	}
	return h[i].pos < h[j].pos
}

func (h *mergeHeap) push(c mergeCandidate) {
	*h = append(*h, c)
	hp := *h
	i := len(hp) - 1
	for i > 0 {
		parent := (i - 1) / 2
		if !hp.less(i, parent) {
			break
		}
		hp[i], hp[parent] = hp[parent], hp[i]
		i = parent
	}
}

func (h *mergeHeap) pop() mergeCandidate {
	hp := *h
	n := len(hp)
	top := hp[0]
	hp[0] = hp[n-1]
	hp = hp[:n-1]
	*h = hp
	i := 0
	for {
		l := 2*i + 1
		if l >= len(hp) {
			break
		}
		child := l
		if r := l + 1; r < len(hp) && hp.less(r, l) {
			child = r
		}
		if !hp.less(child, i) {
			break
		}
		hp[i], hp[child] = hp[child], hp[i]
		i = child
	}
	return top
}
