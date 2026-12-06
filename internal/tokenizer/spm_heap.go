package tokenizer

import "sync"

type spmFastHeap []spmBigram

func spmBigramLess(a, b spmBigram) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.left < b.left
}

func (h *spmFastHeap) push(x spmBigram) {
	s := append(*h, x)
	i := len(s) - 1
	for i > 0 {
		parent := (i - 1) >> 1
		if !spmBigramLess(s[i], s[parent]) {
			break
		}
		s[i], s[parent] = s[parent], s[i]
		i = parent
	}
	*h = s
}

func (h *spmFastHeap) pop() spmBigram {
	s := *h
	top := s[0]
	last := len(s) - 1
	if last > 0 {
		s[0] = s[last]
		i := 0
		for {
			left := 2*i + 1
			if left >= last {
				break
			}
			best := left
			if right := left + 1; right < last && spmBigramLess(s[right], s[left]) {
				best = right
			}
			if !spmBigramLess(s[best], s[i]) {
				break
			}
			s[i], s[best] = s[best], s[i]
			i = best
		}
	}
	*h = s[:last]
	return top
}

type spmScratch struct {
	syms []spmSymbol
	heap spmFastHeap
}

const maxSPMScratchCap = 65536

var spmScratchPool = sync.Pool{
	New: func() any {
		return &spmScratch{
			syms: make([]spmSymbol, 0, 256),
			heap: make(spmFastHeap, 0, 256),
		}
	},
}

var spmUTF8Lengths = [16]int{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4}

func (t *Tokenizer) spmOrdinaryFast(text string) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	sc := spmScratchPool.Get().(*spmScratch)
	syms := sc.syms[:0]
	for off := 0; off < len(text); {
		n := spmUTF8Lengths[text[off]>>4]
		if n > len(text)-off {
			n = len(text) - off
		}
		i := len(syms)
		syms = append(syms, spmSymbol{off, n, i - 1, i + 1})
		off += n
	}
	syms[len(syms)-1].next = -1

	q := sc.heap[:0]
	tokenToID := t.tokenToID
	types := t.spm.types
	scores := t.spm.scores
	add := func(left, right int) {
		if left < 0 || right < 0 {
			return
		}
		a, b := syms[left], syms[right]
		piece := text[a.start : b.start+b.size]
		id, ok := tokenToID[piece]
		if !ok || types[id] != spmNormal {
			return
		}
		q.push(spmBigram{left, right, a.size + b.size, scores[id]})
	}
	for i := 1; i < len(syms); i++ {
		add(i-1, i)
	}
	for len(q) > 0 {
		pair := q.pop()
		left, right := &syms[pair.left], &syms[pair.right]
		if left.size == 0 || right.size == 0 || left.next != pair.right || left.size+right.size != pair.size {
			continue
		}
		left.size += right.size
		right.size = 0
		left.next = right.next
		if right.next >= 0 {
			syms[right.next].prev = pair.left
		}
		add(left.prev, pair.left)
		add(pair.left, left.next)
	}
	ids := make([]int, 0, len(syms))
	for i := 0; i >= 0; i = syms[i].next {
		s := syms[i]
		piece := text[s.start : s.start+s.size]
		if id, ok := tokenToID[piece]; ok && types[id] == spmNormal {
			ids = append(ids, id)
			continue
		}
		for j := 0; j < len(piece); j++ {
			ids = append(ids, t.spm.bytes[piece[j]])
		}
	}
	if cap(syms) <= maxSPMScratchCap && cap(q) <= maxSPMScratchCap {
		sc.syms = syms[:0]
		sc.heap = q[:0]
		spmScratchPool.Put(sc)
	}
	return ids, nil
}
