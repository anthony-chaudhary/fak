package tokenizer

import (
	"math"
	"sort"
	"sync"
	"unsafe"
)

type spmTrie struct {
	root     [256]int32
	tokenID  []int32
	edgeOff  []uint32
	edgeByte []byte
	edgeNext []int32
}

func buildSPMTrie(tokens []string, types []int32) *spmTrie {
	tr := &spmTrie{}
	for i := range tr.root {
		tr.root[i] = -1
	}
	normalIDs := make([]int32, 0, len(tokens))
	for id, typ := range types {
		if typ == spmNormal {
			normalIDs = append(normalIDs, int32(id))
		}
	}
	sort.Slice(normalIDs, func(i, j int) bool {
		return tokens[normalIDs[i]] < tokens[normalIDs[j]]
	})

	type buildNode struct {
		tokenID int32
		edgeB   []byte
		edgeN   []int32
	}
	nodes := make([]buildNode, 1, len(normalIDs)+1)
	nodes[0].tokenID = -1
	totalEdges := 0
	for _, id := range normalIDs {
		piece := tokens[id]
		u := int32(0)
		for i := 0; i < len(piece); i++ {
			b := piece[i]
			n := &nodes[u]
			if k := len(n.edgeB); k > 0 && n.edgeB[k-1] == b {
				u = n.edgeN[k-1]
				continue
			}
			next := int32(len(nodes))
			nodes = append(nodes, buildNode{tokenID: -1})
			nodes[u].edgeB = append(nodes[u].edgeB, b)
			nodes[u].edgeN = append(nodes[u].edgeN, next)
			totalEdges++
			u = next
		}
		nodes[u].tokenID = id
	}

	tr.tokenID = make([]int32, len(nodes))
	tr.edgeOff = make([]uint32, len(nodes)+1)
	tr.edgeByte = make([]byte, 0, totalEdges)
	tr.edgeNext = make([]int32, 0, totalEdges)
	for i, b := range nodes[0].edgeB {
		tr.root[b] = nodes[0].edgeN[i]
	}
	for u := range nodes {
		tr.tokenID[u] = nodes[u].tokenID
		tr.edgeOff[u] = uint32(len(tr.edgeByte))
		tr.edgeByte = append(tr.edgeByte, nodes[u].edgeB...)
		tr.edgeNext = append(tr.edgeNext, nodes[u].edgeN...)
	}
	tr.edgeOff[len(nodes)] = uint32(len(tr.edgeByte))
	return tr
}

func (tr *spmTrie) step(node int32, b byte) int32 {
	lo := tr.edgeOff[node]
	hi := tr.edgeOff[node+1]
	if hi-lo <= 8 {
		for i := lo; i < hi; i++ {
			if tr.edgeByte[i] == b {
				return tr.edgeNext[i]
			}
		}
		return -1
	}
	for lo < hi {
		mid := lo + (hi-lo)>>1
		mb := tr.edgeByte[mid]
		if mb < b {
			lo = mid + 1
		} else if mb > b {
			hi = mid
		} else {
			return tr.edgeNext[mid]
		}
	}
	return -1
}

func (tr *spmTrie) walkBytes(node int32, s []byte) int32 {
	for i := 0; i < len(s); i++ {
		node = tr.step(node, s[i])
		if node <= 0 {
			return -1
		}
	}
	return node
}

type spmFastSymbol struct {
	start int32
	size  int32
	prev  int32
	next  int32
	id    int32
	node  int32
}

type spmFastBigram struct {
	left  int32
	right int32
	size  int32
	node  int32
	id    int32
	score float32
}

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

type spmTrieHeap []spmFastBigram

func spmTrieBigramLess(a, b spmFastBigram) bool {
	if a.score != b.score {
		return a.score > b.score
	}
	return a.left < b.left
}

func (h *spmTrieHeap) push(x spmFastBigram) {
	s := append(*h, x)
	i := len(s) - 1
	for i > 0 {
		parent := (i - 1) >> 1
		if !spmTrieBigramLess(s[i], s[parent]) {
			break
		}
		s[i], s[parent] = s[parent], s[i]
		i = parent
	}
	*h = s
}

func (h *spmTrieHeap) pop() spmFastBigram {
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
			if right := left + 1; right < last && spmTrieBigramLess(s[right], s[left]) {
				best = right
			}
			if !spmTrieBigramLess(s[best], s[i]) {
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
	syms []spmFastSymbol
	heap spmTrieHeap
	buf  []byte
}

const (
	maxSPMScratchCap = 65536
	maxSPMBufCap     = 262144
)

var spmScratchPool = sync.Pool{
	New: func() any {
		return &spmScratch{
			syms: make([]spmFastSymbol, 0, 256),
			heap: make(spmTrieHeap, 0, 256),
		}
	},
}

var spmUTF8Lengths = [16]int{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4}

func appendSPMMetaspace(dst []byte, s string, addSpacePrefix bool) []byte {
	dst = dst[:0]
	if addSpacePrefix {
		dst = append(dst, 0xe2, 0x96, 0x81)
	}
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == ' ' {
			if i > start {
				dst = append(dst, s[start:i]...)
			}
			dst = append(dst, 0xe2, 0x96, 0x81)
			start = i + 1
		}
	}
	if start < len(s) {
		dst = append(dst, s[start:]...)
	}
	return dst
}

func (t *Tokenizer) spmOrdinaryFast(text string) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	if t.spm.trie == nil || len(text) > math.MaxInt32 {
		return t.spmOrdinary(text)
	}
	sc := spmScratchPool.Get().(*spmScratch)
	raw := unsafe.Slice(unsafe.StringData(text), len(text))
	ids, err := t.spmOrdinaryFastBytes(nil, raw, sc)
	putSPMScratch(sc)
	return ids, err
}

func (t *Tokenizer) spmOrdinaryFastMetaspaceAppend(dst []int, text string, addSpacePrefix bool) ([]int, error) {
	if text == "" {
		return dst, nil
	}
	if t.spm.trie == nil || len(text) > math.MaxInt32/3 {
		if addSpacePrefix {
			text = " " + text
		}
		part, err := t.spmOrdinary(metaspaceEncode(text))
		if err != nil {
			return nil, err
		}
		return append(dst, part...), nil
	}
	sc := spmScratchPool.Get().(*spmScratch)
	sc.buf = appendSPMMetaspace(sc.buf, text, addSpacePrefix)
	ids, err := t.spmOrdinaryFastBytes(dst, sc.buf, sc)
	putSPMScratch(sc)
	return ids, err
}

func putSPMScratch(sc *spmScratch) {
	if cap(sc.syms) <= maxSPMScratchCap && cap(sc.heap) <= maxSPMScratchCap && cap(sc.buf) <= maxSPMBufCap {
		sc.syms = sc.syms[:0]
		sc.heap = sc.heap[:0]
		sc.buf = sc.buf[:0]
		spmScratchPool.Put(sc)
	}
}

func spmPushBigram(sc *spmScratch, trie *spmTrie, scores []float32, text []byte, left, right int32) {
	if left < 0 || right < 0 {
		return
	}
	a := sc.syms[left]
	if a.node <= 0 || trie.edgeOff[a.node] == trie.edgeOff[a.node+1] {
		return
	}
	b := sc.syms[right]
	var node int32
	if b.size == 1 {
		node = trie.step(a.node, text[b.start])
	} else {
		node = trie.walkBytes(a.node, text[b.start:b.start+b.size])
	}
	if node <= 0 {
		return
	}
	id := trie.tokenID[node]
	if id < 0 {
		return
	}
	sc.heap.push(spmFastBigram{
		left:  left,
		right: right,
		size:  a.size + b.size,
		node:  node,
		id:    id,
		score: scores[id],
	})
}

func (t *Tokenizer) spmOrdinaryFastBytes(dst []int, text []byte, sc *spmScratch) ([]int, error) {
	if len(text) == 0 {
		return dst, nil
	}
	trie := t.spm.trie
	root := &trie.root
	tokenID := trie.tokenID
	scores := t.spm.scores

	syms := sc.syms[:0]
	for off := 0; off < len(text); {
		b0 := text[off]
		n := spmUTF8Lengths[b0>>4]
		if n > len(text)-off {
			n = len(text) - off
		}
		node := root[b0]
		if n > 1 && node > 0 {
			node = trie.walkBytes(node, text[off+1:off+n])
		}
		id := int32(-1)
		if node > 0 {
			id = tokenID[node]
		}
		i := int32(len(syms))
		syms = append(syms, spmFastSymbol{
			start: int32(off),
			size:  int32(n),
			prev:  i - 1,
			next:  i + 1,
			id:    id,
			node:  node,
		})
		off += n
	}
	syms[len(syms)-1].next = -1
	sc.syms = syms
	sc.heap = sc.heap[:0]

	for i := int32(1); i < int32(len(syms)); i++ {
		spmPushBigram(sc, trie, scores, text, i-1, i)
	}
	for len(sc.heap) > 0 {
		pair := sc.heap.pop()
		left, right := &syms[pair.left], &syms[pair.right]
		if left.size == 0 || right.size == 0 || left.next != pair.right || left.size+right.size != pair.size {
			continue
		}
		left.size += right.size
		left.node = pair.node
		left.id = pair.id
		right.size = 0
		left.next = right.next
		if right.next >= 0 {
			syms[right.next].prev = pair.left
		}
		spmPushBigram(sc, trie, scores, text, left.prev, pair.left)
		spmPushBigram(sc, trie, scores, text, pair.left, left.next)
	}

	outLen := 0
	for i := int32(0); i >= 0; i = syms[i].next {
		if syms[i].id >= 0 {
			outLen++
		} else {
			outLen += int(syms[i].size)
		}
	}
	if cap(dst)-len(dst) < outLen {
		grown := make([]int, len(dst), len(dst)+outLen)
		copy(grown, dst)
		dst = grown
	}
	for i := int32(0); i >= 0; i = syms[i].next {
		s := syms[i]
		if s.id >= 0 {
			dst = append(dst, int(s.id))
			continue
		}
		end := s.start + s.size
		for j := s.start; j < end; j++ {
			dst = append(dst, t.spm.bytes[text[j]])
		}
	}
	sc.syms = syms[:0]
	sc.heap = sc.heap[:0]
	return dst, nil
}
