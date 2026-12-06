package tokenizer

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"unicode/utf8"
)

const (
	bpeNoSymbol       = uint32(math.MaxUint32)
	bpeSmallCap       = 32
	bpePieceCacheSets = 2048
	bpePieceCacheMask = bpePieceCacheSets - 1
	bpePieceMaxKey    = 32
	bpePieceMaxIDs    = 16
	bpeMaxPoolCap     = 65536
)

type bpeMergeSlot struct {
	key    uint64
	rank   uint32
	merged uint32
}

type bpeNodeID struct {
	id    uint32
	start int32
	end   int32
	prev  int32
	next  int32
	dead  bool
}

type bpePieceCacheEntry struct {
	key    [bpePieceMaxKey]byte
	ids    [bpePieceMaxIDs]uint32
	keyLen uint8
	idsLen uint8
}

type bpeScratch struct {
	nodes []bpeNodeID
	heap  mergeHeap
}

type bpePieceCacheSet struct {
	s0 atomic.Pointer[bpePieceCacheEntry]
	s1 atomic.Pointer[bpePieceCacheEntry]
}

type bpeEngine struct {
	mergeTable  []bpeMergeSlot
	mergeMask   uint64
	vocabLen    uint32
	byteToID    [256]int32
	asciiToID   [128]uint32
	runeToID    map[rune]uint32
	scratchPool sync.Pool
	pieceCache  [bpePieceCacheSets]bpePieceCacheSet
	backtrack   *bpeBacktrack
}

func (s *bpePieceCacheSet) lookup(piece string) *bpePieceCacheEntry {
	if e := s.s0.Load(); e != nil && int(e.keyLen) == len(piece) && string(e.key[:e.keyLen]) == piece {
		return e
	}
	if e := s.s1.Load(); e != nil && int(e.keyLen) == len(piece) && string(e.key[:e.keyLen]) == piece {
		return e
	}
	return nil
}

func (s *bpePieceCacheSet) store(e *bpePieceCacheEntry) {
	if old := s.s0.Load(); old != nil {
		s.s1.Store(old)
	}
	s.s0.Store(e)
}

func hashMergeKey(k uint64) uint64 {
	k ^= k >> 30
	k *= 0xbf58476d1ce4e5b9
	k ^= k >> 27
	k *= 0x94d049bb133111eb
	k ^= k >> 31
	return k
}

func hashPieceBytes(s string) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= prime64
	}
	return h
}

func compileBPEEngine(t *Tokenizer) *bpeEngine {
	e := &bpeEngine{}
	for i := range e.byteToID {
		e.byteToID[i] = -1
	}
	for i := range e.asciiToID {
		e.asciiToID[i] = bpeNoSymbol
	}
	e.scratchPool.New = func() any {
		return &bpeScratch{}
	}
	if t == nil {
		return e
	}

	e.vocabLen = uint32(len(t.idToToken))
	symToID := make(map[string]uint32, len(t.tokenToID)+len(t.mergeRank))
	for tok, id := range t.tokenToID {
		if id < 0 {
			continue
		}
		uid := uint32(id)
		symToID[tok] = uid
		if uid >= e.vocabLen {
			e.vocabLen = uid + 1
		}
	}

	nextID := e.vocabLen
	intern := func(sym string) uint32 {
		if id, ok := symToID[sym]; ok {
			return id
		}
		id := nextID
		nextID++
		symToID[sym] = id
		return id
	}

	if len(t.mergeRank) > 0 {
		size := uint64(8)
		need := uint64(len(t.mergeRank)) * 2
		for size < need {
			size <<= 1
		}
		e.mergeTable = make([]bpeMergeSlot, size)
		e.mergeMask = size - 1
		for pair, rank := range t.mergeRank {
			if rank < 0 {
				continue
			}
			leftID := intern(pair.left)
			rightID := intern(pair.right)
			mergedID := intern(pair.left + pair.right)
			key := (uint64(leftID)+1)<<32 | (uint64(rightID) + 1)
			idx := hashMergeKey(key) & e.mergeMask
			for e.mergeTable[idx].key != 0 && e.mergeTable[idx].key != key {
				idx = (idx + 1) & e.mergeMask
			}
			e.mergeTable[idx] = bpeMergeSlot{
				key:    key,
				rank:   uint32(rank),
				merged: mergedID,
			}
		}
	}

	for sym, id := range symToID {
		r, w := utf8.DecodeRuneInString(sym)
		if w == 0 || w != len(sym) || (r == utf8.RuneError && w == 1) {
			continue
		}
		if r < 128 {
			e.asciiToID[r] = id
			continue
		}
		if e.runeToID == nil {
			e.runeToID = make(map[rune]uint32)
		}
		e.runeToID[r] = id
	}

	for b := 0; b < 256; b++ {
		r := byteLevelEncodeRune[byte(b)]
		if id, ok := t.tokenToID[string(r)]; ok && id >= 0 {
			e.byteToID[b] = int32(id)
		}
	}

	e.backtrack = compileBPEBacktrack(t, e)
	return e
}

func (e *bpeEngine) getScratch() *bpeScratch {
	return e.scratchPool.Get().(*bpeScratch)
}

func (e *bpeEngine) putScratch(sc *bpeScratch) {
	if cap(sc.nodes) > bpeMaxPoolCap {
		sc.nodes = nil
	} else {
		sc.nodes = sc.nodes[:0]
	}
	if cap(sc.heap) > bpeMaxPoolCap {
		sc.heap = nil
	} else {
		sc.heap = sc.heap[:0]
	}
	e.scratchPool.Put(sc)
}

func (e *bpeEngine) lookupRune(r rune, width int) uint32 {
	if r == utf8.RuneError && width == 1 {
		return bpeNoSymbol
	}
	if r >= 0 && r < 128 {
		return e.asciiToID[r]
	}
	if e.runeToID == nil {
		return bpeNoSymbol
	}
	if id, ok := e.runeToID[r]; ok {
		return id
	}
	return bpeNoSymbol
}

func (e *bpeEngine) lookupMerge(left, right uint32) (uint32, uint32, bool) {
	if len(e.mergeTable) == 0 || left == bpeNoSymbol || right == bpeNoSymbol {
		return 0, 0, false
	}
	key := (uint64(left)+1)<<32 | (uint64(right) + 1)
	mask := e.mergeMask
	idx := hashMergeKey(key) & mask
	for {
		slot := e.mergeTable[idx]
		if slot.key == key {
			return slot.rank, slot.merged, true
		}
		if slot.key == 0 {
			return 0, 0, false
		}
		idx = (idx + 1) & mask
	}
}

func (e *bpeEngine) mergeSmallIDs(syms []uint32) int {
	n := len(syms)
	for n > 1 {
		found := false
		var bestRank, bestLeft, bestRight, bestMerged uint32
		for i := 0; i+1 < n; i++ {
			if rank, merged, ok := e.lookupMerge(syms[i], syms[i+1]); ok && (!found || rank < bestRank) {
				found = true
				bestRank = rank
				bestLeft = syms[i]
				bestRight = syms[i+1]
				bestMerged = merged
			}
		}
		if !found {
			break
		}
		w := 0
		for i := 0; i < n; i++ {
			if i+1 < n && syms[i] == bestLeft && syms[i+1] == bestRight {
				syms[w] = bestMerged
				w++
				i++
				continue
			}
			syms[w] = syms[i]
			w++
		}
		n = w
	}
	return n
}

func (e *bpeEngine) mergeSmallWithSpans(syms []uint32, starts, ends []int32) int {
	n := len(syms)
	for n > 1 {
		found := false
		var bestRank, bestLeft, bestRight, bestMerged uint32
		for i := 0; i+1 < n; i++ {
			if rank, merged, ok := e.lookupMerge(syms[i], syms[i+1]); ok && (!found || rank < bestRank) {
				found = true
				bestRank = rank
				bestLeft = syms[i]
				bestRight = syms[i+1]
				bestMerged = merged
			}
		}
		if !found {
			break
		}
		w := 0
		for i := 0; i < n; i++ {
			if i+1 < n && syms[i] == bestLeft && syms[i+1] == bestRight {
				syms[w] = bestMerged
				starts[w] = starts[i]
				ends[w] = ends[i+1]
				w++
				i++
				continue
			}
			syms[w] = syms[i]
			starts[w] = starts[i]
			ends[w] = ends[i]
			w++
		}
		n = w
	}
	return n
}

func (e *bpeEngine) mergeLargeNodes(sc *bpeScratch) {
	nodes := sc.nodes
	n := len(nodes)
	if n <= 1 {
		return
	}
	for i := range nodes {
		nodes[i].prev = int32(i - 1)
		nodes[i].next = int32(i + 1)
		nodes[i].dead = false
	}
	nodes[n-1].next = -1

	h := sc.heap[:0]
	push := func(pos int32) {
		nx := nodes[pos].next
		if nx < 0 {
			return
		}
		if rank, _, ok := e.lookupMerge(nodes[pos].id, nodes[nx].id); ok {
			h.push(mergeCandidate{rank: int(rank), pos: int(pos)})
		}
	}
	for i := int32(0); i < int32(n); i++ {
		push(i)
	}

	for len(h) > 0 {
		c := h.pop()
		pos := int32(c.pos)
		left := &nodes[pos]
		if left.dead || left.next < 0 {
			continue
		}
		right := &nodes[left.next]
		rank, merged, ok := e.lookupMerge(left.id, right.id)
		if !ok || int(rank) != c.rank {
			continue
		}
		left.id = merged
		left.end = right.end
		right.dead = true
		left.next = right.next
		if right.next >= 0 {
			nodes[right.next].prev = pos
		}
		if left.prev >= 0 {
			push(left.prev)
		}
		push(pos)
	}

	sc.heap = h
}

func (e *bpeEngine) bpeSymbols(t *Tokenizer, encoded string) ([]string, error) {
	return e.bpeSymbolsScratch(t, encoded, nil)
}

func (e *bpeEngine) bpeSymbolsScratch(t *Tokenizer, encoded string, sc *bpeScratch) ([]string, error) {
	if len(encoded) == 0 {
		return nil, nil
	}
	if !t.metaspace && !utf8.ValidString(encoded) {
		encoded = string([]rune(encoded))
	}
	if _, width := utf8.DecodeRuneInString(encoded); width == len(encoded) {
		return []string{encoded}, nil
	}

	var syms [bpeSmallCap]uint32
	var starts [bpeSmallCap]int32
	var ends [bpeSmallCap]int32
	n := 0
	pos := 0
	for pos < len(encoded) && n < bpeSmallCap {
		r, w := utf8.DecodeRuneInString(encoded[pos:])
		syms[n] = e.lookupRune(r, w)
		starts[n] = int32(pos)
		ends[n] = int32(pos + w)
		n++
		pos += w
	}
	if pos == len(encoded) {
		n = e.mergeSmallWithSpans(syms[:n], starts[:n], ends[:n])
		out := make([]string, n)
		for i := 0; i < n; i++ {
			out[i] = encoded[starts[i]:ends[i]]
		}
		return out, nil
	}

	owned := sc == nil
	if owned {
		sc = e.getScratch()
	}
	nodes := sc.nodes[:0]
	for i := 0; i < n; i++ {
		nodes = append(nodes, bpeNodeID{
			id:    syms[i],
			start: starts[i],
			end:   ends[i],
		})
	}
	for pos < len(encoded) {
		r, w := utf8.DecodeRuneInString(encoded[pos:])
		nodes = append(nodes, bpeNodeID{
			id:    e.lookupRune(r, w),
			start: int32(pos),
			end:   int32(pos + w),
		})
		pos += w
	}
	sc.nodes = nodes
	e.mergeLargeNodes(sc)

	out := make([]string, 0, len(sc.nodes))
	for i := int32(0); i >= 0; i = sc.nodes[i].next {
		out = append(out, encoded[sc.nodes[i].start:sc.nodes[i].end])
	}
	if owned {
		e.putScratch(sc)
	}
	return out, nil
}

func (e *bpeEngine) lookupIgnoreMerges(t *Tokenizer, piece string, addedCheck func(int) bool) (int, bool) {
	var id int
	var ok bool
	if len(piece) <= 128 {
		var encBuf [256]byte
		enc := byteLevelEncodeAppend(encBuf[:0], piece)
		id, ok = t.tokenToID[string(enc)]
	} else {
		id, ok = t.tokenToID[byteLevelEncodeFast(piece)]
	}
	if ok && (addedCheck == nil || !addedCheck(id)) {
		return id, true
	}
	return 0, false
}

func (e *bpeEngine) appendByteLevelPiece(t *Tokenizer, ids []int, piece string, addedCheck func(int) bool) ([]int, error) {
	return e.appendByteLevelPieceScratch(t, ids, piece, addedCheck, nil)
}

func (e *bpeEngine) appendByteLevelPieceScratch(t *Tokenizer, ids []int, piece string, addedCheck func(int) bool, sc *bpeScratch) ([]int, error) {
	if len(piece) == 0 {
		return ids, nil
	}
	if len(piece) == 1 {
		id := e.byteToID[piece[0]]
		if id < 0 || (addedCheck != nil && addedCheck(int(id))) {
			return e.appendByteLevelPieceSlow(t, ids, piece, addedCheck)
		}
		return append(ids, int(id)), nil
	}

	if len(piece) <= bpeSmallCap {
		if addedCheck == nil {
			set := &e.pieceCache[hashPieceBytes(piece)&bpePieceCacheMask]
			if entry := set.lookup(piece); entry != nil {
				for i := 0; i < int(entry.idsLen); i++ {
					ids = append(ids, int(entry.ids[i]))
				}
				return ids, nil
			}
			if t.ignoreMerges {
				if id, ok := e.lookupIgnoreMerges(t, piece, nil); ok {
					if id >= 0 {
						entry := &bpePieceCacheEntry{
							keyLen: uint8(len(piece)),
							idsLen: 1,
						}
						copy(entry.key[:], piece)
						entry.ids[0] = uint32(id)
						set.store(entry)
					}
					return append(ids, id), nil
				}
			}
			var syms [bpeSmallCap]uint32
			n := 0
			if e.backtrack != nil {
				if cnt, ok := e.backtrack.encodeSmall(piece, &syms); ok {
					n = cnt
				}
			}
			if n == 0 {
				for i := 0; i < len(piece); i++ {
					id := e.byteToID[piece[i]]
					if id < 0 {
						return e.appendByteLevelPieceSlow(t, ids, piece, addedCheck)
					}
					syms[i] = uint32(id)
				}
				n = e.mergeSmallIDs(syms[:len(piece)])
				for i := 0; i < n; i++ {
					if syms[i] >= e.vocabLen {
						return e.appendByteLevelPieceSlow(t, ids, piece, addedCheck)
					}
				}
			}
			if n <= bpePieceMaxIDs {
				entry := &bpePieceCacheEntry{
					keyLen: uint8(len(piece)),
					idsLen: uint8(n),
				}
				copy(entry.key[:], piece)
				copy(entry.ids[:], syms[:n])
				set.store(entry)
			}
			for i := 0; i < n; i++ {
				ids = append(ids, int(syms[i]))
			}
			return ids, nil
		}

		if t.ignoreMerges {
			if id, ok := e.lookupIgnoreMerges(t, piece, addedCheck); ok {
				return append(ids, id), nil
			}
		}

		var syms [bpeSmallCap]uint32
		if e.backtrack != nil {
			if cnt, ok := e.backtrack.encodeSmall(piece, &syms); ok {
				return e.emitByteLevelIDs(t, ids, piece, syms[:cnt], addedCheck)
			}
		}
		for i := 0; i < len(piece); i++ {
			id := e.byteToID[piece[i]]
			if id < 0 {
				return e.appendByteLevelPieceSlow(t, ids, piece, addedCheck)
			}
			syms[i] = uint32(id)
		}
		n := e.mergeSmallIDs(syms[:len(piece)])
		return e.emitByteLevelIDs(t, ids, piece, syms[:n], addedCheck)
	}

	if t.ignoreMerges {
		if id, ok := e.lookupIgnoreMerges(t, piece, addedCheck); ok {
			return append(ids, id), nil
		}
	}

	if e.backtrack != nil {
		if out, ok, err := e.backtrack.appendLargePiece(t, e, ids, piece, addedCheck); ok {
			return out, err
		}
	}

	owned := sc == nil
	if owned {
		sc = e.getScratch()
	}
	nodes := sc.nodes[:0]
	for i := 0; i < len(piece); i++ {
		id := e.byteToID[piece[i]]
		if id < 0 {
			if owned {
				e.putScratch(sc)
			}
			return e.appendByteLevelPieceSlow(t, ids, piece, addedCheck)
		}
		nodes = append(nodes, bpeNodeID{
			id:    uint32(id),
			start: int32(i),
			end:   int32(i + 1),
		})
	}
	sc.nodes = nodes
	e.mergeLargeNodes(sc)

	origLen := len(ids)
	for i := int32(0); i >= 0; i = sc.nodes[i].next {
		uid := sc.nodes[i].id
		if uid >= e.vocabLen {
			if owned {
				e.putScratch(sc)
			}
			return e.appendByteLevelPieceSlow(t, ids[:origLen], piece, addedCheck)
		}
		var err error
		ids, err = e.appendCheckedVocabID(t, ids, uid, addedCheck)
		if err != nil {
			if err == errBPEFallbackSlow {
				if owned {
					e.putScratch(sc)
				}
				return e.appendByteLevelPieceSlow(t, ids[:origLen], piece, addedCheck)
			}
			if owned {
				e.putScratch(sc)
			}
			return nil, err
		}
	}
	if owned {
		e.putScratch(sc)
	}
	return ids, nil
}

var errBPEFallbackSlow = fmt.Errorf("tokenizer: bpe fallback slow")

func (e *bpeEngine) emitByteLevelIDs(t *Tokenizer, ids []int, piece string, syms []uint32, addedCheck func(int) bool) ([]int, error) {
	origLen := len(ids)
	for _, uid := range syms {
		if uid >= e.vocabLen {
			return e.appendByteLevelPieceSlow(t, ids[:origLen], piece, addedCheck)
		}
		var err error
		ids, err = e.appendCheckedVocabID(t, ids, uid, addedCheck)
		if err != nil {
			if err == errBPEFallbackSlow {
				return e.appendByteLevelPieceSlow(t, ids[:origLen], piece, addedCheck)
			}
			return nil, err
		}
	}
	return ids, nil
}

func (e *bpeEngine) appendCheckedVocabID(t *Tokenizer, ids []int, uid uint32, addedCheck func(int) bool) ([]int, error) {
	id := int(uid)
	if addedCheck == nil || !addedCheck(id) {
		return append(ids, id), nil
	}
	if id >= len(t.idToToken) {
		return nil, errBPEFallbackSlow
	}
	sym := t.idToToken[id]
	for _, r := range sym {
		rid, ok := t.tokenToID[string(r)]
		if !ok || addedCheck(rid) {
			return nil, fmt.Errorf("%w: %q", ErrOrdinaryAddedToken, sym)
		}
		ids = append(ids, rid)
	}
	return ids, nil
}

func (e *bpeEngine) appendByteLevelPieceSlow(t *Tokenizer, ids []int, piece string, addedCheck func(int) bool) ([]int, error) {
	encoded := byteLevelEncode(piece)
	syms, err := e.bpeSymbols(t, encoded)
	if err != nil {
		return nil, err
	}
	for _, sym := range syms {
		id, ok := t.tokenToID[sym]
		if !ok {
			return nil, fmt.Errorf("tokenizer: token %q not in vocab", sym)
		}
		if addedCheck == nil || !addedCheck(id) {
			ids = append(ids, id)
			continue
		}
		for _, r := range sym {
			rid, ok := t.tokenToID[string(r)]
			if !ok || addedCheck(rid) {
				return nil, fmt.Errorf("%w: %q", ErrOrdinaryAddedToken, sym)
			}
			ids = append(ids, rid)
		}
	}
	return ids, nil
}
