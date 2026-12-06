package tokenizer

import (
	"math"
	"sort"
	"sync"
)

type btTokenInfo struct {
	left       uint32
	right      uint32
	createRank uint32
	nextPrefix uint32
	byteLen    uint32
}

type btTrieNode struct {
	token     uint32
	edgeStart uint32
	edgeCount uint16
}

type btScratch struct {
	tokens []uint32
	dead   []uint64
}

type bpeBacktrack struct {
	engine      *bpeEngine
	info        []btTokenInfo
	byteToToken [256]uint32
	rootNode    [256]uint32
	nodes       []btTrieNode
	edgeBytes   []byte
	edgeNext    []uint32
	scratchPool sync.Pool
}

type btMergeEntry struct {
	left   uint32
	right  uint32
	rank   uint32
	merged uint32
}

type btBuildNode struct {
	token    uint32
	children map[byte]uint32
}

func compileBPEBacktrack(t *Tokenizer, e *bpeEngine) *bpeBacktrack {
	if t == nil || e == nil || t.metaspace || t.ignoreMerges || len(e.mergeTable) == 0 || e.vocabLen == 0 {
		return nil
	}

	info := make([]btTokenInfo, e.vocabLen)
	for i := range info {
		info[i] = btTokenInfo{
			left:       bpeNoSymbol,
			right:      bpeNoSymbol,
			createRank: bpeNoSymbol,
			nextPrefix: bpeNoSymbol,
		}
	}

	var byteToToken [256]uint32
	tokenBytes := make([][]byte, e.vocabLen)
	for b := 0; b < 256; b++ {
		id := e.byteToID[b]
		if id < 0 || uint32(id) >= e.vocabLen {
			return nil
		}
		uid := uint32(id)
		if info[uid].createRank != bpeNoSymbol {
			return nil
		}
		byteToToken[b] = uid
		info[uid] = btTokenInfo{
			left:       bpeNoSymbol,
			right:      bpeNoSymbol,
			createRank: 0,
			nextPrefix: bpeNoSymbol,
			byteLen:    1,
		}
		tokenBytes[uid] = []byte{byte(b)}
	}

	merges := make([]btMergeEntry, 0, len(t.mergeRank))
	for _, slot := range e.mergeTable {
		if slot.key == 0 {
			continue
		}
		if slot.rank >= math.MaxUint32-2 {
			return nil
		}
		merges = append(merges, btMergeEntry{
			left:   uint32((slot.key >> 32) - 1),
			right:  uint32((slot.key & 0xffffffff) - 1),
			rank:   slot.rank,
			merged: slot.merged,
		})
	}
	if len(merges) == 0 {
		return nil
	}

	sort.Slice(merges, func(i, j int) bool {
		return merges[i].rank < merges[j].rank
	})
	for i := 1; i < len(merges); i++ {
		if merges[i].rank == merges[i-1].rank {
			return nil
		}
	}

	for _, m := range merges {
		if m.left >= e.vocabLen || m.right >= e.vocabLen {
			continue
		}
		if info[m.left].createRank == bpeNoSymbol || info[m.right].createRank == bpeNoSymbol {
			continue
		}
		if m.merged >= e.vocabLen {
			return nil
		}
		cr := m.rank + 1
		if cr <= info[m.left].createRank || cr <= info[m.right].createRank {
			return nil
		}
		if !btIsValidBoundary(e, info, m.left, m.right) {
			continue
		}
		if info[m.merged].createRank != bpeNoSymbol {
			return nil
		}
		lBytes := tokenBytes[m.left]
		rBytes := tokenBytes[m.right]
		combined := make([]byte, len(lBytes)+len(rBytes))
		copy(combined, lBytes)
		copy(combined[len(lBytes):], rBytes)
		tokenBytes[m.merged] = combined
		info[m.merged] = btTokenInfo{
			left:       m.left,
			right:      m.right,
			createRank: cr,
			nextPrefix: bpeNoSymbol,
			byteLen:    uint32(len(combined)),
		}
	}

	for _, m := range merges {
		if m.left >= e.vocabLen || m.right >= e.vocabLen {
			continue
		}
		if info[m.left].createRank == bpeNoSymbol || info[m.right].createRank == bpeNoSymbol {
			continue
		}
		if m.merged >= e.vocabLen {
			return nil
		}
		cr := m.rank + 1
		if cr <= info[m.left].createRank || cr <= info[m.right].createRank {
			return nil
		}
		if info[m.merged].createRank != bpeNoSymbol && (info[m.merged].left != m.left || info[m.merged].right != m.right) {
			if btIsValidBoundary(e, info, m.left, m.right) {
				return nil
			}
		}
	}

	buildNodes := make([]btBuildNode, 257)
	buildNodes[0].token = bpeNoSymbol
	for b := 0; b < 256; b++ {
		buildNodes[b+1].token = byteToToken[b]
	}

	for uid := uint32(0); uid < e.vocabLen; uid++ {
		if info[uid].createRank == bpeNoSymbol || info[uid].byteLen <= 1 {
			continue
		}
		bs := tokenBytes[uid]
		cur := uint32(bs[0]) + 1
		for i := 1; i < len(bs); i++ {
			ch := bs[i]
			if buildNodes[cur].children == nil {
				buildNodes[cur].children = make(map[byte]uint32, 2)
			}
			nxt, ok := buildNodes[cur].children[ch]
			if !ok {
				nxt = uint32(len(buildNodes))
				buildNodes = append(buildNodes, btBuildNode{token: bpeNoSymbol})
				buildNodes[cur].children[ch] = nxt
			}
			cur = nxt
		}
		if buildNodes[cur].token != bpeNoSymbol && buildNodes[cur].token != uid {
			return nil
		}
		buildNodes[cur].token = uid
	}

	bt := &bpeBacktrack{
		engine:      e,
		info:        info,
		byteToToken: byteToToken,
		nodes:       make([]btTrieNode, 1, len(buildNodes)),
	}
	bt.nodes[0].token = bpeNoSymbol
	bt.scratchPool.New = func() any {
		return &btScratch{}
	}

	oldToNew := make([]uint32, len(buildNodes))
	queue := make([]uint32, 0, len(buildNodes))
	for b := 0; b < 256; b++ {
		oldIdx := uint32(b) + 1
		if len(buildNodes[oldIdx].children) == 0 {
			continue
		}
		newIdx := uint32(len(bt.nodes))
		bt.nodes = append(bt.nodes, btTrieNode{token: buildNodes[oldIdx].token})
		bt.rootNode[b] = newIdx
		oldToNew[oldIdx] = newIdx
		queue = append(queue, oldIdx)
	}

	var keysBuf [256]byte
	for head := 0; head < len(queue); head++ {
		oldIdx := queue[head]
		newIdx := oldToNew[oldIdx]
		children := buildNodes[oldIdx].children
		if len(children) == 0 {
			continue
		}
		keys := keysBuf[:0]
		for ch := range children {
			keys = append(keys, ch)
		}
		sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
		bt.nodes[newIdx].edgeStart = uint32(len(bt.edgeBytes))
		bt.nodes[newIdx].edgeCount = uint16(len(keys))
		for _, ch := range keys {
			childOld := children[ch]
			childNew := uint32(len(bt.nodes))
			bt.nodes = append(bt.nodes, btTrieNode{token: buildNodes[childOld].token})
			oldToNew[childOld] = childNew
			bt.edgeBytes = append(bt.edgeBytes, ch)
			bt.edgeNext = append(bt.edgeNext, childNew)
			queue = append(queue, childOld)
		}
	}

	for uid := uint32(0); uid < e.vocabLen; uid++ {
		if info[uid].createRank == bpeNoSymbol || info[uid].byteLen <= 1 {
			continue
		}
		bs := tokenBytes[uid]
		lastValid := byteToToken[bs[0]]
		nodeIdx := bt.rootNode[bs[0]]
		for i := 1; i < len(bs)-1; i++ {
			nextIdx, ok := bt.stepNode(nodeIdx, bs[i])
			if !ok {
				return nil
			}
			nodeIdx = nextIdx
			if tok := bt.nodes[nodeIdx].token; tok != bpeNoSymbol {
				lastValid = tok
			}
		}
		bt.info[uid].nextPrefix = lastValid
	}

	return bt
}

func btIsValidBoundary(e *bpeEngine, info []btTokenInfo, t1, t2 uint32) bool {
	var limit uint32
	for {
		r1 := info[t1].createRank
		r2 := info[t2].createRank
		if r1 == 0 && r2 == 0 {
			return true
		}
		if r1 > r2 {
			limit = r1
			t1 = info[t1].right
		} else {
			limit = r2 + 1
			t2 = info[t2].left
		}
		if rank, _, ok := e.lookupMerge(t1, t2); ok && rank+1 < limit {
			return false
		}
	}
}

func (bt *bpeBacktrack) stepNode(nodeIdx uint32, ch byte) (uint32, bool) {
	node := bt.nodes[nodeIdx]
	cnt := int(node.edgeCount)
	if cnt == 0 {
		return 0, false
	}
	start := int(node.edgeStart)
	eb := bt.edgeBytes[start : start+cnt]
	if cnt <= 8 {
		for i := 0; i < cnt; i++ {
			if eb[i] == ch {
				return bt.edgeNext[start+i], true
			}
			if eb[i] > ch {
				return 0, false
			}
		}
		return 0, false
	}
	lo, hi := 0, cnt
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if eb[mid] < ch {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo < cnt && eb[lo] == ch {
		return bt.edgeNext[start+lo], true
	}
	return 0, false
}

func (bt *bpeBacktrack) longestMatch(piece string, pos int) uint32 {
	b0 := piece[pos]
	best := bt.byteToToken[b0]
	nodeIdx := bt.rootNode[b0]
	if nodeIdx == 0 {
		return best
	}
	for i := pos + 1; i < len(piece); i++ {
		nextIdx, ok := bt.stepNode(nodeIdx, piece[i])
		if !ok {
			break
		}
		nodeIdx = nextIdx
		if tok := bt.nodes[nodeIdx].token; tok != bpeNoSymbol {
			best = tok
		}
	}
	return best
}

func (bt *bpeBacktrack) isValidTokenPair(t1, t2 uint32) bool {
	e := bt.engine
	info := bt.info
	limit := uint32(math.MaxUint32)
	for {
		if rank, _, ok := e.lookupMerge(t1, t2); ok && rank+1 < limit {
			return false
		}
		r1 := info[t1].createRank
		r2 := info[t2].createRank
		if r1 == 0 && r2 == 0 {
			return true
		}
		if r1 > r2 {
			limit = r1
			t1 = info[t1].right
		} else {
			limit = r2 + 1
			t2 = info[t2].left
		}
	}
}

func (bt *bpeBacktrack) encodeSmall(piece string, dst *[bpeSmallCap]uint32) (int, bool) {
	n := len(piece)
	if n == 0 {
		return 0, true
	}
	var dead uint64
	count := 0
	pos := 0
	nextTok := bt.longestMatch(piece, 0)
	info := bt.info

	for {
		endPos := pos + int(info[nextTok].byteLen)
		if (endPos == n || (dead&(uint64(1)<<uint(endPos))) == 0) &&
			(count == 0 || bt.isValidTokenPair(dst[count-1], nextTok)) {
			dst[count] = nextTok
			count++
			pos = endPos
			if pos == n {
				return count, true
			}
			nextTok = bt.longestMatch(piece, pos)
			continue
		}

		shorter := info[nextTok].nextPrefix
		if shorter != bpeNoSymbol {
			nextTok = shorter
			continue
		}

		for {
			dead |= uint64(1) << uint(pos)
			if count == 0 {
				return 0, false
			}
			count--
			prev := dst[count]
			pos -= int(info[prev].byteLen)
			nextTok = info[prev].nextPrefix
			if nextTok != bpeNoSymbol {
				break
			}
		}
	}
}

func (bt *bpeBacktrack) encodeLarge(piece string, sc *btScratch) ([]uint32, bool) {
	n := len(piece)
	if n == 0 {
		return sc.tokens[:0], true
	}
	words := (n + 64) >> 6
	if cap(sc.dead) < words {
		sc.dead = make([]uint64, words)
	} else {
		sc.dead = sc.dead[:words]
		clear(sc.dead)
	}
	dead := sc.dead
	tokens := sc.tokens[:0]
	pos := 0
	nextTok := bt.longestMatch(piece, 0)
	info := bt.info

	for {
		endPos := pos + int(info[nextTok].byteLen)
		if (endPos == n || (dead[endPos>>6]&(uint64(1)<<(uint(endPos)&63))) == 0) &&
			(len(tokens) == 0 || bt.isValidTokenPair(tokens[len(tokens)-1], nextTok)) {
			tokens = append(tokens, nextTok)
			pos = endPos
			if pos == n {
				sc.tokens = tokens
				return tokens, true
			}
			nextTok = bt.longestMatch(piece, pos)
			continue
		}

		shorter := info[nextTok].nextPrefix
		if shorter != bpeNoSymbol {
			nextTok = shorter
			continue
		}

		for {
			dead[pos>>6] |= uint64(1) << (uint(pos) & 63)
			if len(tokens) == 0 {
				sc.tokens = tokens[:0]
				return nil, false
			}
			prev := tokens[len(tokens)-1]
			tokens = tokens[:len(tokens)-1]
			pos -= int(info[prev].byteLen)
			nextTok = info[prev].nextPrefix
			if nextTok != bpeNoSymbol {
				break
			}
		}
	}
}

func (bt *bpeBacktrack) getScratch() *btScratch {
	return bt.scratchPool.Get().(*btScratch)
}

func (bt *bpeBacktrack) putScratch(sc *btScratch) {
	if cap(sc.tokens) > bpeMaxPoolCap {
		sc.tokens = nil
	} else {
		sc.tokens = sc.tokens[:0]
	}
	if cap(sc.dead) > bpeMaxPoolCap>>6 {
		sc.dead = nil
	} else {
		sc.dead = sc.dead[:0]
	}
	bt.scratchPool.Put(sc)
}

func (bt *bpeBacktrack) appendLargePiece(t *Tokenizer, e *bpeEngine, ids []int, piece string, addedCheck func(int) bool) ([]int, bool, error) {
	sc := bt.getScratch()
	toks, ok := bt.encodeLarge(piece, sc)
	if !ok {
		bt.putScratch(sc)
		return ids, false, nil
	}
	if addedCheck == nil {
		for _, uid := range toks {
			ids = append(ids, int(uid))
		}
		bt.putScratch(sc)
		return ids, true, nil
	}
	origLen := len(ids)
	for _, uid := range toks {
		var err error
		ids, err = e.appendCheckedVocabID(t, ids, uid, addedCheck)
		if err != nil {
			bt.putScratch(sc)
			if err == errBPEFallbackSlow {
				out, slowErr := e.appendByteLevelPieceSlow(t, ids[:origLen], piece, addedCheck)
				return out, true, slowErr
			}
			return nil, true, err
		}
	}
	bt.putScratch(sc)
	return ids, true, nil
}
