package tokenizer

import "math/bits"

const (
	daChildBit      uint32 = 1 << 8
	daCheckMask     uint32 = 0x1FF
	daBaseShift            = 9
	daMaxOpenBlocks        = 16
)

type daState struct {
	baseCheck uint32
	fail      int32
	out       int32
}

type daAC struct {
	states    []daState
	trieNodes int
}

type daTrieEdge struct {
	label byte
	next  int32
}

type daTrieNode struct {
	edges []daTrieEdge
	out   int32
}

type daBlock struct {
	usedMask [4]uint64
	usedBase [4]uint64
	numEmpty uint16
}

func (d *daAC) step(state int32, b byte) (int32, bool) {
	next := (d.states[state].baseCheck >> daBaseShift) ^ uint32(b)
	if d.states[next].baseCheck&daCheckMask == daChildBit|uint32(b) {
		return int32(next), true
	}
	return 0, false
}

func findTrieEdge(edges []daTrieEdge, label byte) (int, bool) {
	lo, hi := 0, len(edges)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if edges[mid].label < label {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	if lo < len(edges) && edges[lo].label == label {
		return lo, true
	}
	return lo, false
}

func buildDoubleArrayAC(tokens []specialToken) daAC {
	nodes := make([]daTrieNode, 1, 1+len(tokens))
	nodes[0].out = -1

	for idx, tok := range tokens {
		if len(tok.content) == 0 {
			continue
		}
		cur := int32(0)
		for i := 0; i < len(tok.content); i++ {
			b := tok.content[i]
			pos, ok := findTrieEdge(nodes[cur].edges, b)
			if ok {
				cur = nodes[cur].edges[pos].next
				continue
			}
			next := int32(len(nodes))
			nodes = append(nodes, daTrieNode{out: -1})
			edges := append(nodes[cur].edges, daTrieEdge{})
			copy(edges[pos+1:], edges[pos:])
			edges[pos] = daTrieEdge{label: b, next: next}
			nodes[cur].edges = edges
			cur = next
		}
		nodes[cur].out = betterAddedOutput(tokens, nodes[cur].out, int32(idx))
	}

	if len(nodes) <= 1 {
		return daAC{}
	}

	initBlocks := (len(nodes) + 255) / 256
	if initBlocks < 1 {
		initBlocks = 1
	}
	blocks := make([]daBlock, 1, initBlocks)
	blocks[0].usedMask[0] = 1
	blocks[0].usedBase[0] = 1
	blocks[0].numEmpty = 255

	states := make([]daState, 256, initBlocks*256)
	for i := range states {
		states[i].out = -1
	}

	openBlocks := make([]int, 1, daMaxOpenBlocks)
	openBlocks[0] = 0

	allocBase := func(edges []daTrieEdge) uint32 {
		need := uint16(len(edges))
		c0 := uint32(edges[0].label)
		for oi := 0; oi < len(openBlocks); oi++ {
			bi := openBlocks[oi]
			blk := &blocks[bi]
			if blk.numEmpty < need {
				continue
			}
			for w := 0; w < 4; w++ {
				free := ^blk.usedMask[w]
				for free != 0 {
					bit := bits.TrailingZeros64(free)
					free &= free - 1
					off := uint32(w*64+bit) ^ c0
					if blk.usedBase[off>>6]&(uint64(1)<<(off&63)) != 0 {
						continue
					}
					ok := true
					for i := 1; i < len(edges); i++ {
						s := off ^ uint32(edges[i].label)
						if blk.usedMask[s>>6]&(uint64(1)<<(s&63)) != 0 {
							ok = false
							break
						}
					}
					if ok {
						blk.usedBase[off>>6] |= uint64(1) << (off & 63)
						for i := 0; i < len(edges); i++ {
							s := off ^ uint32(edges[i].label)
							blk.usedMask[s>>6] |= uint64(1) << (s & 63)
						}
						blk.numEmpty -= need
						if blk.numEmpty == 0 {
							openBlocks[oi] = openBlocks[len(openBlocks)-1]
							openBlocks = openBlocks[:len(openBlocks)-1]
						}
						return uint32(bi<<8) | off
					}
				}
			}
		}

		bi := len(blocks)
		blocks = append(blocks, daBlock{numEmpty: 256})
		oldLen := len(states)
		states = append(states, make([]daState, 256)...)
		for i := oldLen; i < len(states); i++ {
			states[i].out = -1
		}
		blk := &blocks[bi]
		blk.usedBase[0] = 1
		for i := 0; i < len(edges); i++ {
			s := uint32(edges[i].label)
			blk.usedMask[s>>6] |= uint64(1) << (s & 63)
		}
		blk.numEmpty -= need
		if blk.numEmpty > 0 {
			if len(openBlocks) < daMaxOpenBlocks {
				openBlocks = append(openBlocks, bi)
			} else {
				evict := 0
				minEmpty := blocks[openBlocks[0]].numEmpty
				for oi := 1; oi < len(openBlocks); oi++ {
					if e := blocks[openBlocks[oi]].numEmpty; e < minEmpty {
						minEmpty = e
						evict = oi
					}
				}
				openBlocks[evict] = bi
			}
		}
		return uint32(bi << 8)
	}

	trieToDA := make([]int32, len(nodes))
	queue := make([]int32, 0, len(nodes))
	queue = append(queue, 0)

	for head := 0; head < len(queue); head++ {
		u := queue[head]
		uDA := trieToDA[u]
		states[uDA].out = nodes[u].out
		edges := nodes[u].edges
		if len(edges) == 0 {
			continue
		}
		base := allocBase(edges)
		states[uDA].baseCheck |= base << daBaseShift
		for _, e := range edges {
			vDA := int32(base ^ uint32(e.label))
			states[vDA].baseCheck = daChildBit | uint32(e.label)
			trieToDA[e.next] = vDA
			queue = append(queue, e.next)
		}
	}

	states[0].fail = 0
	for _, e := range nodes[0].edges {
		states[trieToDA[e.next]].fail = 0
	}
	for head := 1; head < len(queue); head++ {
		u := queue[head]
		uDA := trieToDA[u]
		fDA := states[uDA].fail
		for _, e := range nodes[u].edges {
			vDA := trieToDA[e.next]
			c := e.label
			wantCheck := daChildBit | uint32(c)
			f := fDA
			for {
				next := (states[f].baseCheck >> daBaseShift) ^ uint32(c)
				if states[next].baseCheck&daCheckMask == wantCheck {
					f = int32(next)
					break
				}
				if f == 0 {
					break
				}
				f = states[f].fail
			}
			states[vDA].fail = f
			states[vDA].out = betterAddedOutput(tokens, states[vDA].out, states[f].out)
		}
	}

	if cap(states) > len(states) {
		compact := make([]daState, len(states))
		copy(compact, states)
		states = compact
	}

	return daAC{
		states:    states,
		trieNodes: len(nodes),
	}
}
