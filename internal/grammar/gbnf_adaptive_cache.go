package grammar

import (
	"unicode/utf8"
)

type gbnfClassCache struct {
	accepted  []uint64
	uncertain []uint64
}

type gbnfAdaptiveCache struct {
	trie    *vocabTrie
	classes []*gbnfClassCache
	vocab   int
}

func newGBNFAdaptiveCache(decoded [][]byte, eos int, numClasses int) *gbnfAdaptiveCache {
	trie := newVocabTrie(len(decoded), func(id int) []byte { return decoded[id] })
	return &gbnfAdaptiveCache{
		trie:    trie,
		classes: make([]*gbnfClassCache, numClasses),
		vocab:   len(decoded),
	}
}

func setBit(bits []uint64, id int) {
	if id >= 0 && id < len(bits)*64 {
		bits[id/64] |= 1 << (uint(id) % 64)
	}
}

func bitSet(bits []uint64, id int) bool {
	if id < 0 || id >= len(bits)*64 {
		return false
	}
	return bits[id/64]&(1<<(uint(id)%64)) != 0
}

func orBits(a, b []uint64) []uint64 {
	if len(a) == 0 {
		out := make([]uint64, len(b))
		copy(out, b)
		return out
	}
	if len(b) == 0 {
		return a
	}
	if len(a) != len(b) {
		n := max(len(a), len(b))
		aa := make([]uint64, n)
		bb := make([]uint64, n)
		copy(aa, a)
		copy(bb, b)
		a, b = aa, bb
	}
	for i := range a {
		a[i] |= b[i]
	}
	return a
}

func (c *gbnfAdaptiveCache) classEntry(p *gbnfProgram, classID int, work *gbnfWork) (*gbnfClassCache, error) {
	if c.classes[classID] != nil {
		return c.classes[classID], nil
	}
	entry := &gbnfClassCache{
		accepted:  make([]uint64, (c.vocab+63)/64),
		uncertain: make([]uint64, (c.vocab+63)/64),
	}
	for i := 0; i < len(c.trie.ids); {
		piece := c.trie.pieces[i]
		id := c.trie.ids[i]
		pruned := false
		completed := false
		for k := 1; k <= len(piece) && k <= utf8.UTFMax; k++ {
			if err := work.spend(1); err != nil {
				return nil, err
			}
			lo, hi, complete, valid := gbnfUTF8Prefix(piece[:k])
			if !valid {
				i = c.trie.prefixEnd(i+1, piece[:k])
				pruned = true
				break
			}
			ok, err := p.classOverlaps(classID, lo, hi, work)
			if err != nil {
				return nil, err
			}
			if !ok {
				i = c.trie.prefixEnd(i+1, piece[:k])
				pruned = true
				break
			}
			if complete {
				if k == len(piece) {
					setBit(entry.accepted, id)
				} else {
					setBit(entry.uncertain, id)
				}
				completed = true
				break
			}
		}
		if pruned {
			continue
		}
		if !completed {
			setBit(entry.accepted, id)
		}
		i++
	}
	c.classes[classID] = entry
	return entry, nil
}

func (c *gbnfAdaptiveCache) maskState(p *gbnfProgram, state gbnfState, work *gbnfWork) ([]uint64, []uint64, bool, error) {
	if state.pendingLen != 0 {
		return nil, nil, false, nil
	}
	needClosureCheck := false
	for _, stack := range state.stacks {
		if len(stack) >= 2 && stack[len(stack)-2].ref >= 0 {
			needClosureCheck = true
			break
		}
	}
	if needClosureCheck {
		allSeeds := make([][]gbnfSymbol, 0, len(state.stacks))
		for _, stack := range state.stacks {
			if len(stack) > 0 {
				allSeeds = append(allSeeds, stack[:len(stack)-1])
			}
		}
		if _, err := p.closure(allSeeds, &gbnfWork{left: work.left}); err != nil {
			return nil, nil, false, nil
		}
	}
	var accepted, uncertain []uint64
	var seen map[int]struct{}
	firstClass := -1
	copied := false
	for _, stack := range state.stacks {
		if len(stack) == 0 {
			continue
		}
		cid := stack[len(stack)-1].class
		if cid == firstClass {
			continue
		}
		if firstClass < 0 {
			firstClass = cid
		} else {
			if seen == nil {
				seen = map[int]struct{}{firstClass: {}}
			}
			if _, ok := seen[cid]; ok {
				continue
			}
			seen[cid] = struct{}{}
		}
		entry, err := c.classEntry(p, cid, work)
		if err != nil {
			return nil, nil, false, err
		}
		if accepted == nil {
			accepted = entry.accepted
			uncertain = entry.uncertain
			continue
		}
		if !copied {
			acc := make([]uint64, len(accepted))
			unc := make([]uint64, len(uncertain))
			copy(acc, accepted)
			copy(unc, uncertain)
			accepted, uncertain = acc, unc
			copied = true
		}
		accepted = orBits(accepted, entry.accepted)
		uncertain = orBits(uncertain, entry.uncertain)
	}
	return accepted, uncertain, true, nil
}
