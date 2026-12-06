package tokenizer

import "strings"

type addedMatcher struct {
	tokens          []specialToken
	da              daAC
	firstMask       [4]uint64
	bigramMask      *[1024]uint64
	firstByteCount  int
	firstByte0      byte
	firstByte1      byte
	minPatLen       int
	maxPatLen       int
	emptyIdx        int
	addedIDs        []bool
	addedIDOverflow map[int]bool
}

func compileAddedMatcher(tokens []specialToken, vocabLen int) *addedMatcher {
	m := &addedMatcher{
		emptyIdx: -1,
	}
	if len(tokens) == 0 {
		return m
	}
	m.tokens = append([]specialToken(nil), tokens...)

	if vocabLen > 0 {
		m.addedIDs = make([]bool, vocabLen)
	}
	for _, tok := range m.tokens {
		if tok.id >= 0 && tok.id < len(m.addedIDs) {
			m.addedIDs[tok.id] = true
		} else {
			if m.addedIDOverflow == nil {
				m.addedIDOverflow = make(map[int]bool)
			}
			m.addedIDOverflow[tok.id] = true
		}
	}

	for idx, tok := range m.tokens {
		l := len(tok.content)
		if l == 0 {
			if m.emptyIdx < 0 {
				m.emptyIdx = idx
			}
			continue
		}
		if m.minPatLen == 0 || l < m.minPatLen {
			m.minPatLen = l
		}
		if l > m.maxPatLen {
			m.maxPatLen = l
		}
		first := tok.content[0]
		bit := uint64(1) << (first & 63)
		if m.firstMask[first>>6]&bit == 0 {
			m.firstMask[first>>6] |= bit
			switch m.firstByteCount {
			case 0:
				m.firstByte0 = first
			case 1:
				m.firstByte1 = first
			}
			m.firstByteCount++
		}
	}

	if m.firstByteCount == 0 {
		return m
	}

	if m.firstByteCount > 2 && m.minPatLen >= 2 {
		mask := new([1024]uint64)
		for _, tok := range m.tokens {
			if len(tok.content) >= 2 {
				pair := uint16(tok.content[0])<<8 | uint16(tok.content[1])
				mask[pair>>6] |= uint64(1) << (pair & 63)
			}
		}
		m.bigramMask = mask
	}

	m.da = buildDoubleArrayAC(m.tokens)
	return m
}

func betterAddedOutput(tokens []specialToken, cur, cand int32) int32 {
	if cand < 0 {
		return cur
	}
	if cur < 0 {
		return cand
	}
	curLen := len(tokens[cur].content)
	candLen := len(tokens[cand].content)
	if candLen > curLen || (candLen == curLen && cand < cur) {
		return cand
	}
	return cur
}

func (m *addedMatcher) isAddedID(id int) bool {
	if m == nil {
		return false
	}
	if id >= 0 && id < len(m.addedIDs) {
		return m.addedIDs[id]
	}
	return m.addedIDOverflow[id]
}

func (m *addedMatcher) find(text string) (int, specialToken) {
	n := len(text)
	if m == nil || len(m.tokens) == 0 {
		return n, specialToken{}
	}
	if m.emptyIdx >= 0 {
		bestIdx := m.emptyIdx
		if bestIdx == 0 || n == 0 || m.firstByteCount == 0 {
			return 0, m.tokens[bestIdx]
		}
		state := int32(0)
		states := m.da.states
		for pos := 0; pos < n; pos++ {
			b := text[pos]
			next := (states[state].baseCheck >> daBaseShift) ^ uint32(b)
			if states[next].baseCheck&daCheckMask != daChildBit|uint32(b) {
				break
			}
			state = int32(next)
			if out := states[state].out; out >= 0 && len(m.tokens[out].content) == pos+1 && int(out) < bestIdx {
				bestIdx = int(out)
			}
		}
		return 0, m.tokens[bestIdx]
	}
	if n < m.minPatLen || m.firstByteCount == 0 {
		return n, specialToken{}
	}

	bestStart := n
	bestIdx := -1
	state := int32(0)
	states := m.da.states
	for pos := 0; pos < n; pos++ {
		if state == 0 {
			switch m.firstByteCount {
			case 1:
				i := strings.IndexByte(text[pos:], m.firstByte0)
				if i < 0 {
					return n, specialToken{}
				}
				pos += i
			case 2:
				i0 := strings.IndexByte(text[pos:], m.firstByte0)
				if i0 < 0 {
					i1 := strings.IndexByte(text[pos:], m.firstByte1)
					if i1 < 0 {
						return n, specialToken{}
					}
					pos += i1
				} else if i0 > 0 {
					if i1 := strings.IndexByte(text[pos:pos+i0], m.firstByte1); i1 >= 0 {
						pos += i1
					} else {
						pos += i0
					}
				}
			default:
				if mask := m.bigramMask; mask != nil {
					if pos+1 >= n {
						return n, specialToken{}
					}
					pair := uint16(text[pos])<<8 | uint16(text[pos+1])
					for mask[pair>>6]&(uint64(1)<<(pair&63)) == 0 {
						pos++
						if pos+1 >= n {
							return n, specialToken{}
						}
						pair = (pair << 8) | uint16(text[pos+1])
					}
				} else {
					for pos < n {
						b := text[pos]
						if m.firstMask[b>>6]&(uint64(1)<<(b&63)) != 0 {
							break
						}
						pos++
					}
					if pos >= n {
						return n, specialToken{}
					}
				}
			}
		}

		b := text[pos]
		wantCheck := daChildBit | uint32(b)
		for {
			next := (states[state].baseCheck >> daBaseShift) ^ uint32(b)
			if states[next].baseCheck&daCheckMask == wantCheck {
				state = int32(next)
				break
			}
			if state == 0 {
				break
			}
			state = states[state].fail
			if bestIdx >= 0 && state == 0 {
				return bestStart, m.tokens[bestIdx]
			}
		}
		if out := states[state].out; out >= 0 {
			start := pos + 1 - len(m.tokens[out].content)
			if start < bestStart || (start == bestStart && int(out) < bestIdx) {
				bestStart = start
				bestIdx = int(out)
			}
		}
		if bestIdx >= 0 && pos+1-m.maxPatLen > bestStart {
			return bestStart, m.tokens[bestIdx]
		}
	}
	if bestIdx >= 0 {
		return bestStart, m.tokens[bestIdx]
	}
	return n, specialToken{}
}
