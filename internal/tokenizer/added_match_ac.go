package tokenizer

import "strings"

type addedMatcher struct {
	tokens          []specialToken
	trans           [][256]int32
	stateDepth      []int32
	stateOut        []int32
	firstMask       [4]uint64
	firstByteCount  int
	firstByte0      byte
	firstByte1      byte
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

	initCap := 1 + len(m.tokens)
	m.trans = make([][256]int32, 1, initCap)
	m.stateDepth = make([]int32, 1, initCap)
	m.stateOut = make([]int32, 1, initCap)
	m.stateOut[0] = -1

	for idx, tok := range m.tokens {
		if len(tok.content) == 0 {
			if m.emptyIdx < 0 {
				m.emptyIdx = idx
			}
			continue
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
		state := int32(0)
		for i := 0; i < len(tok.content); i++ {
			b := tok.content[i]
			next := m.trans[state][b]
			if next == 0 {
				next = int32(len(m.trans))
				m.trans = append(m.trans, [256]int32{})
				m.stateDepth = append(m.stateDepth, int32(i+1))
				m.stateOut = append(m.stateOut, -1)
				m.trans[state][b] = next
			}
			state = next
		}
		m.stateOut[state] = betterAddedOutput(m.tokens, m.stateOut[state], int32(idx))
	}

	if m.firstByteCount == 0 {
		m.trans = nil
		m.stateDepth = nil
		m.stateOut = nil
		return m
	}

	if cap(m.trans) > len(m.trans) {
		trans := make([][256]int32, len(m.trans))
		copy(trans, m.trans)
		m.trans = trans
	}
	if cap(m.stateDepth) > len(m.stateDepth) {
		depth := make([]int32, len(m.stateDepth))
		copy(depth, m.stateDepth)
		m.stateDepth = depth
	}
	if cap(m.stateOut) > len(m.stateOut) {
		out := make([]int32, len(m.stateOut))
		copy(out, m.stateOut)
		m.stateOut = out
	}

	fail := make([]int32, len(m.trans))
	queue := make([]int32, 0, len(m.trans))
	for c := 0; c < 256; c++ {
		if next := m.trans[0][c]; next != 0 {
			queue = append(queue, next)
		}
	}
	for head := 0; head < len(queue); head++ {
		s := queue[head]
		f := fail[s]
		for c := 0; c < 256; c++ {
			if next := m.trans[s][c]; next != 0 {
				fn := m.trans[f][c]
				fail[next] = fn
				m.stateOut[next] = betterAddedOutput(m.tokens, m.stateOut[next], m.stateOut[fn])
				queue = append(queue, next)
			} else {
				m.trans[s][c] = m.trans[f][c]
			}
		}
	}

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
		for pos := 0; pos < n; pos++ {
			state = m.trans[state][text[pos]]
			if int(m.stateDepth[state]) != pos+1 {
				break
			}
			if out := m.stateOut[state]; out >= 0 && len(m.tokens[out].content) == pos+1 && int(out) < bestIdx {
				bestIdx = int(out)
			}
		}
		return 0, m.tokens[bestIdx]
	}
	if n == 0 || m.firstByteCount == 0 {
		return n, specialToken{}
	}

	bestStart := n
	bestIdx := -1
	state := int32(0)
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

		state = m.trans[state][text[pos]]
		if out := m.stateOut[state]; out >= 0 {
			start := pos + 1 - len(m.tokens[out].content)
			if start < bestStart || (start == bestStart && int(out) < bestIdx) {
				bestStart = start
				bestIdx = int(out)
			}
		}
		if bestIdx >= 0 && (pos+1)-int(m.stateDepth[state]) > bestStart {
			return bestStart, m.tokens[bestIdx]
		}
	}
	if bestIdx >= 0 {
		return bestStart, m.tokens[bestIdx]
	}
	return n, specialToken{}
}
