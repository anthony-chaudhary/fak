package gateway

import (
	"fmt"
	"regexp/syntax"
	"slices"
	"unicode/utf8"
)

type regexNFANode struct {
	eps       []int32
	beginOnly []int32
	endOnly   []int32
	edges     []regexByteEdge
	match     bool
}

type regexByteEdge struct {
	lo, hi byte
	to     int32
}

type regexNFA struct {
	nodes []regexNFANode
}

func (n *regexNFA) newNode() (int32, error) {
	if len(n.nodes) >= maxGrammarNFASize {
		return -1, fmt.Errorf("%w: regex NFA exceeds %d states", ErrUnsupportedGrammar, maxGrammarNFASize)
	}
	id := int32(len(n.nodes))
	n.nodes = append(n.nodes, regexNFANode{})
	return id, nil
}

func (n *regexNFA) addSequence(from int32, seq []byteRange, to int32) error {
	cur := from
	for i, br := range seq {
		next := to
		if i+1 < len(seq) {
			var err error
			next, err = n.newNode()
			if err != nil {
				return err
			}
		}
		n.nodes[cur].edges = append(n.nodes[cur].edges, regexByteEdge{
			lo: br.lo,
			hi: br.hi,
			to: next,
		})
		cur = next
	}
	return nil
}

type byteRange struct {
	lo, hi byte
}

type runeRange struct {
	lo, hi rune
}

func appendUTF8Sequences(dst [][]byteRange, lo, hi rune) [][]byteRange {
	if lo > hi {
		return dst
	}
	if lo < 0 {
		lo = 0
	}
	if hi > utf8.MaxRune {
		hi = utf8.MaxRune
	}
	if lo <= 0xDFFF && hi >= 0xD800 {
		if lo < 0xD800 {
			dst = appendUTF8Sequences(dst, lo, 0xD7FF)
		}
		if hi > 0xDFFF {
			dst = appendUTF8Sequences(dst, 0xE000, hi)
		}
		return dst
	}

	buckets := [][2]rune{
		{0x00, 0x7F},
		{0x80, 0x7FF},
		{0x800, 0xD7FF},
		{0xE000, 0xFFFF},
		{0x10000, utf8.MaxRune},
	}
	for _, b := range buckets {
		a := max(lo, b[0])
		z := min(hi, b[1])
		if a > z {
			continue
		}
		var sb [utf8.UTFMax]byte
		var eb [utf8.UTFMax]byte
		sn := utf8.EncodeRune(sb[:], a)
		en := utf8.EncodeRune(eb[:], z)
		dst = splitFixedUTF8Ranges(dst, sb[:sn], eb[:en], nil)
	}
	return dst
}

func splitFixedUTF8Ranges(dst [][]byteRange, start, end []byte, prefix []byteRange) [][]byteRange {
	if len(start) == 0 {
		seq := make([]byteRange, len(prefix))
		copy(seq, prefix)
		return append(dst, seq)
	}
	if start[0] == end[0] {
		return splitFixedUTF8Ranges(dst, start[1:], end[1:], append(prefix, byteRange{lo: start[0], hi: start[0]}))
	}
	if len(start) == 1 {
		seq := make([]byteRange, len(prefix)+1)
		copy(seq, prefix)
		seq[len(prefix)] = byteRange{lo: start[0], hi: end[0]}
		return append(dst, seq)
	}

	midLo := start[0]
	midHi := end[0]
	isMinCont := true
	for _, b := range start[1:] {
		if b != 0x80 {
			isMinCont = false
			break
		}
	}
	isMaxCont := true
	for _, b := range end[1:] {
		if b != 0xBF {
			isMaxCont = false
			break
		}
	}

	if !isMinCont {
		maxTail := make([]byte, len(start)-1)
		for i := range maxTail {
			maxTail[i] = 0xBF
		}
		dst = splitFixedUTF8Ranges(dst, start[1:], maxTail, append(prefix, byteRange{lo: start[0], hi: start[0]}))
		midLo++
	}
	if midLo <= midHi {
		effHi := midHi
		if !isMaxCont {
			effHi--
		}
		if midLo <= effHi {
			seq := make([]byteRange, len(prefix)+len(start))
			copy(seq, prefix)
			seq[len(prefix)] = byteRange{lo: midLo, hi: effHi}
			for i := 1; i < len(start); i++ {
				seq[len(prefix)+i] = byteRange{lo: 0x80, hi: 0xBF}
			}
			dst = append(dst, seq)
		}
	}
	if !isMaxCont {
		minTail := make([]byte, len(end)-1)
		for i := range minTail {
			minTail[i] = 0x80
		}
		dst = splitFixedUTF8Ranges(dst, minTail, end[1:], append(prefix, byteRange{lo: end[0], hi: end[0]}))
	}
	return dst
}

func buildRegexNFA(prog *syntax.Prog) (*regexNFA, error) {
	n := &regexNFA{nodes: make([]regexNFANode, len(prog.Inst))}
	for pc := range prog.Inst {
		inst := &prog.Inst[pc]
		node := &n.nodes[pc]
		switch inst.Op {
		case syntax.InstAlt, syntax.InstAltMatch:
			node.eps = []int32{int32(inst.Out), int32(inst.Arg)}
		case syntax.InstCapture, syntax.InstNop:
			node.eps = []int32{int32(inst.Out)}
		case syntax.InstEmptyWidth:
			cond := syntax.EmptyOp(inst.Arg)
			if cond&^(syntax.EmptyBeginText|syntax.EmptyEndText) != 0 {
				return nil, fmt.Errorf("%w: unsupported regex assertion", ErrUnsupportedGrammar)
			}
			if cond == 0 {
				node.eps = append(node.eps, int32(inst.Out))
			} else if cond == syntax.EmptyBeginText {
				node.beginOnly = append(node.beginOnly, int32(inst.Out))
			} else if cond == syntax.EmptyEndText {
				node.endOnly = append(node.endOnly, int32(inst.Out))
			} else {
				inter, err := n.newNode()
				if err != nil {
					return nil, err
				}
				n.nodes[pc].beginOnly = append(n.nodes[pc].beginOnly, inter)
				n.nodes[inter].endOnly = append(n.nodes[inter].endOnly, int32(inst.Out))
			}
		case syntax.InstMatch:
			node.match = true
		case syntax.InstFail:
		case syntax.InstRune, syntax.InstRune1, syntax.InstRuneAny, syntax.InstRuneAnyNotNL:
			for _, rr := range regexRuneRanges(inst) {
				for _, seq := range appendUTF8Sequences(nil, rr.lo, rr.hi) {
					if err := n.addSequence(int32(pc), seq, int32(inst.Out)); err != nil {
						return nil, err
					}
				}
			}
		default:
			return nil, fmt.Errorf("%w: unsupported regex opcode %d", ErrUnsupportedGrammar, inst.Op)
		}
	}
	return n, nil
}

func regexRuneRanges(inst *syntax.Inst) []runeRange {
	switch inst.Op {
	case syntax.InstRune1:
		return []runeRange{{lo: inst.Rune[0], hi: inst.Rune[0]}}
	case syntax.InstRuneAny:
		return []runeRange{{lo: 0, hi: utf8.MaxRune}}
	case syntax.InstRuneAnyNotNL:
		return []runeRange{{lo: 0, hi: '\n' - 1}, {lo: '\n' + 1, hi: utf8.MaxRune}}
	default:
		out := make([]runeRange, 0, len(inst.Rune)/2)
		for i := 0; i+1 < len(inst.Rune); i += 2 {
			out = append(out, runeRange{lo: inst.Rune[i], hi: inst.Rune[i+1]})
		}
		return out
	}
}

type byteDFA struct {
	start  int
	accept []bool
	trans  [][256]int
}

func determinizeRegexNFA(n *regexNFA, startPC int32) (*byteDFA, error) {
	closure := func(seeds []int32, atBegin bool) []int32 {
		seen := make(map[int32]bool, len(seeds)*2+4)
		queue := make([]int32, 0, len(seeds)*2+4)
		for _, s := range seeds {
			if !seen[s] {
				seen[s] = true
				queue = append(queue, s)
			}
		}
		for i := 0; i < len(queue); i++ {
			cur := queue[i]
			node := &n.nodes[cur]
			for _, next := range node.eps {
				if !seen[next] {
					seen[next] = true
					queue = append(queue, next)
				}
			}
			if atBegin {
				for _, next := range node.beginOnly {
					if !seen[next] {
						seen[next] = true
						queue = append(queue, next)
					}
				}
			}
		}
		slices.Sort(queue)
		return queue
	}

	canAccept := func(state []int32, atBegin bool) bool {
		seen := make(map[int32]bool, len(state)*2)
		queue := make([]int32, 0, len(state)*2)
		for _, s := range state {
			seen[s] = true
			queue = append(queue, s)
		}
		for i := 0; i < len(queue); i++ {
			cur := queue[i]
			node := &n.nodes[cur]
			if node.match {
				return true
			}
			for _, next := range node.eps {
				if !seen[next] {
					seen[next] = true
					queue = append(queue, next)
				}
			}
			for _, next := range node.endOnly {
				if !seen[next] {
					seen[next] = true
					queue = append(queue, next)
				}
			}
			if atBegin {
				for _, next := range node.beginOnly {
					if !seen[next] {
						seen[next] = true
						queue = append(queue, next)
					}
				}
			}
		}
		return false
	}

	setKey := func(s []int32, atBegin bool) string {
		buf := make([]byte, 1+4*len(s))
		if atBegin {
			buf[0] = 1
		}
		for i, v := range s {
			o := 1 + 4*i
			buf[o] = byte(v)
			buf[o+1] = byte(v >> 8)
			buf[o+2] = byte(v >> 16)
			buf[o+3] = byte(v >> 24)
		}
		return string(buf)
	}

	startSet := closure([]int32{startPC}, true)
	stateMap := map[string]int{setKey(startSet, true): 0}
	type workItem struct {
		set     []int32
		atBegin bool
	}
	work := []workItem{{set: startSet, atBegin: true}}
	dfa := &byteDFA{start: 0}

	for q := 0; q < len(work); q++ {
		item := work[q]
		dfa.accept = append(dfa.accept, canAccept(item.set, item.atBegin))
		var row [256]int
		for b := range row {
			row[b] = -1
		}

		var buckets [256][]int32
		for _, s := range item.set {
			for _, e := range n.nodes[s].edges {
				for b := int(e.lo); b <= int(e.hi); b++ {
					buckets[b] = append(buckets[b], e.to)
				}
			}
		}

		localCache := make(map[string]int)
		for b := 0; b < 256; b++ {
			if len(buckets[b]) == 0 {
				continue
			}
			slices.Sort(buckets[b])
			buckets[b] = slices.Compact(buckets[b])
			nextSet := closure(buckets[b], false)
			k := setKey(nextSet, false)
			if tid, ok := localCache[k]; ok {
				row[b] = tid
				continue
			}
			tid, exists := stateMap[k]
			if !exists {
				if len(work) >= maxGrammarDFAStates {
					return nil, fmt.Errorf("%w: regex DFA exceeds %d states", ErrUnsupportedGrammar, maxGrammarDFAStates)
				}
				tid = len(work)
				stateMap[k] = tid
				work = append(work, workItem{set: nextSet, atBegin: false})
			}
			localCache[k] = tid
			row[b] = tid
		}
		dfa.trans = append(dfa.trans, row)
	}
	return dfa, nil
}

func trimByteDFA(dfa *byteDFA) *byteDFA {
	numStates := len(dfa.accept)
	if numStates == 0 {
		return dfa
	}
	rev := make([][]int, numStates)
	for q := 0; q < numStates; q++ {
		for b := 0; b < 256; b++ {
			to := dfa.trans[q][b]
			if to >= 0 {
				rev[to] = append(rev[to], q)
			}
		}
	}
	coAccess := make([]bool, numStates)
	var queue []int
	for q := 0; q < numStates; q++ {
		if dfa.accept[q] {
			coAccess[q] = true
			queue = append(queue, q)
		}
	}
	for i := 0; i < len(queue); i++ {
		q := queue[i]
		for _, prev := range rev[q] {
			if !coAccess[prev] {
				coAccess[prev] = true
				queue = append(queue, prev)
			}
		}
	}
	if !coAccess[dfa.start] {
		return &byteDFA{start: -1}
	}

	remap := make([]int, numStates)
	for i := range remap {
		remap[i] = -1
	}
	var out byteDFA
	out.start = 0
	for q := 0; q < numStates; q++ {
		if coAccess[q] {
			remap[q] = len(out.accept)
			out.accept = append(out.accept, dfa.accept[q])
		}
	}
	out.trans = make([][256]int, len(out.accept))
	for q := 0; q < numStates; q++ {
		nq := remap[q]
		if nq < 0 {
			continue
		}
		for b := 0; b < 256; b++ {
			to := dfa.trans[q][b]
			if to >= 0 && remap[to] >= 0 {
				out.trans[nq][b] = remap[to]
			} else {
				out.trans[nq][b] = -1
			}
		}
	}
	out.start = remap[dfa.start]
	return &out
}

func (b *cfgBuilder) addDFALeftLinear(name string, dfa *byteDFA, jsonEscaped bool) (int, error) {
	if dfa.start < 0 || len(dfa.accept) == 0 {
		return -1, fmt.Errorf("%w: pattern %q cannot match any valid output", ErrInvalidGrammar, name)
	}
	numStates := len(dfa.accept)
	entryRules := make([]int, numStates)
	for q := 0; q < numStates; q++ {
		r, err := b.newRule(fmt.Sprintf("%s_s%d", name, q))
		if err != nil {
			return -1, err
		}
		entryRules[q] = r
	}
	if err := b.addProd(entryRules[dfa.start]); err != nil {
		return -1, err
	}

	for q := 0; q < numStates; q++ {
		byTarget := make(map[int]byteSet)
		for ch := 0; ch < 256; ch++ {
			to := dfa.trans[q][ch]
			if to < 0 {
				continue
			}
			if jsonEscaped {
				if esc, ok := jsonEscapeForByte(byte(ch)); ok {
					if err := b.addProd(
						entryRules[to],
						cfgSym{rule: entryRules[q]},
						cfgSym{isTerm: true, term: singleByteSet('\\')},
						cfgSym{isTerm: true, term: singleByteSet(esc)},
					); err != nil {
						return -1, err
					}
					continue
				}
				if ch < 0x20 || ch == '"' || ch == '\\' {
					continue
				}
			}
			bs := byTarget[to]
			bs.add(byte(ch))
			byTarget[to] = bs
		}
		targets := make([]int, 0, len(byTarget))
		for to := range byTarget {
			targets = append(targets, to)
		}
		slices.Sort(targets)
		for _, to := range targets {
			if err := b.addProd(
				entryRules[to],
				cfgSym{rule: entryRules[q]},
				cfgSym{isTerm: true, term: byTarget[to]},
			); err != nil {
				return -1, err
			}
		}
	}

	matchRule, err := b.newRule(name)
	if err != nil {
		return -1, err
	}
	for q := 0; q < numStates; q++ {
		if dfa.accept[q] {
			if err := b.addProd(matchRule, cfgSym{rule: entryRules[q]}); err != nil {
				return -1, err
			}
		}
	}
	return matchRule, nil
}

func jsonEscapeForByte(b byte) (byte, bool) {
	switch b {
	case '"':
		return '"', true
	case '\\':
		return '\\', true
	case '\b':
		return 'b', true
	case '\f':
		return 'f', true
	case '\n':
		return 'n', true
	case '\r':
		return 'r', true
	case '\t':
		return 't', true
	default:
		return 0, false
	}
}

func compileRegexSyntaxDFA(re *syntax.Regexp) (*byteDFA, error) {
	simplified := re.Simplify()
	if regexASTSize(simplified) > maxGrammarRegexProgram {
		return nil, fmt.Errorf("%w: regex syntax tree exceeds %d nodes", ErrUnsupportedGrammar, maxGrammarRegexProgram)
	}
	prog, err := syntax.Compile(simplified)
	if err != nil {
		return nil, fmt.Errorf("%w: regex compile failed: %v", ErrInvalidGrammar, err)
	}
	if len(prog.Inst) > maxGrammarRegexProgram {
		return nil, fmt.Errorf("%w: regex program exceeds %d instructions", ErrUnsupportedGrammar, maxGrammarRegexProgram)
	}
	nfa, err := buildRegexNFA(prog)
	if err != nil {
		return nil, err
	}
	dfa, err := determinizeRegexNFA(nfa, int32(prog.Start))
	if err != nil {
		return nil, err
	}
	trimmed := trimByteDFA(dfa)
	if trimmed.start < 0 {
		return nil, fmt.Errorf("%w: regex matches empty language", ErrInvalidGrammar)
	}
	return trimmed, nil
}

func regexASTSize(re *syntax.Regexp) int {
	if re == nil {
		return 0
	}
	size := 1
	switch re.Op {
	case syntax.OpLiteral:
		size += len(re.Rune)
	case syntax.OpRepeat:
		cnt := re.Max
		if cnt < 0 {
			cnt = re.Min + 1
		}
		size += max(cnt, 1) * regexASTSize(re.Sub[0])
	default:
		for _, sub := range re.Sub {
			size += regexASTSize(sub)
		}
	}
	return min(size, maxGrammarRegexProgram+1)
}

func CompileRegexGrammar(pattern string) (*CompiledGrammar, error) {
	if len(pattern) > maxGrammarRegexBytes {
		return nil, fmt.Errorf("%w: regex length %d exceeds limit %d", ErrUnsupportedGrammar, len(pattern), maxGrammarRegexBytes)
	}
	re, err := syntax.Parse(pattern, syntax.Perl)
	if err != nil {
		return nil, fmt.Errorf("%w: invalid regex: %v", ErrInvalidGrammar, err)
	}
	if regexASTSize(re) > maxGrammarRegexProgram {
		return nil, fmt.Errorf("%w: expanded regex exceeds limit", ErrUnsupportedGrammar)
	}
	dfa, err := compileRegexSyntaxDFA(re)
	if err != nil {
		return nil, err
	}
	b := newCFGBuilder()
	startRule, err := b.addDFALeftLinear("regex", dfa, false)
	if err != nil {
		return nil, err
	}
	return b.finalize(startRule)
}

func CompileChoiceGrammar(choices []string) (*CompiledGrammar, error) {
	if len(choices) == 0 {
		return nil, fmt.Errorf("%w: choices must not be empty", ErrInvalidGrammar)
	}
	sorted := append([]string(nil), choices...)
	slices.Sort(sorted)
	sorted = slices.Compact(sorted)

	b := newCFGBuilder()
	root, err := b.newRule("choice_root")
	if err != nil {
		return nil, err
	}
	if err := buildChoiceTrieRules(b, root, sorted, 0); err != nil {
		return nil, err
	}
	return b.finalize(root)
}

func buildChoiceTrieRules(b *cfgBuilder, ruleID int, choices []string, depth int) error {
	i := 0
	if i < len(choices) && len(choices[i]) == depth {
		if err := b.addProd(ruleID); err != nil {
			return err
		}
		i++
	}
	for i < len(choices) {
		ch := choices[i][depth]
		j := i + 1
		for j < len(choices) && choices[j][depth] == ch {
			j++
		}
		childRule, err := b.newRule(fmt.Sprintf("choice_%d_%d", ruleID, ch))
		if err != nil {
			return err
		}
		if err := b.addProd(ruleID, cfgSym{isTerm: true, term: singleByteSet(ch)}, cfgSym{rule: childRule}); err != nil {
			return err
		}
		if err := buildChoiceTrieRules(b, childRule, choices[i:j], depth+1); err != nil {
			return err
		}
		i = j
	}
	return nil
}
