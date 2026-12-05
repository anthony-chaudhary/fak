// Clean-room Go re-expression of the compressed token-trie + byte-level Earley
// parser state machine emitting per-step token allow-list masks for structured
// output. No upstream Rust source is copied.
package gateway

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
)

var (
	// ErrUnsupportedGrammar is returned when a schema, regex, or CFG construct is
	// outside the supported bounded grammar surface.
	ErrUnsupportedGrammar = errors.New("gateway: unsupported grammar construct")
	// ErrInvalidGrammar is returned when a grammar definition is malformed or
	// produces an empty language.
	ErrInvalidGrammar = errors.New("gateway: invalid grammar")
	// ErrInvalidTokenTrie is returned when token-trie construction receives an
	// invalid vocabulary, EOS id, or decoder.
	ErrInvalidTokenTrie = errors.New("gateway: invalid token trie")
	// ErrGrammarRejectedToken is returned when CommitToken receives a token ID
	// disallowed by the current parser state.
	ErrGrammarRejectedToken = errors.New("gateway: token rejected by grammar")
	// ErrGrammarStopped is returned when advancing an engine that already
	// committed its stop/EOS token.
	ErrGrammarStopped = errors.New("gateway: grammar parser already stopped")
)

const (
	maxGrammarVocabSize    = 512 * 1024
	maxGrammarTokenBytes   = 4096
	maxGrammarSchemaBytes  = 64 * 1024
	maxGrammarSchemaDepth  = 32
	maxGrammarRules        = 4096
	maxGrammarProds        = 16384
	maxGrammarRegexBytes   = 4096
	maxGrammarRegexProgram = 8192
	maxGrammarNFASize      = 32768
	maxGrammarDFAStates    = 4096
	maxGrammarArrayBound   = 64
	maxGrammarStringBound  = 64
	maxGrammarChartBytes   = 256 * 1024
	maxGrammarChartItems   = 8192
	maxGrammarForcedBytes  = 1024
)

// TokenByteDecoder maps a vocabulary token ID to its decoded byte sequence.
// Callers may inject any tokenizer implementing TokenBytes(id int) []byte.
type TokenByteDecoder interface {
	TokenBytes(id int) []byte
}

// GrammarRecognizer is the byte-level push/pop parser contract traversed by
// TokenTrie during mask computation (adapted from toktrie::Recognizer).
type GrammarRecognizer interface {
	TryPushByte(b byte) bool
	PopBytes(n int)
	AllowEOS() bool
}

// TokenMaskBitset is a compact 64-bit word bitset over [0, vocabSize) storing
// allowed token IDs for one decoding step (adapted from toktrie::SimpleVob).
type TokenMaskBitset struct {
	vocabSize int
	words     []uint64
}

// NewTokenMaskBitset allocates an empty allow-list bitset for vocabSize tokens.
func NewTokenMaskBitset(vocabSize int) *TokenMaskBitset {
	if vocabSize < 0 {
		vocabSize = 0
	}
	numWords := (vocabSize + 63) / 64
	return &TokenMaskBitset{
		vocabSize: vocabSize,
		words:     make([]uint64, numWords),
	}
}

// VocabSize returns the vocabulary capacity covered by this bitset.
func (b *TokenMaskBitset) VocabSize() int {
	if b == nil {
		return 0
	}
	return b.vocabSize
}

// Clear resets every token bit to disallowed.
func (b *TokenMaskBitset) Clear() {
	if b == nil {
		return
	}
	clear(b.words)
}

// SetAll allows every token ID in [0, vocabSize).
func (b *TokenMaskBitset) SetAll() {
	if b == nil || b.vocabSize == 0 {
		return
	}
	for i := range b.words {
		b.words[i] = ^uint64(0)
	}
	if rem := b.vocabSize & 63; rem != 0 {
		b.words[len(b.words)-1] = (uint64(1) << rem) - 1
	}
}

// Allow marks tokenID as permitted if within [0, vocabSize).
func (b *TokenMaskBitset) Allow(tokenID int) {
	if b == nil || tokenID < 0 || tokenID >= b.vocabSize {
		return
	}
	b.words[tokenID>>6] |= uint64(1) << (tokenID & 63)
}

// Disallow marks tokenID as forbidden if within [0, vocabSize).
func (b *TokenMaskBitset) Disallow(tokenID int) {
	if b == nil || tokenID < 0 || tokenID >= b.vocabSize {
		return
	}
	b.words[tokenID>>6] &^= uint64(1) << (tokenID & 63)
}

// Contains reports whether tokenID is permitted in the bitset.
func (b *TokenMaskBitset) Contains(tokenID int) bool {
	if b == nil || tokenID < 0 || tokenID >= b.vocabSize {
		return false
	}
	return (b.words[tokenID>>6] & (uint64(1) << (tokenID & 63))) != 0
}

// Count returns the number of allowed token IDs.
func (b *TokenMaskBitset) Count() int {
	if b == nil {
		return 0
	}
	total := 0
	for _, w := range b.words {
		total += bits.OnesCount64(w)
	}
	return total
}

// AllowedIDs materializes the sorted slice of allowed token IDs.
func (b *TokenMaskBitset) AllowedIDs() []int {
	if b == nil {
		return nil
	}
	out := make([]int, 0, b.Count())
	for wi, w := range b.words {
		base := wi << 6
		for w != 0 {
			bit := bits.TrailingZeros64(w)
			out = append(out, base+bit)
			w &= w - 1
		}
	}
	return out
}

// AllowedMap materializes the allow-list as a map[int]bool compatible with
// ApplyGrammarMaskWithMonotonicity.
func (b *TokenMaskBitset) AllowedMap() map[int]bool {
	if b == nil {
		return nil
	}
	out := make(map[int]bool, b.Count())
	for wi, w := range b.words {
		base := wi << 6
		for w != 0 {
			bit := bits.TrailingZeros64(w)
			out[base+bit] = true
			w &= w - 1
		}
	}
	return out
}

// Clone returns an independent copy of the bitset.
func (b *TokenMaskBitset) Clone() *TokenMaskBitset {
	if b == nil {
		return nil
	}
	cp := &TokenMaskBitset{
		vocabSize: b.vocabSize,
		words:     make([]uint64, len(b.words)),
	}
	copy(cp.words, b.words)
	return cp
}

// Equal reports whether b and other represent the exact same vocab size and
// allowed token set.
func (b *TokenMaskBitset) Equal(other *TokenMaskBitset) bool {
	if b == nil || other == nil {
		return b == other
	}
	if b.vocabSize != other.vocabSize {
		return false
	}
	return slices.Equal(b.words, other.words)
}

// ApplyToLogits masks logits in place using the bitset while enforcing domain
// monotonicity: tokens that were already -inf stay -inf even if allowed by
// the grammar mask.
func (b *TokenMaskBitset) ApplyToLogits(logits []float32) (GrammarMaskDomainMonotonicityReceipt, error) {
	var receipt GrammarMaskDomainMonotonicityReceipt
	if b == nil {
		return receipt, fmt.Errorf("%w: nil token mask bitset", ErrInvalidTokenTrie)
	}
	n := len(logits)
	if n == 0 {
		return receipt, fmt.Errorf("logits must not be empty")
	}
	negInf := float32(math.Inf(-1))
	origInfCount := 0
	finalInfCount := 0
	for i, v := range logits {
		wasInf := math.IsInf(float64(v), -1)
		if wasInf {
			origInfCount++
			finalInfCount++
			continue
		}
		if !b.Contains(i) {
			logits[i] = negInf
			finalInfCount++
		}
	}
	receipt = GrammarMaskDomainMonotonicityReceipt{
		VocabSize:              n,
		OriginalInfiniteTokens: origInfCount,
		FinalInfiniteTokens:    finalInfCount,
		WidenedTokens:          0,
		DomainMonotonicityOK:   true,
	}
	return receipt, nil
}

type trieNode struct {
	byteVal     byte
	tokenID     int32
	dupIndex    int32
	subtreeSize int32
}

// TokenTrie is an immutable compressed pre-order prefix trie over vocabulary
// token bytes (adapted from toktrie::TokTrie). During ComputeBias, rejecting a
// byte transition skips the entire child subtree in O(1) via subtreeSize.
type TokenTrie struct {
	vocabSize   int
	eosToken    int
	maxTokenLen int
	special     map[int]bool
	nodes       []trieNode
	dupTokens   [][]int
	pieces      [][]byte
}

type trieEntry struct {
	piece []byte
	id    int
}

// NewTokenTrie builds an immutable TokenTrie from a TokenByteDecoder over token
// IDs [0, vocabSize). eosTokenID < 0 disables EOS admission; eosTokenID >= 0
// binds EOS exclusively to GrammarRecognizer.AllowEOS() and excludes it (along
// with any specialTokens) from byte-prefix matching.
func NewTokenTrie(vocabSize, eosTokenID int, dec TokenByteDecoder, specialTokens ...int) (*TokenTrie, error) {
	if dec == nil {
		return nil, fmt.Errorf("%w: nil TokenByteDecoder", ErrInvalidTokenTrie)
	}
	if vocabSize <= 0 || vocabSize > maxGrammarVocabSize {
		return nil, fmt.Errorf("%w: vocab size %d out of range [1, %d]", ErrInvalidTokenTrie, vocabSize, maxGrammarVocabSize)
	}
	if eosTokenID >= vocabSize {
		return nil, fmt.Errorf("%w: eos token %d >= vocab size %d", ErrInvalidTokenTrie, eosTokenID, vocabSize)
	}
	specMap := make(map[int]bool, len(specialTokens)+1)
	if eosTokenID >= 0 {
		specMap[eosTokenID] = true
	}
	for _, id := range specialTokens {
		if id < 0 || id >= vocabSize {
			return nil, fmt.Errorf("%w: special token %d out of range [0, %d)", ErrInvalidTokenTrie, id, vocabSize)
		}
		specMap[id] = true
	}

	pieces := make([][]byte, vocabSize)
	entries := make([]trieEntry, 0, vocabSize)
	maxLen := 0
	for id := 0; id < vocabSize; id++ {
		raw := dec.TokenBytes(id)
		if len(raw) > maxGrammarTokenBytes {
			return nil, fmt.Errorf("%w: token %d byte length %d exceeds %d", ErrInvalidTokenTrie, id, len(raw), maxGrammarTokenBytes)
		}
		if len(raw) > 0 {
			cp := append([]byte(nil), raw...)
			pieces[id] = cp
			if !specMap[id] {
				entries = append(entries, trieEntry{piece: cp, id: id})
				if len(cp) > maxLen {
					maxLen = len(cp)
				}
			}
		}
	}
	slices.SortFunc(entries, func(a, b trieEntry) int {
		if c := bytes.Compare(a.piece, b.piece); c != 0 {
			return c
		}
		return a.id - b.id
	})

	t := &TokenTrie{
		vocabSize:   vocabSize,
		eosToken:    eosTokenID,
		maxTokenLen: maxLen,
		special:     specMap,
		pieces:      pieces,
		nodes:       make([]trieNode, 1, len(entries)+1),
	}
	t.nodes[0] = trieNode{tokenID: -1, dupIndex: -1}
	t.buildSubtree(0, entries, 0)
	t.nodes[0].subtreeSize = int32(len(t.nodes))
	return t, nil
}

// NewTokenTrieFromPieces constructs a TokenTrie from an explicit slice of token
// byte pieces.
func NewTokenTrieFromPieces(pieces [][]byte, eosTokenID int, specialTokens ...int) (*TokenTrie, error) {
	return NewTokenTrie(len(pieces), eosTokenID, sliceTokenDecoder(pieces), specialTokens...)
}

type sliceTokenDecoder [][]byte

func (d sliceTokenDecoder) TokenBytes(id int) []byte {
	if id < 0 || id >= len(d) {
		return nil
	}
	return d[id]
}

func (t *TokenTrie) buildSubtree(nodeIdx int, entries []trieEntry, depth int) {
	i := 0
	for i < len(entries) && len(entries[i].piece) == depth {
		id := entries[i].id
		if t.nodes[nodeIdx].tokenID < 0 {
			t.nodes[nodeIdx].tokenID = int32(id)
		} else {
			if t.nodes[nodeIdx].dupIndex < 0 {
				t.nodes[nodeIdx].dupIndex = int32(len(t.dupTokens))
				t.dupTokens = append(t.dupTokens, []int{id})
			} else {
				idx := t.nodes[nodeIdx].dupIndex
				t.dupTokens[idx] = append(t.dupTokens[idx], id)
			}
		}
		i++
	}
	for i < len(entries) {
		b := entries[i].piece[depth]
		j := i + 1
		for j < len(entries) && entries[j].piece[depth] == b {
			j++
		}
		childIdx := len(t.nodes)
		t.nodes = append(t.nodes, trieNode{
			byteVal:  b,
			tokenID:  -1,
			dupIndex: -1,
		})
		t.buildSubtree(childIdx, entries[i:j], depth+1)
		t.nodes[childIdx].subtreeSize = int32(len(t.nodes) - childIdx)
		i = j
	}
}

// VocabSize returns the vocabulary size covered by this trie.
func (t *TokenTrie) VocabSize() int { return t.vocabSize }

// EOSTokenID returns the configured EOS token ID, or < 0 if disabled.
func (t *TokenTrie) EOSTokenID() int { return t.eosToken }

// NodeCount returns the total number of compressed prefix nodes in the trie.
func (t *TokenTrie) NodeCount() int { return len(t.nodes) }

// TokenBytes returns a defensive copy of tokenID's decoded bytes, or nil if
// unknown or zero-byte.
func (t *TokenTrie) TokenBytes(tokenID int) []byte {
	if t == nil || tokenID < 0 || tokenID >= len(t.pieces) || len(t.pieces[tokenID]) == 0 {
		return nil
	}
	return append([]byte(nil), t.pieces[tokenID]...)
}

// AllowedTokens allocates a fresh TokenMaskBitset populated via ComputeBias.
func (t *TokenTrie) AllowedTokens(r GrammarRecognizer) (*TokenMaskBitset, error) {
	if t == nil {
		return nil, fmt.Errorf("%w: nil TokenTrie", ErrInvalidTokenTrie)
	}
	out := NewTokenMaskBitset(t.vocabSize)
	if err := t.ComputeBias(r, out); err != nil {
		return nil, err
	}
	return out, nil
}

// ComputeBias traverses the prefix trie with r, writing every token ID admitted
// by r into out. Rejected prefix subtrees are skipped in O(1) via subtreeSize,
// and r is popped back to its exact entry state on return.
func (t *TokenTrie) ComputeBias(r GrammarRecognizer, out *TokenMaskBitset) error {
	if t == nil {
		return fmt.Errorf("%w: nil TokenTrie", ErrInvalidTokenTrie)
	}
	if r == nil {
		return fmt.Errorf("%w: nil GrammarRecognizer", ErrInvalidTokenTrie)
	}
	if out == nil || out.vocabSize != t.vocabSize {
		return fmt.Errorf("%w: bitset vocab size mismatch", ErrInvalidTokenTrie)
	}
	out.Clear()
	if t.eosToken >= 0 && r.AllowEOS() {
		out.Allow(t.eosToken)
	}
	if len(t.nodes) <= 1 {
		return nil
	}

	type walkFrame struct {
		nextChild int
		end       int
		pushed    bool
	}
	stackCap := min(t.maxTokenLen+1, 64)
	stack := make([]walkFrame, 0, stackCap)
	stack = append(stack, walkFrame{
		nextChild: 1,
		end:       int(t.nodes[0].subtreeSize),
		pushed:    false,
	})
	for len(stack) > 0 {
		top := &stack[len(stack)-1]
		if top.nextChild >= top.end {
			if top.pushed {
				r.PopBytes(1)
			}
			stack = stack[:len(stack)-1]
			continue
		}
		childIdx := top.nextChild
		child := &t.nodes[childIdx]
		childEnd := childIdx + int(child.subtreeSize)
		top.nextChild = childEnd
		if !r.TryPushByte(child.byteVal) {
			continue
		}
		if child.tokenID >= 0 {
			out.Allow(int(child.tokenID))
			if child.dupIndex >= 0 {
				for _, dupID := range t.dupTokens[child.dupIndex] {
					out.Allow(dupID)
				}
			}
		}
		if childIdx+1 < childEnd {
			stack = append(stack, walkFrame{
				nextChild: childIdx + 1,
				end:       childEnd,
				pushed:    true,
			})
		} else {
			r.PopBytes(1)
		}
	}
	return nil
}

// GreedyMatchForced consumes as much of forced as possible using longest valid
// token prefixes present in the trie without overshooting forced.
func (t *TokenTrie) GreedyMatchForced(forced []byte) []int {
	if t == nil || len(forced) == 0 || len(t.nodes) <= 1 {
		return nil
	}
	var tokens []int
	pos := 0
	for pos < len(forced) {
		nodeIdx := 0
		bestToken := -1
		bestEnd := pos
		for cur := pos; cur < len(forced); cur++ {
			b := forced[cur]
			childIdx := t.findChild(nodeIdx, b)
			if childIdx < 0 {
				break
			}
			nodeIdx = childIdx
			if t.nodes[nodeIdx].tokenID >= 0 {
				bestToken = int(t.nodes[nodeIdx].tokenID)
				bestEnd = cur + 1
			}
		}
		if bestToken < 0 {
			break
		}
		tokens = append(tokens, bestToken)
		pos = bestEnd
	}
	return tokens
}

func (t *TokenTrie) findChild(nodeIdx int, b byte) int {
	child := nodeIdx + 1
	end := nodeIdx + int(t.nodes[nodeIdx].subtreeSize)
	for child < end {
		n := &t.nodes[child]
		if n.byteVal == b {
			return child
		}
		if n.byteVal > b {
			return -1
		}
		child += int(n.subtreeSize)
	}
	return -1
}

// --- Byte-level CFG & Earley Parser State Machine ---

type byteSet [4]uint64

func (s *byteSet) add(b byte) {
	s[b>>6] |= uint64(1) << (b & 63)
}

func (s *byteSet) addRange(lo, hi byte) {
	for b := int(lo); b <= int(hi); b++ {
		s.add(byte(b))
	}
}

func (s byteSet) has(b byte) bool {
	return (s[b>>6] & (uint64(1) << (b & 63))) != 0
}

func (s byteSet) empty() bool {
	return (s[0] | s[1] | s[2] | s[3]) == 0
}

func (s byteSet) singleByte() (byte, bool) {
	count := bits.OnesCount64(s[0]) + bits.OnesCount64(s[1]) + bits.OnesCount64(s[2]) + bits.OnesCount64(s[3])
	if count != 1 {
		return 0, false
	}
	for wi := 0; wi < 4; wi++ {
		if s[wi] != 0 {
			return byte((wi << 6) + bits.TrailingZeros64(s[wi])), true
		}
	}
	return 0, false
}

func (s *byteSet) orWith(other byteSet) {
	s[0] |= other[0]
	s[1] |= other[1]
	s[2] |= other[2]
	s[3] |= other[3]
}

func singleByteSet(b byte) byteSet {
	var s byteSet
	s.add(b)
	return s
}

type cfgSym struct {
	isTerm bool
	rule   int
	term   byteSet
}

type cfgProd struct {
	lhs int
	rhs []cfgSym
}

type cfgRule struct {
	name  string
	prods []int
}

// CompiledGrammar is an immutable, pruned byte-level context-free grammar ready
// to drive GrammarParser / GrammarMaskEngine.
type CompiledGrammar struct {
	startRule int
	rules     []cfgRule
	prods     []cfgProd
	nullable  []bool
}

// RuleCount returns the number of grammar rules in the compiled CFG.
func (g *CompiledGrammar) RuleCount() int {
	if g == nil {
		return 0
	}
	return len(g.rules)
}

// ProdCount returns the number of grammar productions in the compiled CFG.
func (g *CompiledGrammar) ProdCount() int {
	if g == nil {
		return 0
	}
	return len(g.prods)
}

type cfgBuilder struct {
	rules   []cfgRule
	prods   []cfgProd
	ruleMap map[string]int
}

func newCFGBuilder() *cfgBuilder {
	return &cfgBuilder{ruleMap: make(map[string]int)}
}

func (b *cfgBuilder) newRule(name string) (int, error) {
	if len(b.rules) >= maxGrammarRules {
		return -1, fmt.Errorf("%w: rule count exceeds limit %d", ErrUnsupportedGrammar, maxGrammarRules)
	}
	id := len(b.rules)
	b.rules = append(b.rules, cfgRule{name: name})
	return id, nil
}

func (b *cfgBuilder) namedRule(name string) (int, error) {
	if id, ok := b.ruleMap[name]; ok {
		return id, nil
	}
	id, err := b.newRule(name)
	if err != nil {
		return -1, err
	}
	b.ruleMap[name] = id
	return id, nil
}

func (b *cfgBuilder) addProd(lhs int, rhs ...cfgSym) error {
	if len(b.prods) >= maxGrammarProds {
		return fmt.Errorf("%w: production count exceeds limit %d", ErrUnsupportedGrammar, maxGrammarProds)
	}
	if len(rhs) > 4095 {
		return fmt.Errorf("%w: production rhs length exceeds limit", ErrUnsupportedGrammar)
	}
	pid := len(b.prods)
	b.prods = append(b.prods, cfgProd{lhs: lhs, rhs: rhs})
	b.rules[lhs].prods = append(b.rules[lhs].prods, pid)
	return nil
}

func (b *cfgBuilder) addLiteralProd(lhs int, lit []byte) error {
	rhs := make([]cfgSym, len(lit))
	for i, ch := range lit {
		rhs[i] = cfgSym{isTerm: true, term: singleByteSet(ch)}
	}
	return b.addProd(lhs, rhs...)
}

func (b *cfgBuilder) finalize(startRule int) (*CompiledGrammar, error) {
	if startRule < 0 || startRule >= len(b.rules) {
		return nil, fmt.Errorf("%w: invalid start rule", ErrInvalidGrammar)
	}
	numRules := len(b.rules)
	productive := make([]bool, numRules)
	changed := true
	for changed {
		changed = false
		for _, p := range b.prods {
			if productive[p.lhs] {
				continue
			}
			ok := true
			for _, sym := range p.rhs {
				if sym.isTerm {
					if sym.term.empty() {
						ok = false
						break
					}
					continue
				}
				if !productive[sym.rule] {
					ok = false
					break
				}
			}
			if ok {
				productive[p.lhs] = true
				changed = true
			}
		}
	}
	if !productive[startRule] {
		return nil, fmt.Errorf("%w: grammar produces empty language", ErrInvalidGrammar)
	}

	// Keep only productive productions and rules reachable from startRule.
	prodOK := make([]bool, len(b.prods))
	for pid, p := range b.prods {
		if !productive[p.lhs] {
			continue
		}
		ok := true
		for _, sym := range p.rhs {
			if sym.isTerm {
				if sym.term.empty() {
					ok = false
					break
				}
			} else if !productive[sym.rule] {
				ok = false
				break
			}
		}
		prodOK[pid] = ok
	}

	reachable := make([]bool, numRules)
	reachable[startRule] = true
	queue := []int{startRule}
	for len(queue) > 0 {
		r := queue[0]
		queue = queue[1:]
		for _, pid := range b.rules[r].prods {
			if !prodOK[pid] {
				continue
			}
			for _, sym := range b.prods[pid].rhs {
				if !sym.isTerm && !reachable[sym.rule] {
					reachable[sym.rule] = true
					queue = append(queue, sym.rule)
				}
			}
		}
	}

	remap := make([]int, numRules)
	for i := range remap {
		remap[i] = -1
	}
	var rules []cfgRule
	for oldID := 0; oldID < numRules; oldID++ {
		if reachable[oldID] && productive[oldID] {
			remap[oldID] = len(rules)
			rules = append(rules, cfgRule{name: b.rules[oldID].name})
		}
	}
	var prods []cfgProd
	for pid, p := range b.prods {
		if !prodOK[pid] || remap[p.lhs] < 0 {
			continue
		}
		newLHS := remap[p.lhs]
		newRHS := make([]cfgSym, len(p.rhs))
		for i, sym := range p.rhs {
			if sym.isTerm {
				newRHS[i] = sym
			} else {
				newRHS[i] = cfgSym{rule: remap[sym.rule]}
			}
		}
		newPID := len(prods)
		prods = append(prods, cfgProd{lhs: newLHS, rhs: newRHS})
		rules[newLHS].prods = append(rules[newLHS].prods, newPID)
	}

	nullable := make([]bool, len(rules))
	changed = true
	for changed {
		changed = false
		for _, p := range prods {
			if nullable[p.lhs] {
				continue
			}
			ok := true
			for _, sym := range p.rhs {
				if sym.isTerm || !nullable[sym.rule] {
					ok = false
					break
				}
			}
			if ok {
				nullable[p.lhs] = true
				changed = true
			}
		}
	}

	return &CompiledGrammar{
		startRule: remap[startRule],
		rules:     rules,
		prods:     prods,
		nullable:  nullable,
	}, nil
}
