package gateway

import (
	"fmt"
	"math/bits"
)

type earleyItem struct {
	prod   uint32
	dot    uint16
	origin uint32
}

func packEarleyItem(it earleyItem) uint64 {
	return (uint64(it.prod) << 44) | (uint64(it.dot) << 32) | uint64(it.origin)
}

type earleyChart struct {
	items     []earleyItem
	allowed   byteSet
	accepting bool
}

type GrammarParser struct {
	g              *CompiledGrammar
	charts         []earleyChart
	matched        []byte
	seenEpoch      map[uint64]int
	predictedEpoch []int
	epoch          int
}

func NewGrammarParser(g *CompiledGrammar) (*GrammarParser, error) {
	if g == nil || len(g.rules) == 0 {
		return nil, fmt.Errorf("%w: nil or empty compiled grammar", ErrInvalidGrammar)
	}
	p := &GrammarParser{
		g:              g,
		charts:         make([]earleyChart, 1, 32),
		seenEpoch:      make(map[uint64]int, 64),
		predictedEpoch: make([]int, len(g.rules)),
	}
	p.Reset()
	return p, nil
}

func (p *GrammarParser) Reset() {
	if p == nil {
		return
	}
	p.charts = p.charts[:1]
	p.charts[0].items = p.charts[0].items[:0]
	p.charts[0].allowed = byteSet{}
	p.charts[0].accepting = false
	p.matched = p.matched[:0]
	for _, pid := range p.g.rules[p.g.startRule].prods {
		p.charts[0].items = append(p.charts[0].items, earleyItem{
			prod:   uint32(pid),
			dot:    0,
			origin: 0,
		})
	}
	_ = p.closeChart(0)
}

func (p *GrammarParser) Fork() *GrammarParser {
	if p == nil {
		return nil
	}
	chartsCopy := make([]earleyChart, len(p.charts))
	for i := range p.charts {
		items := make([]earleyItem, len(p.charts[i].items))
		copy(items, p.charts[i].items)
		chartsCopy[i] = earleyChart{
			items:     items,
			allowed:   p.charts[i].allowed,
			accepting: p.charts[i].accepting,
		}
	}
	matchedCopy := make([]byte, len(p.matched))
	copy(matchedCopy, p.matched)
	return &GrammarParser{
		g:              p.g,
		charts:         chartsCopy,
		matched:        matchedCopy,
		seenEpoch:      make(map[uint64]int, 64),
		predictedEpoch: make([]int, len(p.g.rules)),
	}
}

func (p *GrammarParser) TryPushByte(b byte) bool {
	if p == nil || len(p.charts) == 0 {
		return false
	}
	if len(p.matched) >= maxGrammarChartBytes {
		return false
	}
	curIdx := len(p.charts) - 1
	cur := &p.charts[curIdx]
	if !cur.allowed.has(b) {
		return false
	}
	nextIdx := curIdx + 1
	if nextIdx < cap(p.charts) {
		p.charts = p.charts[:nextIdx+1]
	} else {
		p.charts = append(p.charts, earleyChart{})
	}
	next := &p.charts[nextIdx]
	next.items = next.items[:0]
	next.allowed = byteSet{}
	next.accepting = false

	prods := p.g.prods
	for _, it := range p.charts[curIdx].items {
		rhs := prods[it.prod].rhs
		if int(it.dot) < len(rhs) && rhs[it.dot].isTerm && rhs[it.dot].term.has(b) {
			next.items = append(next.items, earleyItem{
				prod:   it.prod,
				dot:    it.dot + 1,
				origin: it.origin,
			})
		}
	}
	if !p.closeChart(nextIdx) {
		p.charts = p.charts[:curIdx+1]
		return false
	}
	p.matched = append(p.matched, b)
	return true
}

func (p *GrammarParser) TryPushBytes(s []byte) bool {
	pushed := 0
	for _, b := range s {
		if !p.TryPushByte(b) {
			if pushed > 0 {
				p.PopBytes(pushed)
			}
			return false
		}
		pushed++
	}
	return true
}

func (p *GrammarParser) PopBytes(n int) {
	if p == nil || n <= 0 {
		return
	}
	if n >= len(p.charts) {
		p.Reset()
		return
	}
	p.charts = p.charts[:len(p.charts)-n]
	if n <= len(p.matched) {
		p.matched = p.matched[:len(p.matched)-n]
	} else {
		p.matched = p.matched[:0]
	}
}

func (p *GrammarParser) AllowEOS() bool {
	return p.IsAccepting()
}

func (p *GrammarParser) IsAccepting() bool {
	if p == nil || len(p.charts) == 0 {
		return false
	}
	return p.charts[len(p.charts)-1].accepting
}

func (p *GrammarParser) MatchedBytes() []byte {
	if p == nil || len(p.matched) == 0 {
		return nil
	}
	return append([]byte(nil), p.matched...)
}

func (p *GrammarParser) AllowedNextBytes() [256]bool {
	var out [256]bool
	if p == nil || len(p.charts) == 0 {
		return out
	}
	allowed := p.charts[len(p.charts)-1].allowed
	for wi := 0; wi < 4; wi++ {
		w := allowed[wi]
		base := wi << 6
		for w != 0 {
			bit := bits.TrailingZeros64(w)
			out[base+bit] = true
			w &= w - 1
		}
	}
	return out
}

func (p *GrammarParser) ForcedBytes() []byte {
	if p == nil || len(p.charts) == 0 {
		return nil
	}
	var forced []byte
	pushed := 0
	for len(forced) < maxGrammarForcedBytes {
		cur := &p.charts[len(p.charts)-1]
		if cur.accepting {
			break
		}
		b, ok := cur.allowed.singleByte()
		if !ok {
			break
		}
		if !p.TryPushByte(b) {
			break
		}
		forced = append(forced, b)
		pushed++
	}
	if pushed > 0 {
		p.PopBytes(pushed)
	}
	return forced
}

func (p *GrammarParser) nextEpoch() int {
	p.epoch++
	if p.epoch == 0 || len(p.seenEpoch) > maxGrammarChartItems*2 {
		clear(p.seenEpoch)
		clear(p.predictedEpoch)
		p.epoch = 1
	}
	return p.epoch
}

func (p *GrammarParser) closeChart(k int) bool {
	ch := &p.charts[k]
	if len(ch.items) == 0 {
		return false
	}
	epoch := p.nextEpoch()
	deduped := ch.items[:0]
	for _, it := range ch.items {
		key := packEarleyItem(it)
		if p.seenEpoch[key] != epoch {
			p.seenEpoch[key] = epoch
			deduped = append(deduped, it)
		}
	}
	ch.items = deduped

	enqueue := func(it earleyItem) bool {
		key := packEarleyItem(it)
		if p.seenEpoch[key] == epoch {
			return true
		}
		if len(p.charts[k].items) >= maxGrammarChartItems {
			return false
		}
		p.seenEpoch[key] = epoch
		p.charts[k].items = append(p.charts[k].items, it)
		return true
	}

	prods := p.g.prods
	rules := p.g.rules
	nullable := p.g.nullable
	startRule := p.g.startRule

	for idx := 0; idx < len(p.charts[k].items); idx++ {
		it := p.charts[k].items[idx]
		prod := &prods[it.prod]
		if int(it.dot) == len(prod.rhs) {
			if prod.lhs == startRule && it.origin == 0 {
				p.charts[k].accepting = true
			}
			origin := int(it.origin)
			for j := 0; j < len(p.charts[origin].items); j++ {
				parent := p.charts[origin].items[j]
				parentRHS := prods[parent.prod].rhs
				if int(parent.dot) < len(parentRHS) {
					sym := parentRHS[parent.dot]
					if !sym.isTerm && sym.rule == prod.lhs {
						if !enqueue(earleyItem{
							prod:   parent.prod,
							dot:    parent.dot + 1,
							origin: parent.origin,
						}) {
							return false
						}
					}
				}
			}
			continue
		}

		sym := prod.rhs[it.dot]
		if sym.isTerm {
			p.charts[k].allowed.orWith(sym.term)
			continue
		}

		subRule := sym.rule
		if p.predictedEpoch[subRule] != epoch {
			p.predictedEpoch[subRule] = epoch
			for _, cp := range rules[subRule].prods {
				if !enqueue(earleyItem{
					prod:   uint32(cp),
					dot:    0,
					origin: uint32(k),
				}) {
					return false
				}
			}
		}
		if nullable[subRule] {
			if !enqueue(earleyItem{
				prod:   it.prod,
				dot:    it.dot + 1,
				origin: it.origin,
			}) {
				return false
			}
		}
	}
	return !p.charts[k].allowed.empty() || p.charts[k].accepting
}

type GrammarMaskStep struct {
	Allowed      *TokenMaskBitset
	Accepting    bool
	Stopped      bool
	ForcedBytes  []byte
	ForcedTokens []int
}

type GrammarMaskEngine struct {
	trie    *TokenTrie
	grammar *CompiledGrammar
	parser  *GrammarParser
	maskBuf *TokenMaskBitset
	stopped bool
}

func NewGrammarMaskEngine(trie *TokenTrie, g *CompiledGrammar) (*GrammarMaskEngine, error) {
	if trie == nil {
		return nil, fmt.Errorf("%w: nil TokenTrie", ErrInvalidTokenTrie)
	}
	parser, err := NewGrammarParser(g)
	if err != nil {
		return nil, err
	}
	return &GrammarMaskEngine{
		trie:    trie,
		grammar: g,
		parser:  parser,
		maskBuf: NewTokenMaskBitset(trie.vocabSize),
	}, nil
}

func (e *GrammarMaskEngine) Reset() {
	if e == nil {
		return
	}
	e.stopped = false
	e.parser.Reset()
	e.maskBuf.Clear()
}

func (e *GrammarMaskEngine) Fork() *GrammarMaskEngine {
	if e == nil {
		return nil
	}
	return &GrammarMaskEngine{
		trie:    e.trie,
		grammar: e.grammar,
		parser:  e.parser.Fork(),
		maskBuf: NewTokenMaskBitset(e.trie.vocabSize),
		stopped: e.stopped,
	}
}

func (e *GrammarMaskEngine) IsAccepting() bool {
	if e == nil {
		return false
	}
	return e.parser.IsAccepting()
}

func (e *GrammarMaskEngine) IsStopped() bool {
	if e == nil {
		return false
	}
	return e.stopped
}

func (e *GrammarMaskEngine) MatchedBytes() []byte {
	if e == nil {
		return nil
	}
	return e.parser.MatchedBytes()
}

func (e *GrammarMaskEngine) ComputeMask() (*TokenMaskBitset, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil GrammarMaskEngine", ErrInvalidGrammar)
	}
	if e.stopped {
		return NewTokenMaskBitset(e.trie.vocabSize), nil
	}
	if err := e.trie.ComputeBias(e.parser, e.maskBuf); err != nil {
		return nil, err
	}
	return e.maskBuf.Clone(), nil
}

func (e *GrammarMaskEngine) StepMask() (GrammarMaskStep, error) {
	if e == nil {
		return GrammarMaskStep{}, fmt.Errorf("%w: nil GrammarMaskEngine", ErrInvalidGrammar)
	}
	if e.stopped {
		return GrammarMaskStep{
			Allowed:   NewTokenMaskBitset(e.trie.vocabSize),
			Accepting: e.parser.IsAccepting(),
			Stopped:   true,
		}, nil
	}
	if err := e.trie.ComputeBias(e.parser, e.maskBuf); err != nil {
		return GrammarMaskStep{}, err
	}
	forced := e.parser.ForcedBytes()
	var forcedTokens []int
	if len(forced) > 0 {
		forcedTokens = e.trie.GreedyMatchForced(forced)
	}
	return GrammarMaskStep{
		Allowed:      e.maskBuf.Clone(),
		Accepting:    e.parser.IsAccepting(),
		Stopped:      false,
		ForcedBytes:  forced,
		ForcedTokens: forcedTokens,
	}, nil
}

func (e *GrammarMaskEngine) NextAllowedTokens() ([]int, error) {
	mask, err := e.ComputeMask()
	if err != nil {
		return nil, err
	}
	return mask.AllowedIDs(), nil
}

func (e *GrammarMaskEngine) CommitToken(tokenID int) error {
	if e == nil {
		return fmt.Errorf("%w: nil GrammarMaskEngine", ErrInvalidGrammar)
	}
	if e.stopped {
		return ErrGrammarStopped
	}
	if tokenID < 0 || tokenID >= e.trie.vocabSize {
		return fmt.Errorf("%w: token %d out of range [0, %d)", ErrGrammarRejectedToken, tokenID, e.trie.vocabSize)
	}
	if tokenID == e.trie.eosToken {
		if !e.parser.IsAccepting() {
			return fmt.Errorf("%w: EOS token %d disallowed before accepting state", ErrGrammarRejectedToken, tokenID)
		}
		e.stopped = true
		return nil
	}
	if e.trie.special[tokenID] {
		return fmt.Errorf("%w: special token %d disallowed", ErrGrammarRejectedToken, tokenID)
	}
	piece := e.trie.pieces[tokenID]
	if len(piece) == 0 {
		return fmt.Errorf("%w: zero-byte token %d disallowed", ErrGrammarRejectedToken, tokenID)
	}
	if !e.parser.TryPushBytes(piece) {
		return fmt.Errorf("%w: token %d (%q) violates grammar", ErrGrammarRejectedToken, tokenID, piece)
	}
	return nil
}

func (e *GrammarMaskEngine) CommitBytes(b []byte) error {
	if e == nil {
		return fmt.Errorf("%w: nil GrammarMaskEngine", ErrInvalidGrammar)
	}
	if e.stopped {
		return ErrGrammarStopped
	}
	if !e.parser.TryPushBytes(b) {
		return fmt.Errorf("%w: bytes %q violate grammar", ErrGrammarRejectedToken, b)
	}
	return nil
}

func (e *GrammarMaskEngine) ApplyMask(logits []float32) (GrammarMaskDomainMonotonicityReceipt, error) {
	var receipt GrammarMaskDomainMonotonicityReceipt
	if e == nil {
		return receipt, fmt.Errorf("%w: nil GrammarMaskEngine", ErrInvalidGrammar)
	}
	if e.stopped {
		return receipt, ErrGrammarStopped
	}
	if err := e.trie.ComputeBias(e.parser, e.maskBuf); err != nil {
		return receipt, err
	}
	return e.maskBuf.ApplyToLogits(logits)
}
