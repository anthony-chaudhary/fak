package model

import (
	"container/list"
	"context"
	"math"
	"sync"
)

type SuffixScope struct {
	TenantID  string
	SessionID string
}

type suffixScopeContextKey struct{}

func WithSuffixScope(ctx context.Context, scope SuffixScope) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, suffixScopeContextKey{}, scope)
}

func SuffixScopeFromContext(ctx context.Context) (SuffixScope, bool) {
	if ctx == nil {
		return SuffixScope{}, false
	}
	scope, ok := ctx.Value(suffixScopeContextKey{}).(SuffixScope)
	return scope, ok
}

type OnlineSuffixConfig struct {
	MaxBytes          int64
	MaxMatchDepth     int
	MinMatchDepth     int
	MaxDraft          int
	DepthScaleAlpha   float64
	DefaultScope      SuffixScope
	StrictSessionOnly bool
}

func DefaultOnlineSuffixConfig() OnlineSuffixConfig {
	return OnlineSuffixConfig{
		MaxBytes:          4 << 20,
		MaxMatchDepth:     32,
		MinMatchDepth:     2,
		MaxDraft:          16,
		DepthScaleAlpha:   2.0,
		StrictSessionOnly: true,
	}
}

func normalizeOnlineSuffixConfig(cfg OnlineSuffixConfig) OnlineSuffixConfig {
	def := DefaultOnlineSuffixConfig()
	if cfg.MaxBytes <= 0 {
		cfg.MaxBytes = def.MaxBytes
	}
	if cfg.MaxMatchDepth <= 0 {
		cfg.MaxMatchDepth = def.MaxMatchDepth
	}
	if cfg.MinMatchDepth <= 0 {
		cfg.MinMatchDepth = def.MinMatchDepth
	}
	if cfg.MinMatchDepth > cfg.MaxMatchDepth {
		cfg.MinMatchDepth = cfg.MaxMatchDepth
	}
	if cfg.MaxDraft <= 0 {
		cfg.MaxDraft = def.MaxDraft
	}
	if cfg.DepthScaleAlpha <= 0 {
		cfg.DepthScaleAlpha = def.DepthScaleAlpha
	}
	return cfg
}

type SuffixProposalResult struct {
	Tokens        []int
	MatchDepth    int
	Confidence    float64
	ExpectedScore float64
	Scope         SuffixScope
}

const (
	suffixPartitionOverheadBytes int64 = 128
	suffixSpanOverheadBytes      int64 = 128
	suffixTokenBytes             int64 = 16
)

type suffixSpan struct {
	id      uint64
	scope   SuffixScope
	tokens  []int
	bytes   int64
	lruElem *list.Element
	evicted bool
}

type suffixOcc struct {
	span   *suffixSpan
	endIdx int
}

type suffixPartition struct {
	scope   SuffixScope
	spans   map[uint64]*suffixSpan
	byToken map[int][]suffixOcc
}

type OnlineSuffixDrafter struct {
	mu         sync.Mutex
	cfg        OnlineSuffixConfig
	partitions map[SuffixScope]*suffixPartition
	lru        *list.List
	bytesUsed  int64
	evictions  int64
	nextSpanID uint64
}

func NewOnlineSuffixDrafter(cfg OnlineSuffixConfig) *OnlineSuffixDrafter {
	cfg = normalizeOnlineSuffixConfig(cfg)
	return &OnlineSuffixDrafter{
		cfg:        cfg,
		partitions: make(map[SuffixScope]*suffixPartition),
		lru:        list.New(),
	}
}

func (d *OnlineSuffixDrafter) Name() string {
	return "suffix"
}

func (d *OnlineSuffixDrafter) BytesUsed() int64 {
	if d == nil {
		return 0
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.bytesUsed
}

func (d *OnlineSuffixDrafter) MaxBytes() int64 {
	if d == nil {
		return 0
	}
	return d.cfg.MaxBytes
}

func (d *OnlineSuffixDrafter) Evictions() int64 {
	if d == nil {
		return 0
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.evictions
}

func (d *OnlineSuffixDrafter) PartitionCount() int {
	if d == nil {
		return 0
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.partitions)
}

func suffixSpanBytes(tokenCount int) int64 {
	return suffixSpanOverheadBytes + int64(tokenCount)*suffixTokenBytes
}

func (d *OnlineSuffixDrafter) Ingest(scope SuffixScope, tokens []int) {
	if d == nil || len(tokens) == 0 {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()

	maxSpanBudget := d.cfg.MaxBytes - suffixPartitionOverheadBytes
	if maxSpanBudget <= suffixSpanOverheadBytes+suffixTokenBytes {
		return
	}
	maxTokens := int((maxSpanBudget - suffixSpanOverheadBytes) / suffixTokenBytes)
	if maxTokens <= 0 {
		return
	}
	if len(tokens) > maxTokens {
		tokens = tokens[len(tokens)-maxTokens:]
	}

	part, exists := d.partitions[scope]
	partOverhead := int64(0)
	if !exists {
		partOverhead = suffixPartitionOverheadBytes
	}
	needed := suffixSpanBytes(len(tokens)) + partOverhead

	for d.bytesUsed+needed > d.cfg.MaxBytes && d.lru.Len() > 0 {
		d.evictOldestLocked(scope)
		if !exists {
			if _, nowExists := d.partitions[scope]; nowExists {
				exists = true
				partOverhead = 0
				needed = suffixSpanBytes(len(tokens))
			}
		}
	}

	if d.bytesUsed+needed > d.cfg.MaxBytes {
		avail := d.cfg.MaxBytes - d.bytesUsed - partOverhead - suffixSpanOverheadBytes
		fitTokens := int(avail / suffixTokenBytes)
		if fitTokens <= 0 {
			return
		}
		if len(tokens) > fitTokens {
			tokens = tokens[len(tokens)-fitTokens:]
		}
		needed = suffixSpanBytes(len(tokens)) + partOverhead
		if d.bytesUsed+needed > d.cfg.MaxBytes {
			return
		}
	}

	if !exists {
		part = &suffixPartition{
			scope:   scope,
			spans:   make(map[uint64]*suffixSpan),
			byToken: make(map[int][]suffixOcc),
		}
		d.partitions[scope] = part
		d.bytesUsed += suffixPartitionOverheadBytes
	}

	copied := append([]int(nil), tokens...)
	d.nextSpanID++
	span := &suffixSpan{
		id:     d.nextSpanID,
		scope:  scope,
		tokens: copied,
		bytes:  suffixSpanBytes(len(copied)),
	}
	span.lruElem = d.lru.PushFront(span)
	part.spans[span.id] = span
	for i := 0; i < len(copied)-1; i++ {
		tok := copied[i]
		part.byToken[tok] = append(part.byToken[tok], suffixOcc{span: span, endIdx: i})
	}
	d.bytesUsed += span.bytes
}

func (d *OnlineSuffixDrafter) evictOldestLocked(protectedScope SuffixScope) {
	back := d.lru.Back()
	if back == nil {
		return
	}
	span := back.Value.(*suffixSpan)
	d.lru.Remove(back)
	span.lruElem = nil
	span.evicted = true
	d.bytesUsed -= span.bytes
	d.evictions++

	part, ok := d.partitions[span.scope]
	if !ok {
		return
	}
	delete(part.spans, span.id)
	if len(part.spans) == 0 {
		delete(d.partitions, span.scope)
		d.bytesUsed -= suffixPartitionOverheadBytes
		return
	}
	d.compactPartitionIndexLocked(part)
}

func (d *OnlineSuffixDrafter) compactPartitionIndexLocked(part *suffixPartition) {
	for tok, occs := range part.byToken {
		n := 0
		for _, occ := range occs {
			if !occ.span.evicted {
				occs[n] = occ
				n++
			}
		}
		if n == 0 {
			delete(part.byToken, tok)
		} else {
			part.byToken[tok] = occs[:n]
		}
	}
}

func (d *OnlineSuffixDrafter) ClearScope(scope SuffixScope) {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	part, ok := d.partitions[scope]
	if !ok {
		return
	}
	for _, span := range part.spans {
		if span.lruElem != nil {
			d.lru.Remove(span.lruElem)
			span.lruElem = nil
		}
		span.evicted = true
		d.bytesUsed -= span.bytes
	}
	delete(d.partitions, scope)
	d.bytesUsed -= suffixPartitionOverheadBytes
}

type activeSuffixMatch struct {
	span       *suffixSpan
	endIdx     int
	matchDepth int
}

func (d *OnlineSuffixDrafter) ProposeScoped(scope SuffixScope, recentTokens []int, maxDraft int) SuffixProposalResult {
	res := SuffixProposalResult{Scope: scope}
	if d == nil || len(recentTokens) < d.cfg.MinMatchDepth {
		return res
	}
	if maxDraft <= 0 {
		maxDraft = d.cfg.MaxDraft
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	part, ok := d.partitions[scope]
	if !ok || len(part.spans) == 0 {
		return res
	}

	lastTok := recentTokens[len(recentTokens)-1]
	occs := part.byToken[lastTok]
	if len(occs) == 0 {
		return res
	}

	maxDepth := len(recentTokens)
	if maxDepth > d.cfg.MaxMatchDepth {
		maxDepth = d.cfg.MaxMatchDepth
	}

	bestDepth := 0
	var matches []activeSuffixMatch
	for _, occ := range occs {
		if occ.span.evicted || occ.endIdx+1 >= len(occ.span.tokens) {
			continue
		}
		depth := 1
		for depth < maxDepth && occ.endIdx-depth >= 0 {
			if occ.span.tokens[occ.endIdx-depth] != recentTokens[len(recentTokens)-1-depth] {
				break
			}
			depth++
		}
		if depth < d.cfg.MinMatchDepth {
			continue
		}
		if depth > bestDepth {
			bestDepth = depth
		}
		matches = append(matches, activeSuffixMatch{
			span:       occ.span,
			endIdx:     occ.endIdx,
			matchDepth: depth,
		})
	}

	if bestDepth < d.cfg.MinMatchDepth || len(matches) == 0 {
		return res
	}

	filtered := matches[:0]
	for _, m := range matches {
		if m.matchDepth == bestDepth {
			filtered = append(filtered, m)
			if m.span.lruElem != nil {
				d.lru.MoveToFront(m.span.lruElem)
			}
		}
	}
	active := filtered

	scaledCap := int(math.Round(d.cfg.DepthScaleAlpha * float64(bestDepth)))
	if scaledCap < 1 {
		scaledCap = 1
	}
	if scaledCap > maxDraft {
		scaledCap = maxDraft
	}

	chosen := make([]int, 0, scaledCap)
	baseConf := 1.0 - 1.0/float64(bestDepth+1)
	cumProb := baseConf
	expectedScore := 0.0

	for step := 0; step < scaledCap && len(active) > 0; step++ {
		weights := make(map[int]float64)
		recency := make(map[int]uint64)
		totalWeight := 0.0
		for _, m := range active {
			pos := m.endIdx + 1 + step
			if pos >= len(m.span.tokens) {
				continue
			}
			tok := m.span.tokens[pos]
			w := float64(m.matchDepth)
			weights[tok] += w
			totalWeight += w
			if m.span.id > recency[tok] {
				recency[tok] = m.span.id
			}
		}
		if totalWeight == 0 {
			break
		}

		bestTok := 0
		bestWeight := -1.0
		bestRecency := uint64(0)
		for tok, w := range weights {
			r := recency[tok]
			if w > bestWeight || (w == bestWeight && (r > bestRecency || (r == bestRecency && tok < bestTok))) {
				bestTok = tok
				bestWeight = w
				bestRecency = r
			}
		}

		stepProb := bestWeight / totalWeight
		cumProb *= stepProb
		expectedScore += cumProb
		chosen = append(chosen, bestTok)

		nextActive := active[:0]
		for _, m := range active {
			pos := m.endIdx + 1 + step
			if pos < len(m.span.tokens) && m.span.tokens[pos] == bestTok {
				nextActive = append(nextActive, m)
			}
		}
		active = nextActive
	}

	if len(chosen) == 0 {
		return res
	}
	res.Tokens = chosen
	res.MatchDepth = bestDepth
	res.ExpectedScore = expectedScore
	res.Confidence = expectedScore / float64(len(chosen))
	return res
}

func (d *OnlineSuffixDrafter) Propose(ctx context.Context, committed []int, maxDraft int) (DraftProposal, error) {
	if err := ctx.Err(); err != nil {
		return DraftProposal{}, err
	}
	scope, ok := SuffixScopeFromContext(ctx)
	if !ok {
		scope = d.cfg.DefaultScope
	}
	res := d.ProposeScoped(scope, committed, maxDraft)
	meta := map[string]any{
		"proposer":       "suffix",
		"match_depth":    res.MatchDepth,
		"expected_score": res.ExpectedScore,
		"confidence":     res.Confidence,
		"tenant_id":      res.Scope.TenantID,
		"session_id":     res.Scope.SessionID,
	}
	if len(res.Tokens) == 0 {
		return DraftProposal{Metadata: meta}, nil
	}
	return NewLinearProposal(res.Tokens, meta), nil
}
