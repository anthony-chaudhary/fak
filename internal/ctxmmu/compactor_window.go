package ctxmmu

import (
	"crypto/sha256"
	"sync"
)

type SlidingWindow struct {
	mu        sync.RWMutex
	compactor *Compactor
	freelist  *TokenPageFreelist
	pages     []TokenPage
	nextID    uint64
}

func NewSlidingWindow(c *Compactor) *SlidingWindow {
	if c == nil {
		c = NewCompactor(CompactorConfig{})
	}
	return &SlidingWindow{
		compactor: c,
		freelist:  c.freelist,
		pages:     make([]TokenPage, 0, 64),
	}
}

func (sw *SlidingWindow) AddPrefixSystem(content []byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	sw.nextID++
	p := TokenPage{
		ID:        sw.nextID,
		TurnIndex: 0,
		Kind:      PageKindPrefixSystem,
		Role:      "system",
		Content:   append([]byte(nil), content...),
		Tokens:    EstimateTokens(content),
		Resident:  true,
		Pinned:    true,
	}
	sw.pages = append(sw.pages, p)
}

func (sw *SlidingWindow) AddPrefixTools(content []byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	sw.nextID++
	p := TokenPage{
		ID:        sw.nextID,
		TurnIndex: 0,
		Kind:      PageKindPrefixTools,
		Role:      "system",
		Content:   append([]byte(nil), content...),
		Tokens:    EstimateTokens(content),
		Resident:  true,
		Pinned:    true,
	}
	sw.pages = append(sw.pages, p)
}

func (sw *SlidingWindow) AddUserTurn(turn int, content []byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	sw.nextID++
	p := TokenPage{
		ID:        sw.nextID,
		TurnIndex: turn,
		Kind:      PageKindUser,
		Role:      "user",
		Content:   append([]byte(nil), content...),
		Tokens:    EstimateTokens(content),
		Resident:  true,
	}
	sw.pages = append(sw.pages, p)
}

func (sw *SlidingWindow) AddAssistantTurn(turn int, content []byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	sw.nextID++
	p := TokenPage{
		ID:        sw.nextID,
		TurnIndex: turn,
		Kind:      PageKindAssistant,
		Role:      "assistant",
		Content:   append([]byte(nil), content...),
		Tokens:    EstimateTokens(content),
		Resident:  true,
	}
	sw.pages = append(sw.pages, p)
}

func (sw *SlidingWindow) AddToolCall(turn int, tool string, args []byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	sw.nextID++
	p := TokenPage{
		ID:        sw.nextID,
		TurnIndex: turn,
		Kind:      PageKindToolCall,
		Role:      "assistant",
		ToolName:  tool,
		Content:   append([]byte(nil), args...),
		Tokens:    EstimateTokens(args),
		Resident:  true,
	}
	sw.pages = append(sw.pages, p)
}

func (sw *SlidingWindow) AddToolResult(turn int, tool string, result []byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	sw.nextID++
	p := TokenPage{
		ID:        sw.nextID,
		TurnIndex: turn,
		Kind:      PageKindToolResult,
		Role:      "tool",
		ToolName:  tool,
		Content:   append([]byte(nil), result...),
		Tokens:    EstimateTokens(result),
		Resident:  true,
	}
	sw.pages = append(sw.pages, p)
}

func (sw *SlidingWindow) AddToolResultPages(turn int, tool string, chunks [][]byte) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	for i, chunk := range chunks {
		sw.nextID++
		p := TokenPage{
			ID:             sw.nextID,
			TurnIndex:      turn,
			Kind:           PageKindToolResult,
			Role:           "tool",
			ToolName:       tool,
			Content:        append([]byte(nil), chunk...),
			Tokens:         EstimateTokens(chunk),
			Resident:       true,
			IsContinuation: i > 0,
		}
		sw.pages = append(sw.pages, p)
	}
}

func (sw *SlidingWindow) Compact() (CompactionReport, error) {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	var report CompactionReport
	compacted, err := sw.compactor.CompactInPlace(sw.pages, &report)
	if err == nil {
		sw.pages = compacted
	}
	return report, err
}

func (sw *SlidingWindow) Scan() ScanReport {
	sw.mu.RLock()
	defer sw.mu.RUnlock()
	return sw.compactor.Scan(sw.pages)
}

func (sw *SlidingWindow) Pages() []TokenPage {
	sw.mu.RLock()
	defer sw.mu.RUnlock()
	out := make([]TokenPage, len(sw.pages))
	copy(out, sw.pages)
	return out
}

func (sw *SlidingWindow) TotalTokens() int {
	sw.mu.RLock()
	defer sw.mu.RUnlock()
	tot := 0
	for i := range sw.pages {
		tot += sw.pages[i].Tokens
	}
	return tot
}

func (sw *SlidingWindow) PageCount() int {
	sw.mu.RLock()
	defer sw.mu.RUnlock()
	return len(sw.pages)
}

func (sw *SlidingWindow) EnforceHeadroom(maxCapacity int, policy HeadroomPolicy) (HeadroomAssessment, CompactionReport, error) {
	sw.mu.Lock()
	defer sw.mu.Unlock()

	beforePages := make([]TokenPage, len(sw.pages))
	copy(beforePages, sw.pages)

	curTokens := 0
	curBytes := 0
	maxTurn := 0
	for i := range sw.pages {
		tok := sw.pages[i].Tokens
		if tok <= 0 {
			tok = EstimateTokens(sw.pages[i].Content)
			sw.pages[i].Tokens = tok
		}
		curTokens += tok
		curBytes += len(sw.pages[i].Content)
		if !sw.pages[i].Kind.IsPrefix() && sw.pages[i].TurnIndex > maxTurn {
			maxTurn = sw.pages[i].TurnIndex
		}
	}

	assess := AssessHeadroom(curTokens, maxCapacity, policy)
	if assess.RecommendedAction == ActionNone && (maxCapacity <= 0 || curTokens <= maxCapacity) {
		return assess, CompactionReport{
			BeforeTokens: curTokens,
			AfterTokens:  curTokens,
			BeforeBytes:  curBytes,
			AfterBytes:   curBytes,
			PrefixWarm:   true,
			NoOp:         true,
		}, nil
	}

	var report CompactionReport
	compacted, err := sw.compactor.CompactInPlace(sw.pages, &report)
	if err != nil {
		return assess, report, err
	}
	sw.pages = compacted

	targetBudget := maxCapacity
	if maxCapacity > 0 && assess.ReclaimTargetTokens > 0 {
		candidate := curTokens - assess.ReclaimTargetTokens
		if candidate > 0 && candidate < targetBudget {
			targetBudget = candidate
		}
	}

	sumTotals := func(pages []TokenPage) (int, int) {
		t, b := 0, 0
		for i := range pages {
			tok := pages[i].Tokens
			if tok <= 0 {
				tok = EstimateTokens(pages[i].Content)
			}
			t += tok
			b += len(pages[i].Content)
		}
		return t, b
	}

	afterTok, afterBytes := sumTotals(sw.pages)
	windowK := sw.compactor.config.WindowSizeK
	if windowK <= 0 {
		windowK = DefaultWindowSizeK
	}
	activeWindowStart := maxTurn - windowK + 1
	if activeWindowStart < 1 {
		activeWindowStart = 1
	}

	// Tier 2 fallback: page out middle-turn tool results regardless of threshold if still over budget.
	if targetBudget > 0 && afterTok > targetBudget {
		for i := range sw.pages {
			p := &sw.pages[i]
			if p.Kind.IsPrefix() || p.TurnIndex < 1 || p.TurnIndex >= activeWindowStart || p.Pinned {
				continue
			}
			if p.Kind == PageKindToolResult && !p.Tombstone.Active {
				sum := sha256.Sum256(p.Content)
				origBytes := len(p.Content)
				origTok := p.Tokens
				if origTok <= 0 {
					origTok = EstimateTokens(p.Content)
				}
				var casRef string
				if sw.compactor.config.CASPageOut {
					casRef, err = sw.compactor.pageOutToCAS(p.Content)
					if err != nil {
						return assess, report, err
					}
				}
				ts := Tombstone{
					Active:         true,
					Ref:            casRef,
					Digest:         sum,
					OriginalBytes:  origBytes,
					OriginalTokens: origTok,
					Tool:           p.ToolName,
					Summary:        FastSummary(p.Content),
				}
				p.Tombstone = ts
				p.Content = FormatTombstone(ts, p.Content[:0])
				p.Tokens = EstimateTokens(p.Content)
				p.Resident = false
				report.TombstonesCreated++
				afterTok += p.Tokens - origTok
				afterBytes += len(p.Content) - origBytes
				if afterTok <= targetBudget {
					break
				}
			}
		}
	}

	if targetBudget > 0 && afterTok > targetBudget {
		keep := make([]TokenPage, 0, len(sw.pages))
		for i := range sw.pages {
			p := sw.pages[i]
			if targetBudget > 0 && afterTok > targetBudget &&
				!p.Kind.IsPrefix() && p.TurnIndex >= 1 && p.TurnIndex < activeWindowStart && !p.Pinned {
				if sw.compactor.config.CASPageOut && !p.Tombstone.Active && len(p.Content) > 0 {
					if _, perr := sw.compactor.pageOutToCAS(p.Content); perr != nil {
						return assess, report, perr
					}
				}
				report.PagesReclaimed++
				afterTok -= p.Tokens
				afterBytes -= len(p.Content)
				continue
			}
			keep = append(keep, p)
		}
		sw.pages = keep
	}

	afterTok, afterBytes = sumTotals(sw.pages)
	report.BeforeTokens = curTokens
	report.BeforeBytes = curBytes
	report.AfterTokens = afterTok
	report.AfterBytes = afterBytes
	if curTokens > afterTok {
		report.TokensReclaimed = curTokens - afterTok
	}
	if curBytes > afterBytes {
		report.BytesReclaimed = curBytes - afterBytes
	}
	report.PrefixWarm = VerifyPrefixWarmth(beforePages, sw.pages)
	report.NoOp = report.TombstonesCreated == 0 && report.PagesReclaimed == 0 && report.TokensReclaimed == 0
	return assess, report, nil
}
