package ctxmmu

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

type Compactor struct {
	mu        sync.RWMutex
	mmu       *MMU
	config    CompactorConfig
	freelist  *TokenPageFreelist
	diskStore *blobfs.Store
	pageOutID string
}

// NewCompactor builds a compactor with the given configuration.
func NewCompactor(cfg CompactorConfig) *Compactor {
	cfg.FileWindowTools = append([]string(nil), cfg.FileWindowTools...)
	if cfg.WindowSizeK <= 0 {
		cfg.WindowSizeK = DefaultWindowSizeK
	}
	if cfg.VerboseThresholdBytes <= 0 {
		cfg.VerboseThresholdBytes = DefaultVerboseThresholdBytes
	}
	if cfg.VerboseThresholdTokens <= 0 {
		cfg.VerboseThresholdTokens = DefaultVerboseThresholdTokens
	}
	backendID := cfg.PageOutBackendID
	if backendID == "" {
		backendID = pageOutBackendID()
	}
	if cfg.DiskStore != nil && backendID == "blob" && os.Getenv("FAK_PAGEOUT_BACKEND") == "" {
		backendID = "blobfs"
	}
	return &Compactor{
		config:    cfg,
		freelist:  NewTokenPageFreelist(1024),
		diskStore: cfg.DiskStore,
		pageOutID: backendID,
	}
}

// NewCompactorWithMMU builds a compactor backed by the specified MMU.
func NewCompactorWithMMU(cfg CompactorConfig, m *MMU) *Compactor {
	c := NewCompactor(cfg)
	c.mmu = m
	if m != nil && cfg.DiskStore != nil && m.DiskStore() == nil {
		m.SetDiskStore(cfg.DiskStore)
	}
	return c
}

// SetDiskStore attaches a single-node NVMe blobfs store for durable CAS page-out and demand re-fault.
func (c *Compactor) SetDiskStore(store *blobfs.Store) {
	if c == nil {
		return
	}
	c.mu.Lock()
	c.diskStore = store
	if store != nil && (c.pageOutID == "" || c.pageOutID == "blob") && os.Getenv("FAK_PAGEOUT_BACKEND") == "" {
		c.pageOutID = "blobfs"
	}
	c.mu.Unlock()
	if c.mmu != nil && store != nil && c.mmu.DiskStore() == nil {
		c.mmu.SetDiskStore(store)
	}
}

// DiskStore returns the explicit blobfs store attached to this compactor (or its backing MMU).
func (c *Compactor) DiskStore() *blobfs.Store {
	if c == nil {
		return nil
	}
	c.mu.RLock()
	store := c.diskStore
	c.mu.RUnlock()
	if store != nil {
		return store
	}
	if c.mmu != nil {
		return c.mmu.DiskStore()
	}
	return nil
}

func (c *Compactor) effectiveDiskStore() *blobfs.Store {
	if store := c.DiskStore(); store != nil {
		return store
	}
	return blobfs.Active()
}

// PageOutBackendID returns the page-out backend identifier selected for this compactor.
func (c *Compactor) PageOutBackendID() string {
	return c.pageOutBackendID()
}

func (c *Compactor) pageOutBackendID() string {
	if c != nil && c.config.PageOutBackendID != "" {
		return c.config.PageOutBackendID
	}
	if id := os.Getenv("FAK_PAGEOUT_BACKEND"); id != "" {
		return id
	}
	if c != nil {
		c.mu.RLock()
		id := c.pageOutID
		c.mu.RUnlock()
		if c.mmu != nil {
			mmuID := c.mmu.PageOutBackendID()
			if mmuID != "" && (mmuID != "blob" || id == "") {
				return mmuID
			}
		}
		if id != "" {
			return id
		}
	}
	return pageOutBackendID()
}

// Freelist returns the compactor's token page freelist.
func (c *Compactor) Freelist() *TokenPageFreelist {
	return c.freelist
}

// Scan inspects the context page slice and returns a ScanReport.
func (c *Compactor) Scan(pages []TokenPage) ScanReport {
	var report ScanReport
	c.ScanInto(pages, &report)
	return report
}

func (c *Compactor) ScanInto(pages []TokenPage, out *ScanReport) {
	if out == nil {
		return
	}
	*out = ScanReport{}
	if len(pages) == 0 {
		return
	}

	maxTurn := 0
	for i := range pages {
		p := &pages[i]
		if !p.Kind.IsPrefix() && p.TurnIndex > maxTurn {
			maxTurn = p.TurnIndex
		}
	}

	windowK := c.config.WindowSizeK
	if windowK <= 0 {
		windowK = DefaultWindowSizeK
	}
	activeWindowStart := maxTurn - windowK + 1
	if activeWindowStart < 1 {
		activeWindowStart = 1
	}

	out.InteractiveTurns = maxTurn
	if maxTurn >= windowK {
		out.ActiveWindowTurns = windowK
	} else {
		out.ActiveWindowTurns = maxTurn
	}
	windows := c.fileWindows(pages)

	threshBytes := c.config.VerboseThresholdBytes
	if threshBytes <= 0 {
		threshBytes = DefaultVerboseThresholdBytes
	}
	threshTokens := c.config.VerboseThresholdTokens
	if threshTokens <= 0 {
		threshTokens = DefaultVerboseThresholdTokens
	}

	for i := range pages {
		p := &pages[i]
		tokens := p.Tokens
		if tokens <= 0 {
			tokens = EstimateTokens(p.Content)
		}
		bytesLen := len(p.Content)

		out.TotalPages++
		out.TotalTokens += tokens
		out.TotalBytes += bytesLen

		if p.Kind.IsPrefix() || p.TurnIndex < 1 || p.Pinned {
			out.PrefixPages++
			out.PrefixTokens += tokens
			continue
		}

		if p.TurnIndex >= activeWindowStart {
			out.ActivePages++
			out.ActiveTokens += tokens
			continue
		}

		// Middle turn
		out.MiddlePages++
		out.MiddleTokens += tokens
		if window, ok := windows[i]; ok {
			if window.duplicate {
				out.ReclaimablePages++
				out.ReclaimableTokens += tokens - EstimateTokens(window.content)
				out.ReclaimableBytes += bytesLen - len(window.content)
			}
			continue
		}

		if p.Kind == PageKindToolResult && !p.Tombstone.Active {
			if p.IsContinuation {
				out.ReclaimablePages++
				out.ReclaimableTokens += tokens
				out.ReclaimableBytes += bytesLen
			} else if bytesLen > threshBytes || tokens > threshTokens {
				out.ReclaimablePages++
				estTombTokens := 25
				if tokens > estTombTokens {
					out.ReclaimableTokens += (tokens - estTombTokens)
				}
				if bytesLen > 100 {
					out.ReclaimableBytes += (bytesLen - 100)
				}
			}
		}
	}
}

func (c *Compactor) CompactInPlace(pages []TokenPage, out *CompactionReport) ([]TokenPage, error) {
	var report CompactionReport
	if out == nil {
		out = &report
	} else {
		*out = CompactionReport{}
	}

	if len(pages) == 0 {
		out.PrefixWarm = true
		out.NoOp = true
		return pages, nil
	}

	for i := range pages {
		tok := pages[i].Tokens
		if tok <= 0 {
			tok = EstimateTokens(pages[i].Content)
			pages[i].Tokens = tok
		}
		out.BeforeTokens += tok
		out.BeforeBytes += len(pages[i].Content)
	}

	maxTurn := 0
	for i := range pages {
		if !pages[i].Kind.IsPrefix() && pages[i].TurnIndex > maxTurn {
			maxTurn = pages[i].TurnIndex
		}
	}

	windowK := c.config.WindowSizeK
	if windowK <= 0 {
		windowK = DefaultWindowSizeK
	}
	activeWindowStart := maxTurn - windowK + 1
	if activeWindowStart < 1 {
		activeWindowStart = 1
	}

	threshBytes := c.config.VerboseThresholdBytes
	if threshBytes <= 0 {
		threshBytes = DefaultVerboseThresholdBytes
	}
	threshTokens := c.config.VerboseThresholdTokens
	if threshTokens <= 0 {
		threshTokens = DefaultVerboseThresholdTokens
	}

	// If no middle turns exist, everything is either prefix or active window
	if maxTurn < 1 || activeWindowStart <= 1 {
		out.AfterTokens = out.BeforeTokens
		out.AfterBytes = out.BeforeBytes
		out.PrefixWarm = true
		out.NoOp = true
		return pages, nil
	}

	windows := c.fileWindows(pages)
	w := 0
	for r := 0; r < len(pages); r++ {
		p := &pages[r]

		// Prefix, active window, or pinned -> preserve verbatim
		if p.Kind.IsPrefix() || p.TurnIndex < 1 || p.TurnIndex >= activeWindowStart || p.Pinned {
			if r != w {
				pages[w] = *p
			}
			w++
			continue
		}

		if window, ok := windows[r]; ok {
			if window.duplicate {
				if c.config.CASPageOut {
					window.tombstone.Ref, _ = c.pageOutToCAS(p.Content)
				}
				p.Tombstone = window.tombstone
				p.Content = FormatTombstone(p.Tombstone, p.Content[:0])
				p.Tokens = EstimateTokens(p.Content)
				out.TombstonesCreated++
				out.TokensReclaimed += p.Tombstone.OriginalTokens - p.Tokens
				out.BytesReclaimed += p.Tombstone.OriginalBytes - len(p.Content)
			}
			if r != w {
				pages[w] = *p
			}
			w++
			continue
		}

		// Middle turn: only compact verbose tool results
		if p.Kind != PageKindToolResult || p.Tombstone.Active {
			if r != w {
				pages[w] = *p
			}
			w++
			continue
		}

		// If this is a continuation page of a multi-page tool result in middle turns, reclaim it
		if p.IsContinuation {
			out.PagesReclaimed++
			out.TokensReclaimed += p.Tokens
			out.BytesReclaimed += len(p.Content)
			if c.freelist != nil {
				c.freelist.Put(&TokenPage{Content: p.Content})
				p.Content = nil
			}
			continue
		}

		origBytes := len(p.Content)
		origTokens := p.Tokens
		isVerbose := origBytes > threshBytes || origTokens > threshTokens
		if !isVerbose {
			if r != w {
				pages[w] = *p
			}
			w++
			continue
		}

		// Verbose middle-turn tool result! Compact it.
		sum := sha256.Sum256(p.Content)
		var casRef string
		if c.config.CASPageOut {
			casRef, _ = c.pageOutToCAS(p.Content)
		}

		p.Tombstone = Tombstone{
			Active:         true,
			Digest:         sum,
			Ref:            casRef,
			OriginalBytes:  origBytes,
			OriginalTokens: origTokens,
			Tool:           p.ToolName,
		}

		if c.config.GenerateSummary {
			var sumBuf [96]byte
			sBytes := AppendFastSummary(sumBuf[:0], p.Content)
			p.Tombstone.Summary = string(sBytes)
		}

		// Format tombstone directly into existing p.Content slice buffer
		p.Content = FormatTombstone(p.Tombstone, p.Content[:0])
		tombTokens := EstimateTokens(p.Content)
		p.Tokens = tombTokens

		out.TombstonesCreated++
		out.TokensReclaimed += (origTokens - tombTokens)
		out.BytesReclaimed += (origBytes - len(p.Content))

		if r != w {
			pages[w] = *p
		}
		w++
	}

	compacted := pages[:w]

	for i := range compacted {
		out.AfterTokens += compacted[i].Tokens
		out.AfterBytes += len(compacted[i].Content)
	}

	out.PrefixWarm = true
	return compacted, nil
}

// Compact copies pages and compacts them safely under ctx.
func (c *Compactor) Compact(ctx context.Context, pages []TokenPage) ([]TokenPage, CompactionReport, error) {
	_ = ctx
	if len(pages) == 0 {
		return nil, CompactionReport{PrefixWarm: true, NoOp: true}, nil
	}
	// Copy pages slice for non-destructive compaction
	copied := make([]TokenPage, len(pages))
	for i := range pages {
		copied[i] = pages[i]
		if len(pages[i].Content) > 0 {
			contentCopy := make([]byte, len(pages[i].Content), max(len(pages[i].Content), 512))
			copy(contentCopy, pages[i].Content)
			copied[i].Content = contentCopy
		}
	}
	var report CompactionReport
	if os.Getenv("FAK_KV_PRESERVE_REASONING") == "1" {
		copied, _ = PreserveCurrentTurnReasoning(copied, nil)
	}
	compacted, err := c.CompactInPlace(copied, &report)
	if err == nil && os.Getenv("FAK_KV_RULER_RESIDENCY") == "1" {
		_ = ScoreRulerResidency("", "", len(compacted), len(pages))
	}
	return compacted, report, err
}

type CommittedReasoning struct {
	// Interior is the committed reasoning interior; "" when the turn had none.
	Interior string
	// Gate is the visible content of the turn before any tool call.
	Gate  string
	Tools []string
}

func NormalizeReasoningGate(content []byte) string {
	return strings.TrimSpace(string(content))
}

func SubstituteCommittedReasoning(pages []TokenPage, committed []CommittedReasoning) ([]TokenPage, int) {
	if len(pages) == 0 {
		return nil, 0
	}
	out := make([]TokenPage, len(pages))
	copy(out, pages)
	if len(committed) == 0 {
		return out, 0
	}

	type liveTurn struct {
		pageIdx int
		gate    string
		tools   []string
	}
	var turns []liveTurn
	for i := range out {
		p := &out[i]
		if p.Kind != PageKindAssistant {
			continue
		}
		var tools []string
		for j := i + 1; j < len(out) && out[j].Kind == PageKindToolCall && out[j].TurnIndex == p.TurnIndex; j++ {
			tools = append(tools, out[j].ToolName)
		}
		if NormalizeReasoningGate(p.Content) == "" && len(tools) == 0 {
			continue
		}
		turns = append(turns, liveTurn{pageIdx: i, gate: NormalizeReasoningGate(p.Content), tools: tools})
	}
	if len(turns) == 0 {
		return out, 0
	}

	match := func(t liveTurn, c CommittedReasoning) bool {
		if t.gate != NormalizeReasoningGate([]byte(c.Gate)) {
			return false
		}
		if len(t.tools) != len(c.Tools) {
			return false
		}
		for k := range t.tools {
			if t.tools[k] != c.Tools[k] {
				return false
			}
		}
		return true
	}

	carry := func(pageIdx int, c CommittedReasoning) bool {
		if c.Interior == "" || out[pageIdx].Reasoning != "" {
			return false
		}
		out[pageIdx].Reasoning = c.Interior
		return true
	}

	substituted := 0
	open := true
	for ti, t := range turns {
		if !open || ti >= len(committed) {
			break
		}
		if !match(t, committed[ti]) {
			open = false
			continue
		}
		if carry(t.pageIdx, committed[ti]) {
			substituted++
		}
	}

	last := turns[len(turns)-1]
	if match(last, committed[len(committed)-1]) && carry(last.pageIdx, committed[len(committed)-1]) {
		substituted++
	}
	return out, substituted
}

func (c *Compactor) pageOutToCAS(body []byte) (string, error) {
	ctx := context.Background()
	backendID := c.pageOutBackendID()

	if c.mmu != nil {
		h := c.mmu.pageOutWithBackend(ctx, backendID, body)
		if h.Digest != "" {
			abi.PinResolved(h)
			return h.Digest, nil
		}
	}
	if store := c.DiskStore(); store != nil && (backendID == "blob" || backendID == "blobfs") {
		digest, err := spillToBlobfs(ctx, store, body, true)
		if err != nil {
			return "", err
		}
		abi.PinResolved(abi.Ref{Kind: abi.RefBlob, Digest: digest, Len: int64(len(body))})
		return digest, nil
	}
	if b, ok := abi.PageOut(backendID); ok {
		inline := abi.Ref{Kind: abi.RefInline, Inline: body, Len: int64(len(body))}
		if h, err := b.PageOut(ctx, inline); err == nil && h.Digest != "" {
			abi.PinResolved(h)
			return h.Digest, nil
		}
	}
	if store := c.effectiveDiskStore(); store != nil {
		digest, err := spillToBlobfs(ctx, store, body, true)
		if err != nil {
			return "", err
		}
		abi.PinResolved(abi.Ref{Kind: abi.RefBlob, Digest: digest, Len: int64(len(body))})
		return digest, nil
	}
	sum := sha256.Sum256(body)
	return hex.EncodeToString(sum[:]), nil
}

func (c *Compactor) ReFault(ctx context.Context, page *TokenPage) ([]byte, error) {
	if page == nil {
		return nil, errors.New("ctxmmu: nil token page")
	}
	if !page.Tombstone.Active {
		return page.Content, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	ref := page.Tombstone.RefString()
	if ref == "" && page.Tombstone.Digest != [32]byte{} {
		ref = hex.EncodeToString(page.Tombstone.Digest[:])
	}
	if ref == "" {
		return nil, errors.New("ctxmmu: tombstone has no CAS ref")
	}

	backendID := c.pageOutBackendID()
	if store := c.DiskStore(); store != nil && (backendID == "blob" || backendID == "blobfs") {
		data, err := recoverFromBlobfs(ctx, store, ref)
		if isCorruptionError(err) {
			return nil, err
		}
		if err == nil && len(data) > 0 {
			if verr := verifyTombstoneDigest(ref, page.Tombstone.Digest, data); verr != nil {
				return nil, verr
			}
			return data, nil
		}
	}

	if b, ok := abi.PageOut(backendID); ok {
		handle := abi.Ref{Kind: abi.RefBlob, Digest: ref}
		refRes, err := b.PageIn(ctx, handle)
		if isCorruptionError(err) {
			return nil, err
		}
		if err == nil && len(refRes.Inline) > 0 {
			if verr := verifyTombstoneDigest(ref, page.Tombstone.Digest, refRes.Inline); verr != nil {
				return nil, verr
			}
			return refRes.Inline, nil
		}
	}

	if store := c.effectiveDiskStore(); store != nil {
		data, err := recoverFromBlobfs(ctx, store, ref)
		if isCorruptionError(err) {
			return nil, err
		}
		if err == nil && len(data) > 0 {
			if verr := verifyTombstoneDigest(ref, page.Tombstone.Digest, data); verr != nil {
				return nil, verr
			}
			return data, nil
		}
	}

	if res := abi.ActiveResolver(); res != nil {
		handle := abi.Ref{Kind: abi.RefBlob, Digest: ref}
		b, err := res.Resolve(ctx, handle)
		if isCorruptionError(err) {
			return nil, err
		}
		if err == nil && len(b) > 0 {
			if verr := verifyTombstoneDigest(ref, page.Tombstone.Digest, b); verr != nil {
				return nil, verr
			}
			return b, nil
		}
	}
	return nil, fmt.Errorf("ctxmmu: ref %s not found in CAS store (backend=%s)", ref, backendID)
}

func VerifyPrefixWarmth(before, after []TokenPage) bool {
	prefixCount := 0
	for i := range before {
		if before[i].Kind.IsPrefix() || before[i].TurnIndex <= 0 {
			prefixCount++
		} else {
			break
		}
	}
	if len(after) < prefixCount {
		return false
	}
	for i := 0; i < prefixCount; i++ {
		b := &before[i]
		a := &after[i]
		if b.Kind != a.Kind || b.TurnIndex != a.TurnIndex || b.Role != a.Role || b.Tokens != a.Tokens {
			return false
		}
		if !bytes.Equal(b.Content, a.Content) {
			return false
		}
	}
	return true
}

type HistoryClose struct {
	MismatchTurn int
	// Closed reports whether the substitution closed at a historical mismatch.
	Closed bool
	// ReasoningPreserved counts active-turn reasoning pages kept across the close.
	ReasoningPreserved int
}

func PreserveCurrentTurnReasoning(pages []TokenPage, editedTurns map[int]bool) ([]TokenPage, HistoryClose) {
	var closeInfo HistoryClose
	if len(pages) == 0 {
		return pages, closeInfo
	}

	mismatch := 0
	for turn := range editedTurns {
		if turn >= 1 && (mismatch == 0 || turn < mismatch) {
			mismatch = turn
		}
	}
	if mismatch == 0 {
		return pages, closeInfo // unedited: byte-identical
	}

	maxTurn := 0
	for i := range pages {
		if !pages[i].Kind.IsPrefix() && pages[i].TurnIndex > maxTurn {
			maxTurn = pages[i].TurnIndex
		}
	}
	if mismatch > maxTurn {
		// Close point lies beyond the context; nothing is stale.
		return pages, closeInfo
	}

	closeInfo.Closed = true
	closeInfo.MismatchTurn = mismatch

	out := make([]TokenPage, 0, len(pages))
	for i := range pages {
		p := &pages[i]
		switch {
		case p.Kind.IsPrefix() || p.TurnIndex < 1:
			out = append(out, *p) // warm prefix, verbatim
		case p.Pinned:
			out = append(out, *p) // pinned pages are never evicted
		case p.TurnIndex < mismatch:
			out = append(out, *p) // unbroken historical prefix
		case p.TurnIndex == maxTurn && p.Kind == PageKindAssistant:
			out = append(out, *p) // carve-out: active reasoning span
			closeInfo.ReasoningPreserved++
		}
	}
	return out, closeInfo
}

// CompactPositive executes positive-state history compaction on the given turn trajectory.
func (c *Compactor) CompactPositive(turns []TurnRecord, originalGoal string) *PositiveCompactedHistory {
	return CompactPositiveState(turns, originalGoal)
}

func (c *Compactor) EpisodeTracker(store ...*CASStore) *EpisodeTracker {
	var s *CASStore
	if len(store) > 0 {
		s = store[0]
	}
	return NewEpisodeTracker(s)
}

func (c *Compactor) CompactEpisodes(pages []TokenPage, tracker ...*EpisodeTracker) ([]TokenPage, CompactionReport, error) {
	var t *EpisodeTracker
	if len(tracker) > 0 && tracker[0] != nil {
		t = tracker[0]
	} else {
		t = NewEpisodeTracker(nil)
	}
	return t.CompactPages(pages)
}
