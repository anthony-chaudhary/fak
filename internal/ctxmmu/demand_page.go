package ctxmmu

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

// CellKind identifies the structural role of a virtual context memory cell.
type CellKind uint8

const (
	CellKindUnknown            CellKind = iota
	CellKindSystemInstructions          // Immutable platform prompt and instructions (prefix anchor)
	CellKindUserConstraints             // Operator intent, pinned constraints, requirements (zero-loss)
	CellKindToolOutput                  // Tool execution outputs (bash, read, grep) subject to demand-paging
	CellKindNegativeFinding             // Verified absence, 0 matches, or failed check (zero-loss)
	CellKindAssistantTurn               // Assistant reasoning and conversational turns
	CellKindUserTurn                    // Interactive conversational user input
)

// String returns the human-readable name of the cell kind.
func (k CellKind) String() string {
	switch k {
	case CellKindSystemInstructions:
		return "system_instructions"
	case CellKindUserConstraints:
		return "user_constraints"
	case CellKindToolOutput:
		return "tool_output"
	case CellKindNegativeFinding:
		return "negative_finding"
	case CellKindAssistantTurn:
		return "assistant_turn"
	case CellKindUserTurn:
		return "user_turn"
	default:
		return "unknown"
	}
}

// IsPrefixAnchor reports whether the cell kind belongs to the immutable prefix anchor.
func (k CellKind) IsPrefixAnchor() bool {
	return k == CellKindSystemInstructions || k == CellKindUserConstraints
}

// IsZeroLoss reports whether the cell kind must never be dropped or lossily compacted.
func (k CellKind) IsZeroLoss() bool {
	return k == CellKindSystemInstructions || k == CellKindUserConstraints || k == CellKindNegativeFinding
}

// ContextCell represents one typed, content-addressed unit of virtual context memory.
type ContextCell struct {
	ID             uint64            `json:"id"`
	Turn           int               `json:"turn"`
	Kind           CellKind          `json:"kind"`
	Role           string            `json:"role"` // "system", "user", "assistant", "tool"
	ToolName       string            `json:"tool_name,omitempty"`
	Query          string            `json:"query,omitempty"` // Search pattern or checked symbol
	Content        []byte            `json:"-"`
	Digest         [32]byte          `json:"-"`
	DigestHex      string            `json:"digest_hex"`
	Tokens         int               `json:"tokens"`
	OriginalBytes  int               `json:"original_bytes,omitempty"`
	OriginalTokens int               `json:"original_tokens,omitempty"`
	Pinned         bool              `json:"pinned"`
	PagedOut       bool              `json:"paged_out"`
	Summary        string            `json:"summary,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

// computeDigest ensures SHA256 digest, hex string, and token estimations are populated.
func (c *ContextCell) computeDigest() {
	if c.Digest == [32]byte{} && len(c.Content) > 0 {
		c.Digest = sha256.Sum256(c.Content)
	}
	if c.DigestHex == "" && c.Digest != [32]byte{} {
		c.DigestHex = hex.EncodeToString(c.Digest[:])
	}
	if c.Tokens <= 0 {
		c.Tokens = EstimateTokens(c.Content)
	}
	if c.OriginalBytes <= 0 {
		c.OriginalBytes = len(c.Content)
	}
	if c.OriginalTokens <= 0 {
		c.OriginalTokens = c.Tokens
	}
}

// FormatDigestCard constructs a deterministic, digest-bound reference card for a paged-out cell.
func FormatDigestCard(tool string, digestHex string, origBytes int, origTokens int, query string, summary string) []byte {
	var sb strings.Builder
	sb.WriteString("[PAGED_OUT_TOOL_OUTPUT tool=")
	if tool != "" {
		sb.WriteString(tool)
	} else {
		sb.WriteString("tool")
	}
	sb.WriteString(" digest=sha256:")
	sb.WriteString(digestHex)
	fmt.Fprintf(&sb, " bytes=%d tokens=%d", origBytes, origTokens)
	if query != "" {
		sb.WriteString(" query=\"")
		sb.WriteString(query)
		sb.WriteString("\"")
	}
	sb.WriteString("]\n")
	sb.WriteString("Ref: cas://sha256:")
	sb.WriteString(digestHex)
	sb.WriteString("\n")
	if summary != "" {
		sb.WriteString("Summary: ")
		sb.WriteString(summary)
		sb.WriteString("\n")
	}
	sb.WriteString("Demand-Page: fault into context via PageIn(digest)\n")
	sb.WriteString("[/PAGED_OUT_TOOL_OUTPUT]")
	return []byte(sb.String())
}

// summarizeContent extracts a short, deterministic single-line preview of content.
func summarizeContent(content []byte, maxLen int) string {
	if len(content) == 0 {
		return ""
	}
	if maxLen <= 0 {
		maxLen = 96
	}
	s := strings.TrimSpace(string(content))
	if idx := strings.IndexByte(s, '\n'); idx != -1 && idx < maxLen {
		s = s[:idx]
	} else if len(s) > maxLen {
		s = s[:maxLen] + "..."
	}
	return strings.TrimSpace(s)
}

// ProjectedContext represents the rendered, budget-constrained projection of virtual context memory.
type ProjectedContext struct {
	Cells             []ContextCell `json:"cells"`
	TotalTokens       int           `json:"total_tokens"`
	PrefixTokens      int           `json:"prefix_tokens"`
	PrefixBytes       []byte        `json:"prefix_bytes"`
	RenderedBytes     []byte        `json:"rendered_bytes"`
	PinnedConstraints []ContextCell `json:"pinned_constraints"`
	NegativeFindings  []ContextCell `json:"negative_findings"`
	PagedOutCount     int           `json:"paged_out_count"`
	ResidentCount     int           `json:"resident_count"`
}

// String returns the full rendered text of the projected context.
func (p ProjectedContext) String() string {
	return string(p.RenderedBytes)
}

// Bytes returns the raw rendered bytes.
func (p ProjectedContext) Bytes() []byte {
	return p.RenderedBytes
}

// HasPrefixAnchor reports whether the projected bytes strictly start with the prefix bytes.
func (p ProjectedContext) HasPrefixAnchor(prefix []byte) bool {
	return bytes.HasPrefix(p.RenderedBytes, prefix)
}

// PinnedConstraintCount returns the count of preserved pinned constraints.
func (p ProjectedContext) PinnedConstraintCount() int {
	return len(p.PinnedConstraints)
}

// NegativeFindingCount returns the count of preserved negative search findings.
func (p ProjectedContext) NegativeFindingCount() int {
	return len(p.NegativeFindings)
}

// Default constants for VirtualContext.
const (
	DefaultRecentTurnsResident    = 3
	DefaultToolPageOutThreshold   = 64 // tokens; tool outputs older than recent window exceeding this are paged out
	DefaultInitialVirtualCapacity = 64
)

// VirtualContext coordinates structured virtual memory segmentation, demand-paging,
// and prefix-cache-invariant context projection over lossy harness compaction.
// VirtualContextConfig configures demand-paged context storage, HiCache host RAM
// sizing/write policies, single-node NVMe spillover via blobfs, and KVTransferChecksum checks.
type VirtualContextConfig struct {
	RecentTurns            int
	DeviceBytes            int64
	HostRAMBytes           int64
	HiCache                HiCacheTierOptions
	DiskStore              *blobfs.Store
	EnableTransferChecksum bool
}

type vcCellChecksumRecord struct {
	Indices  []uint64           `json:"indices"`
	Checksum KVTransferChecksum `json:"checksum"`
}

type vcSnapshotManifest struct {
	Version          int                             `json:"version"`
	RecentTurns      int                             `json:"recent_turns"`
	MaxTurn          int                             `json:"max_turn"`
	PrefixBytes      []byte                          `json:"prefix_bytes,omitempty"`
	PrefixInline     map[uint64][]byte               `json:"prefix_inline,omitempty"`
	DigestCards      map[uint64][]byte               `json:"digest_cards,omitempty"`
	Cells            []ContextCell                   `json:"cells"`
	PageIndices      []uint64                        `json:"page_indices"`
	TransferChecksum KVTransferChecksum              `json:"transfer_checksum"`
	CellChecksums    map[string]vcCellChecksumRecord `json:"cell_checksums,omitempty"`
}

type VirtualContext struct {
	mu             sync.RWMutex
	cells          []ContextCell
	casStore       map[string][]byte // digestHex -> full content in host RAM
	casOrder       []string
	nextID         uint64
	prefixBytes    []byte // frozen byte-prefix of immutable anchors
	recentTurns    int    // interactive turns to keep resident in full fidelity
	maxTurn        int
	diskStore      *blobfs.Store
	tier           ResolvedHiCacheTier
	hasTier        bool
	maxRAMBytes    int64
	hostRAMBytes   int64
	enableChecksum bool
	nvmeDigests    map[string]bool
	cellChecksums  map[string]vcCellChecksumRecord
	lastSpillErr   error
}

// NewVirtualContext creates a new VirtualContext with default settings.
func NewVirtualContext() *VirtualContext {
	return NewVirtualContextWithConfig(DefaultRecentTurnsResident)
}

// NewVirtualContextWithConfig creates a VirtualContext with a custom recent-turn retention window.
func NewVirtualContextWithConfig(recentTurns int) *VirtualContext {
	if recentTurns < 1 {
		recentTurns = DefaultRecentTurnsResident
	}
	return &VirtualContext{
		cells:         make([]ContextCell, 0, DefaultInitialVirtualCapacity),
		casStore:      make(map[string][]byte),
		recentTurns:   recentTurns,
		nvmeDigests:   make(map[string]bool),
		cellChecksums: make(map[string]vcCellChecksumRecord),
	}
}

// NewVirtualContextWithOptions constructs a VirtualContext configured with HiCache
// host-RAM tiering, optional blobfs NVMe spillover, and KVTransferChecksum verification.
func NewVirtualContextWithOptions(cfg VirtualContextConfig) (*VirtualContext, error) {
	vc := NewVirtualContextWithConfig(cfg.RecentTurns)
	if err := vc.ConfigureDiskSpillover(cfg.DiskStore, cfg.HiCache, cfg.HostRAMBytes, cfg.DeviceBytes, cfg.EnableTransferChecksum); err != nil {
		return nil, err
	}
	return vc, nil
}

// ConfigureDiskSpillover wires single-node blobfs NVMe persistence and HiCache host
// sizing/write policies onto an existing VirtualContext.
func (v *VirtualContext) ConfigureDiskSpillover(store *blobfs.Store, opts HiCacheTierOptions, hostRAMBytes, deviceBytes int64, enableChecksum bool) error {
	if v == nil {
		return nil
	}
	tier, err := ResolveHiCacheTier(opts)
	if err != nil {
		return err
	}
	resolvedHostBytes := hostRAMBytes
	if resolvedHostBytes <= 0 && (opts.FixedBytes > 0 || opts.Ratio > 0 || opts.Mode != "" || deviceBytes > 0) {
		b, berr := tier.HostPoolBytes(deviceBytes)
		if berr != nil {
			return berr
		}
		resolvedHostBytes = b
	}
	v.mu.Lock()
	v.diskStore = store
	v.tier = tier
	v.hasTier = true
	v.maxRAMBytes = resolvedHostBytes
	v.enableChecksum = enableChecksum
	if v.nvmeDigests == nil {
		v.nvmeDigests = make(map[string]bool)
	}
	if v.cellChecksums == nil {
		v.cellChecksums = make(map[string]vcCellChecksumRecord)
	}
	v.mu.Unlock()
	return nil
}

// SetDiskStore binds a blobfs store for durable NVMe spillover.
func (v *VirtualContext) SetDiskStore(store *blobfs.Store) {
	if v == nil {
		return
	}
	v.mu.Lock()
	v.diskStore = store
	if !v.hasTier {
		if t, err := ResolveHiCacheTier(HiCacheTierOptions{}); err == nil {
			v.tier = t
			v.hasTier = true
		}
	}
	v.mu.Unlock()
}

// DiskStore returns the bound blobfs store, if any.
func (v *VirtualContext) DiskStore() *blobfs.Store {
	if v == nil {
		return nil
	}
	v.mu.RLock()
	s := v.diskStore
	v.mu.RUnlock()
	return s
}

// HostRAMBytes returns the current host-RAM CAS payload footprint in bytes.
func (v *VirtualContext) HostRAMBytes() int64 {
	if v == nil {
		return 0
	}
	v.mu.RLock()
	b := v.hostRAMBytes
	v.mu.RUnlock()
	return b
}

// HostMaxRAMBytes returns the configured host-RAM cap in bytes (0 = unbounded).
func (v *VirtualContext) HostMaxRAMBytes() int64 {
	if v == nil {
		return 0
	}
	v.mu.RLock()
	b := v.maxRAMBytes
	v.mu.RUnlock()
	return b
}

// NVMeSpilledCount returns the count of digests durably spilled to blobfs.
func (v *VirtualContext) NVMeSpilledCount() int {
	if v == nil {
		return 0
	}
	v.mu.RLock()
	n := len(v.nvmeDigests)
	v.mu.RUnlock()
	return n
}

// LastSpillError returns the last background/inline disk spillover error observed during AddCell.
func (v *VirtualContext) LastSpillError() error {
	if v == nil {
		return nil
	}
	v.mu.RLock()
	err := v.lastSpillErr
	v.mu.RUnlock()
	return err
}

func vcCellChecksumKey(id uint64, digestHex string) string {
	return fmt.Sprintf("%d:%s", id, digestHex)
}

func vcCellIndices(c ContextCell) []uint64 {
	turn := uint64(0)
	if c.Turn > 0 {
		turn = uint64(c.Turn)
	}
	byteLen := uint64(c.OriginalBytes)
	if byteLen == 0 && !c.PagedOut {
		byteLen = uint64(len(c.Content))
	}
	return []uint64{c.ID, turn, byteLen}
}

func (v *VirtualContext) putCASLocked(digest string, content []byte) {
	if prev, ok := v.casStore[digest]; ok {
		v.hostRAMBytes -= int64(len(prev))
	} else {
		v.casOrder = append(v.casOrder, digest)
	}
	cp := make([]byte, len(content))
	copy(cp, content)
	v.casStore[digest] = cp
	v.hostRAMBytes += int64(len(cp))
}

func (v *VirtualContext) dropRAMEntryLocked(digest string) {
	if prev, ok := v.casStore[digest]; ok {
		v.hostRAMBytes -= int64(len(prev))
		if v.hostRAMBytes < 0 {
			v.hostRAMBytes = 0
		}
		delete(v.casStore, digest)
	}
}

func (v *VirtualContext) shouldWriteThroughLocked(c ContextCell) bool {
	if !v.hasTier {
		return v.diskStore != nil
	}
	if v.tier.Mode == HiCacheHostModeBufferOnly {
		return true
	}
	switch v.tier.WritePolicy {
	case HiCacheWriteBack:
		return false
	case HiCacheWriteThroughSelective:
		return c.Pinned || c.Kind.IsZeroLoss() || c.Kind == CellKindToolOutput
	default:
		return true
	}
}

// AddCell inserts a ContextCell into virtual memory, indexing its SHA256 digest into the CAS store
// and applying configured HiCache write policies and NVMe spillover.
func (v *VirtualContext) AddCell(c ContextCell) uint64 {
	v.mu.Lock()
	id := atomic.AddUint64(&v.nextID, 1)
	c.ID = id
	c.computeDigest()

	// Enforce zero-loss invariants on typed cells
	if c.Kind.IsZeroLoss() {
		c.Pinned = true
	}

	type spillItem struct {
		digest string
		body   []byte
	}
	var toSpill []spillItem
	var dropAfterSpill []string

	// Index raw content into host RAM CAS store
	if len(c.Content) > 0 {
		v.putCASLocked(c.DigestHex, c.Content)
		if v.enableChecksum {
			idx := vcCellIndices(c)
			v.cellChecksums[vcCellChecksumKey(c.ID, c.DigestHex)] = vcCellChecksumRecord{
				Indices:  idx,
				Checksum: NewKVTransferChecksum(idx),
			}
		}
		if v.diskStore != nil && v.shouldWriteThroughLocked(c) {
			cp := make([]byte, len(c.Content))
			copy(cp, c.Content)
			toSpill = append(toSpill, spillItem{digest: c.DigestHex, body: cp})
			if v.hasTier && v.tier.Mode == HiCacheHostModeBufferOnly {
				dropAfterSpill = append(dropAfterSpill, c.DigestHex)
			}
		}
		if v.diskStore != nil && v.maxRAMBytes > 0 && v.hostRAMBytes > v.maxRAMBytes {
			// Spill oldest RAM CAS entries to NVMe so host RAM stays within HiCache budget.
			projectedRAM := v.hostRAMBytes
			for _, d := range v.casOrder {
				if projectedRAM <= v.maxRAMBytes {
					break
				}
				if d == c.DigestHex && !(v.hasTier && v.tier.Mode == HiCacheHostModeBufferOnly) {
					continue
				}
				if body, exists := v.casStore[d]; exists {
					if !v.nvmeDigests[d] {
						cp := make([]byte, len(body))
						copy(cp, body)
						toSpill = append(toSpill, spillItem{digest: d, body: cp})
					}
					dropAfterSpill = append(dropAfterSpill, d)
					projectedRAM -= int64(len(body))
				}
			}
		}
	}

	if c.Turn > v.maxTurn {
		v.maxTurn = c.Turn
	}

	v.cells = append(v.cells, c)

	// If a new prefix anchor cell is registered at turn 0, invalidate cached prefix bytes
	// so the initial prefix anchor is rendered completely. Once turns advance past 0,
	// the prefix anchor is strictly immutable.
	if c.Kind.IsPrefixAnchor() && c.Turn == 0 {
		v.prefixBytes = nil
	}
	disk := v.diskStore
	v.mu.Unlock()

	if disk != nil && len(toSpill) > 0 {
		ctx := context.Background()
		spilledOK := make(map[string]bool, len(toSpill))
		var firstErr error
		for _, item := range toSpill {
			if _, err := spillToBlobfs(ctx, disk, item.body, true); err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			spilledOK[item.digest] = true
		}
		v.mu.Lock()
		if firstErr != nil {
			v.lastSpillErr = firstErr
		}
		for d := range spilledOK {
			v.nvmeDigests[d] = true
		}
		for _, d := range dropAfterSpill {
			if v.nvmeDigests[d] {
				v.dropRAMEntryLocked(d)
			}
		}
		v.mu.Unlock()
	}

	return id
}

// AddSystemInstructions inserts an immutable system prompt into the prefix anchor.
func (v *VirtualContext) AddSystemInstructions(content []byte) uint64 {
	return v.AddCell(ContextCell{
		Turn:    0,
		Kind:    CellKindSystemInstructions,
		Role:    "system",
		Content: content,
		Pinned:  true,
	})
}

// AddUserConstraint inserts a pinned user constraint into virtual context memory.
func (v *VirtualContext) AddUserConstraint(content []byte, pinned bool) uint64 {
	return v.AddCell(ContextCell{
		Turn:    0,
		Kind:    CellKindUserConstraints,
		Role:    "user",
		Content: content,
		Pinned:  pinned,
	})
}

// AddToolOutput inserts a tool execution result into virtual memory.
func (v *VirtualContext) AddToolOutput(turn int, toolName string, content []byte) uint64 {
	return v.AddCell(ContextCell{
		Turn:     turn,
		Kind:     CellKindToolOutput,
		Role:     "tool",
		ToolName: toolName,
		Content:  content,
	})
}

// AddNegativeFinding records a verified absence or negative search result with zero-loss guarantee.
func (v *VirtualContext) AddNegativeFinding(turn int, query string, finding []byte) uint64 {
	return v.AddCell(ContextCell{
		Turn:     turn,
		Kind:     CellKindNegativeFinding,
		Role:     "tool",
		ToolName: "verifier",
		Query:    query,
		Content:  finding,
		Pinned:   true,
	})
}

// AddAssistantTurn records an assistant reasoning turn.
func (v *VirtualContext) AddAssistantTurn(turn int, content []byte) uint64 {
	return v.AddCell(ContextCell{
		Turn:    turn,
		Kind:    CellKindAssistantTurn,
		Role:    "assistant",
		Content: content,
	})
}

// AddUserTurn records a conversational user turn.
func (v *VirtualContext) AddUserTurn(turn int, content []byte) uint64 {
	return v.AddCell(ContextCell{
		Turn:    turn,
		Kind:    CellKindUserTurn,
		Role:    "user",
		Content: content,
	})
}

// PageIn resolves paged-out content from the content-addressed store (RAM or blobfs NVMe)
// by SHA256 digest, enforcing SHA-256 and KVTransferChecksum integrity (fail closed on corruption).
func (v *VirtualContext) PageIn(digestHex string) ([]byte, error) {
	digestHex = strings.TrimPrefix(digestHex, "sha256:")

	v.mu.RLock()
	content, ok := v.casStore[digestHex]
	disk := v.diskStore
	enableChk := v.enableChecksum
	type vcCellVerifyItem struct {
		idx []uint64
		rec vcCellChecksumRecord
	}
	var chkChecks []vcCellVerifyItem
	if enableChk {
		for _, c := range v.cells {
			if c.DigestHex != digestHex {
				continue
			}
			if rec, exists := v.cellChecksums[vcCellChecksumKey(c.ID, digestHex)]; exists {
				chkChecks = append(chkChecks, vcCellVerifyItem{
					idx: vcCellIndices(c),
					rec: rec,
				})
			}
		}
		if len(chkChecks) == 0 {
			if rec, exists := v.cellChecksums[digestHex]; exists {
				chkChecks = append(chkChecks, vcCellVerifyItem{
					idx: rec.Indices,
					rec: rec,
				})
			}
		}
	}
	hasTier := v.hasTier
	tierMode := v.tier.Mode
	maxRAM := v.maxRAMBytes
	v.mu.RUnlock()

	if ok {
		if isHex64(digestHex) {
			if err := verifyPayloadSHA256(digestHex, content); err != nil {
				return nil, err
			}
		}
		if enableChk {
			for _, chk := range chkChecks {
				if err := chk.rec.Checksum.Verify(chk.idx); err != nil {
					return nil, err
				}
			}
		}
		cp := make([]byte, len(content))
		copy(cp, content)
		return cp, nil
	}

	if disk != nil {
		recovered, err := recoverFromBlobfs(context.Background(), disk, digestHex)
		if err != nil {
			return nil, err
		}
		if enableChk {
			for _, chk := range chkChecks {
				if err := chk.rec.Checksum.Verify(chk.idx); err != nil {
					return nil, err
				}
			}
		}
		if (!hasTier || tierMode != HiCacheHostModeBufferOnly) && (maxRAM <= 0 || int64(len(recovered)) <= maxRAM) {
			v.mu.Lock()
			v.putCASLocked(digestHex, recovered)
			v.nvmeDigests[digestHex] = true
			v.mu.Unlock()
		}
		cp := make([]byte, len(recovered))
		copy(cp, recovered)
		return cp, nil
	}

	return nil, fmt.Errorf("ctxmmu: page fault: digest %s not found in CAS store", digestHex)
}

// FlushToNVMe spills all resident host-RAM CAS entries onto the bound blobfs store.
func (v *VirtualContext) FlushToNVMe() (int, error) {
	if v == nil {
		return 0, nil
	}
	type item struct {
		digest string
		body   []byte
	}
	v.mu.RLock()
	disk := v.diskStore
	if disk == nil {
		v.mu.RUnlock()
		return 0, ErrSpilloverDiskUnavailable
	}
	var pending []item
	for _, d := range v.casOrder {
		if body, ok := v.casStore[d]; ok && !v.nvmeDigests[d] {
			cp := make([]byte, len(body))
			copy(cp, body)
			pending = append(pending, item{digest: d, body: cp})
		}
	}
	v.mu.RUnlock()

	ctx := context.Background()
	flushed := 0
	for _, it := range pending {
		if _, err := spillToBlobfs(ctx, disk, it.body, true); err != nil {
			return flushed, err
		}
		v.mu.Lock()
		v.nvmeDigests[it.digest] = true
		v.mu.Unlock()
		flushed++
	}
	return flushed, nil
}

// SpillMiddleOutUnderBudget projects middle-out compaction under maxTokens, persists any
// evicted/paged cell payloads to the bound blobfs store, and releases cold middle-cell RAM CAS copies.
func (v *VirtualContext) SpillMiddleOutUnderBudget(maxTokens int) (ProjectedContext, error) {
	projected := v.ProjectView(maxTokens)
	if v == nil {
		return projected, nil
	}

	type spillItem struct {
		digest string
		body   []byte
	}
	v.mu.Lock()
	disk := v.diskStore
	pagedSet := make(map[uint64]bool)
	for _, pc := range projected.Cells {
		if pc.PagedOut {
			pagedSet[pc.ID] = true
		}
	}
	var toSpill []spillItem
	var pagedDigests []string
	for i := range v.cells {
		c := &v.cells[i]
		if !pagedSet[c.ID] || c.Kind.IsPrefixAnchor() || c.Pinned {
			continue
		}
		c.PagedOut = true
		if c.Kind == CellKindToolOutput {
			sum := c.Summary
			if sum == "" {
				sum = summarizeContent(c.Content, 96)
			}
			card := FormatDigestCard(c.ToolName, c.DigestHex, c.OriginalBytes, c.OriginalTokens, c.Query, sum)
			c.Content = card
			c.Tokens = EstimateTokens(card)
		} else if c.Kind == CellKindAssistantTurn {
			c.Content = nil
			c.Tokens = EstimateTokens([]byte(fmt.Sprintf("[PAGED_OUT_ASSISTANT turn=%d digest=sha256:%s bytes=%d]\n", c.Turn, c.DigestHex, c.OriginalBytes)))
		}
		if body, ok := v.casStore[c.DigestHex]; ok {
			if disk != nil && !v.nvmeDigests[c.DigestHex] {
				cp := make([]byte, len(body))
				copy(cp, body)
				toSpill = append(toSpill, spillItem{digest: c.DigestHex, body: cp})
			}
			pagedDigests = append(pagedDigests, c.DigestHex)
		}
	}
	v.mu.Unlock()

	if disk != nil {
		ctx := context.Background()
		for _, it := range toSpill {
			if _, err := spillToBlobfs(ctx, disk, it.body, true); err != nil {
				return projected, err
			}
			v.mu.Lock()
			v.nvmeDigests[it.digest] = true
			v.mu.Unlock()
		}
		v.mu.Lock()
		for _, d := range pagedDigests {
			if v.nvmeDigests[d] {
				v.dropRAMEntryLocked(d)
			}
		}
		v.mu.Unlock()
	}
	return projected, nil
}

// SaveSnapshotToDisk flushes all cell payloads to blobfs, builds a KVTransferChecksum over the
// ordered cell page-index vector, and stores a verifiable manifest blob returning its SHA-256 digest.
func (v *VirtualContext) SaveSnapshotToDisk(ctx context.Context) (string, error) {
	if v == nil {
		return "", fmt.Errorf("ctxmmu: nil VirtualContext")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	v.mu.RLock()
	disk := v.diskStore
	if disk == nil {
		v.mu.RUnlock()
		return "", ErrSpilloverDiskUnavailable
	}
	cellsCopy := make([]ContextCell, len(v.cells))
	copy(cellsCopy, v.cells)
	prefixCopy := append([]byte(nil), v.prefixBytes...)
	recentTurns := v.recentTurns
	maxTurn := v.maxTurn
	enableChk := v.enableChecksum
	casSnap := make(map[string][]byte, len(v.casStore))
	for k, val := range v.casStore {
		cp := make([]byte, len(val))
		copy(cp, val)
		casSnap[k] = cp
	}
	existingChecksums := make(map[string]vcCellChecksumRecord, len(v.cellChecksums))
	for k, rec := range v.cellChecksums {
		existingChecksums[k] = rec
	}
	v.mu.RUnlock()

	pageIndices := make([]uint64, 0, len(cellsCopy)*3)
	metaCells := make([]ContextCell, len(cellsCopy))
	cellChecksums := make(map[string]vcCellChecksumRecord, len(cellsCopy))
	prefixInline := make(map[uint64][]byte)
	digestCards := make(map[uint64][]byte)

	for i, c := range cellsCopy {
		var rawBody []byte
		if c.DigestHex != "" {
			if ramBody, ok := casSnap[c.DigestHex]; ok {
				rawBody = ramBody
			}
		}
		if len(rawBody) == 0 && !c.PagedOut {
			rawBody = c.Content
		}
		if len(rawBody) > 0 {
			if _, err := spillToBlobfs(ctx, disk, rawBody, true); err != nil {
				return "", err
			}
			v.mu.Lock()
			v.nvmeDigests[c.DigestHex] = true
			v.mu.Unlock()
		}
		mc := c
		// Keep small immutable prefix anchors inline; keep digest card in DigestCards when
		// already paged out, and leave raw payloads out of the manifest for demand PageIn.
		if c.Kind.IsPrefixAnchor() {
			if len(rawBody) > 0 {
				prefixInline[c.ID] = append([]byte(nil), rawBody...)
			}
		} else if c.PagedOut && c.Kind == CellKindToolOutput && len(c.Content) > 0 {
			digestCards[c.ID] = append([]byte(nil), c.Content...)
		}
		mc.Content = nil
		metaCells[i] = mc
		idx := vcCellIndices(c)
		pageIndices = append(pageIndices, idx...)
		if c.DigestHex != "" {
			chkKey := vcCellChecksumKey(c.ID, c.DigestHex)
			if rec, ok := existingChecksums[chkKey]; ok {
				cellChecksums[chkKey] = rec
			} else if rec, ok := existingChecksums[c.DigestHex]; ok && rec.Checksum.Verify(idx) == nil {
				cellChecksums[chkKey] = rec
			} else if enableChk {
				cellChecksums[chkKey] = vcCellChecksumRecord{
					Indices:  idx,
					Checksum: NewKVTransferChecksum(idx),
				}
			}
		}
	}

	manifest := vcSnapshotManifest{
		Version:          1,
		RecentTurns:      recentTurns,
		MaxTurn:          maxTurn,
		PrefixBytes:      prefixCopy,
		PrefixInline:     prefixInline,
		DigestCards:      digestCards,
		Cells:            metaCells,
		PageIndices:      pageIndices,
		TransferChecksum: NewKVTransferChecksum(pageIndices),
		CellChecksums:    cellChecksums,
	}
	return encodeJSONToBlobfs(ctx, disk, manifest, true)
}

// RecoverVirtualContextFromDisk restores a VirtualContext from a blobfs manifest digest,
// verifying SHA-256 and KVTransferChecksum integrity (fail closed on corruption or tampering).
// Cold non-prefix cells remain unloaded in host RAM until demand PageIn faults them back.
func RecoverVirtualContextFromDisk(ctx context.Context, store *blobfs.Store, manifestDigest string, opts ...VirtualContextConfig) (*VirtualContext, error) {
	if store == nil {
		return nil, ErrSpilloverDiskUnavailable
	}
	if ctx == nil {
		ctx = context.Background()
	}
	var manifest vcSnapshotManifest
	if err := decodeJSONFromBlobfs(ctx, store, manifestDigest, &manifest); err != nil {
		return nil, err
	}
	if err := manifest.TransferChecksum.Verify(manifest.PageIndices); err != nil {
		return nil, err
	}

	var cfg VirtualContextConfig
	if len(opts) > 0 {
		cfg = opts[0]
	}
	if cfg.RecentTurns <= 0 {
		cfg.RecentTurns = manifest.RecentTurns
	}
	cfg.DiskStore = store
	vc, err := NewVirtualContextWithOptions(cfg)
	if err != nil {
		return nil, err
	}

	var maxID uint64
	recomputedIndices := make([]uint64, 0, len(manifest.PageIndices))
	for i := range manifest.Cells {
		c := manifest.Cells[i]
		if c.ID > maxID {
			maxID = c.ID
		}
		if c.Kind.IsPrefixAnchor() {
			if raw, ok := manifest.PrefixInline[c.ID]; ok && len(raw) > 0 {
				c.Content = append([]byte(nil), raw...)
			}
		} else if c.PagedOut && c.Kind == CellKindToolOutput {
			if card, ok := manifest.DigestCards[c.ID]; ok && len(card) > 0 {
				c.Content = append([]byte(nil), card...)
			}
		}
		manifest.Cells[i] = c

		// Rebuild canonical page-index vector from manifest OriginalBytes/IDs/turns consistently,
		// regardless of whether Content currently holds a paged-out digest card.
		idx := vcCellIndices(c)
		recomputedIndices = append(recomputedIndices, idx...)
		chkKey := vcCellChecksumKey(c.ID, c.DigestHex)
		if rec, ok := manifest.CellChecksums[chkKey]; ok {
			if err := rec.Checksum.Verify(idx); err != nil {
				return nil, err
			}
			vc.cellChecksums[chkKey] = rec
		} else if rec, ok := manifest.CellChecksums[c.DigestHex]; ok {
			if err := rec.Checksum.Verify(idx); err != nil {
				return nil, err
			}
			vc.cellChecksums[chkKey] = rec
		} else if vc.enableChecksum && c.DigestHex != "" {
			vc.cellChecksums[chkKey] = vcCellChecksumRecord{
				Indices:  idx,
				Checksum: NewKVTransferChecksum(idx),
			}
		}
		if c.DigestHex != "" {
			vc.nvmeDigests[c.DigestHex] = true
		}
		// Only seed RAM CAS from un-paged inline cells (e.g. prefix anchors); never hash or insert
		// a paged-out digest card under the original payload DigestHex.
		if !c.PagedOut && len(c.Content) > 0 && c.DigestHex != "" {
			if err := verifyPayloadSHA256(c.DigestHex, c.Content); err != nil {
				return nil, err
			}
			vc.putCASLocked(c.DigestHex, c.Content)
		}
	}
	if err := manifest.TransferChecksum.Verify(recomputedIndices); err != nil {
		return nil, err
	}

	vc.cells = manifest.Cells
	vc.prefixBytes = append([]byte(nil), manifest.PrefixBytes...)
	vc.maxTurn = manifest.MaxTurn
	vc.nextID = maxID
	return vc, nil
}

// formatCell renders a single ContextCell into its deterministic wire format.
func formatCell(c *ContextCell) []byte {
	var sb strings.Builder
	switch c.Kind {
	case CellKindSystemInstructions:
		sb.WriteString("[SYSTEM_INSTRUCTIONS]\n")
		sb.Write(c.Content)
		sb.WriteString("\n[/SYSTEM_INSTRUCTIONS]")
	case CellKindUserConstraints:
		fmt.Fprintf(&sb, "[USER_CONSTRAINT id=%d]\n", c.ID)
		sb.Write(c.Content)
		sb.WriteString("\n[/USER_CONSTRAINT]")
	case CellKindNegativeFinding:
		fmt.Fprintf(&sb, "[NEGATIVE_FINDING turn=%d query=\"%s\"]\n", c.Turn, c.Query)
		sb.Write(c.Content)
		sb.WriteString("\n[/NEGATIVE_FINDING]")
	case CellKindToolOutput:
		if c.PagedOut {
			sb.Write(c.Content) // already formatted as digest card
		} else {
			fmt.Fprintf(&sb, "[TOOL_OUTPUT turn=%d tool=%s]\n", c.Turn, c.ToolName)
			sb.Write(c.Content)
			sb.WriteString("\n[/TOOL_OUTPUT]")
		}
	case CellKindAssistantTurn:
		if c.PagedOut {
			fmt.Fprintf(&sb, "[PAGED_OUT_ASSISTANT turn=%d digest=sha256:%s bytes=%d]\n", c.Turn, c.DigestHex, c.OriginalBytes)
			sb.WriteString("Ref: cas://sha256:")
			sb.WriteString(c.DigestHex)
			sb.WriteString("\n[/PAGED_OUT_ASSISTANT]")
		} else {
			fmt.Fprintf(&sb, "[ASSISTANT turn=%d]\n", c.Turn)
			sb.Write(c.Content)
			sb.WriteString("\n[/ASSISTANT]")
		}
	case CellKindUserTurn:
		fmt.Fprintf(&sb, "[USER turn=%d]\n", c.Turn)
		sb.Write(c.Content)
		sb.WriteString("\n[/USER]")
	default:
		sb.Write(c.Content)
	}
	return []byte(sb.String())
}

// ProjectView renders a budget-constrained context view, projecting older tool outputs
// to digest-bound cards while preserving immutable prefix anchors and negative findings.
func (v *VirtualContext) ProjectView(maxTokens int) ProjectedContext {
	v.mu.Lock()
	defer v.mu.Unlock()

	if maxTokens <= 0 {
		maxTokens = 1024 * 1024 // unconstrained
	}

	// 1. Partition cells into Prefix Anchors vs Remainder
	var prefixCells []ContextCell
	var remainderCells []ContextCell
	var pinnedConstraints []ContextCell
	var negativeFindings []ContextCell

	for _, c := range v.cells {
		if c.Kind.IsPrefixAnchor() && c.Turn == 0 {
			prefixCells = append(prefixCells, c)
			if c.Kind == CellKindUserConstraints || (c.Pinned && c.Kind != CellKindSystemInstructions && c.Kind != CellKindNegativeFinding) {
				pinnedConstraints = append(pinnedConstraints, c)
			}
		} else {
			remainderCells = append(remainderCells, c)
			if c.Kind == CellKindUserConstraints || (c.Pinned && c.Kind != CellKindSystemInstructions && c.Kind != CellKindNegativeFinding) {
				pinnedConstraints = append(pinnedConstraints, c)
			}
			if c.Kind == CellKindNegativeFinding {
				negativeFindings = append(negativeFindings, c)
			}
		}
	}

	// 2. Render Prefix Anchor deterministically
	if len(v.prefixBytes) == 0 {
		var pBuf bytes.Buffer
		for i, c := range prefixCells {
			if i > 0 {
				pBuf.WriteString("\n\n")
			}
			pBuf.Write(formatCell(&c))
		}
		v.prefixBytes = pBuf.Bytes()
	}

	prefixTokens := EstimateTokens(v.prefixBytes)

	// 3. Clone remainder cells to evaluate projection
	projectedRemainder := make([]ContextCell, len(remainderCells))
	copy(projectedRemainder, remainderCells)

	// Determine active turn boundary
	recentWindowFloor := v.maxTurn - v.recentTurns + 1
	if recentWindowFloor < 1 {
		recentWindowFloor = 1
	}

	// Helper to calculate total tokens of current projection
	calcTokens := func() int {
		tok := prefixTokens
		for i := range projectedRemainder {
			tok += projectedRemainder[i].Tokens
		}
		return tok
	}

	// Pass A: If over budget, page out older tool outputs outside the recent window
	if calcTokens() > maxTokens {
		for i := range projectedRemainder {
			c := &projectedRemainder[i]
			if c.Kind == CellKindToolOutput && !c.PagedOut && c.Turn < recentWindowFloor {
				sum := c.Summary
				if sum == "" {
					sum = summarizeContent(c.Content, 96)
				}
				card := FormatDigestCard(c.ToolName, c.DigestHex, c.OriginalBytes, c.OriginalTokens, c.Query, sum)
				c.PagedOut = true
				c.Content = card
				c.Tokens = EstimateTokens(card)
				if calcTokens() <= maxTokens {
					break
				}
			}
		}
	}

	// Pass B: If still over budget, page out remaining tool outputs from oldest to newest
	if calcTokens() > maxTokens {
		for i := range projectedRemainder {
			c := &projectedRemainder[i]
			if c.Kind == CellKindToolOutput && !c.PagedOut {
				sum := c.Summary
				if sum == "" {
					sum = summarizeContent(c.Content, 96)
				}
				card := FormatDigestCard(c.ToolName, c.DigestHex, c.OriginalBytes, c.OriginalTokens, c.Query, sum)
				c.PagedOut = true
				c.Content = card
				c.Tokens = EstimateTokens(card)

				if calcTokens() <= maxTokens {
					break
				}
			}
		}
	}

	// Pass C: If still over budget, page out older assistant turns (excluding pinned / negative findings)
	if calcTokens() > maxTokens {
		for i := range projectedRemainder {
			c := &projectedRemainder[i]
			if c.Kind == CellKindAssistantTurn && !c.PagedOut && c.Turn < recentWindowFloor {
				c.PagedOut = true
				c.Tokens = EstimateTokens([]byte(fmt.Sprintf("[PAGED_OUT_ASSISTANT turn=%d digest=sha256:%s bytes=%d]\n", c.Turn, c.DigestHex, c.OriginalBytes)))
				if calcTokens() <= maxTokens {
					break
				}
			}
		}
	}

	// 4. Render the Full Projected Context
	var outBuf bytes.Buffer
	outBuf.Write(v.prefixBytes)

	allProjectedCells := make([]ContextCell, 0, len(prefixCells)+len(projectedRemainder))
	allProjectedCells = append(allProjectedCells, prefixCells...)
	allProjectedCells = append(allProjectedCells, projectedRemainder...)

	pagedCount := 0
	residentCount := 0

	for i := range projectedRemainder {
		outBuf.WriteString("\n\n")
		outBuf.Write(formatCell(&projectedRemainder[i]))
		if projectedRemainder[i].PagedOut {
			pagedCount++
		} else {
			residentCount++
		}
	}

	// Count prefix cells as resident
	residentCount += len(prefixCells)

	rendered := outBuf.Bytes()
	totalTokens := EstimateTokens(rendered)

	return ProjectedContext{
		Cells:             allProjectedCells,
		TotalTokens:       totalTokens,
		PrefixTokens:      prefixTokens,
		PrefixBytes:       v.prefixBytes,
		RenderedBytes:     rendered,
		PinnedConstraints: pinnedConstraints,
		NegativeFindings:  negativeFindings,
		PagedOutCount:     pagedCount,
		ResidentCount:     residentCount,
	}
}
