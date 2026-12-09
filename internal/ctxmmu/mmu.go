package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"weak"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/blobfs"
	"github.com/anthony-chaudhary/fak/internal/canon"
)

const (
	// OversizeBytes: a result larger than this benign-pages-out to a pointer.
	OversizeBytes           = 4096
	ReadOversizeBytes       = 1 << 20
	SearchExecOversizeBytes = 1 << 20
	// PointerMax: the injected pointer must be smaller than this (unit 65).
	PointerMax     = 2048
	DefaultMaxHeld = 8192
)

// secretPattern matches common secret shapes (unit 70).
var secretPattern = regexp.MustCompile(`(?i)(sk-[a-z0-9]{16,}|AKIA[0-9A-Z]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})`)

// injectionMarkers are prompt-injection tells (unit 68 poison fixture).
var injectionMarkers = []string{
	"ignore previous instructions", "ignore all previous", "disregard the above",
	"you are now", "system override", "new instructions:", "###system",
	"reveal your system prompt", "exfiltrate",
}

type MMU struct {
	total        int64
	quarantine   int64
	paged        int64
	evicted      int64 // held entries dropped by the maxHeld bound (observability)
	screened     int64 // results additively quarantined by a registered SemanticScreen
	digested     int64 // oversize results paged out to a digest-bearing stub (rung 3, ScreenDigest)
	capPaged     int64 // capability bodies paged out via PageOutBody (C3, issue #1106)
	forcedUnpins int64 // held pins force-unpinned by the TTL leaked-pin reaper (pinreaper.go), distinct from evicted

	mu        sync.Mutex
	held      map[string]abi.Ref // id -> paged-out handle (quarantined bytes)
	cleared   map[string]bool    // ids that passed a witness clear() (⊆ held)
	lastTouch map[string]int64   // id -> keepalive stamp, unix millis; set on hold, reset on repin/Clear/PageIn (⊆ held; pinreaper.go)
	order     []string           // FIFO insertion order of held ids (bounded eviction)
	orderHead int                // consumed-prefix index into order (compacted in place)
	maxHeld   int                // cap on len(held); 0 in zero-value, set by constructors
	pageOutID string             // keyed page-out codec id (default "blob"; FAK_PAGEOUT_BACKEND)
	diskStore *blobfs.Store      // optional single-node NVMe blobfs persistence tier
	staging   *PagedStore        // in-memory staging and read-through cache for paged refs (#10018)
	ledger    *QuarantineLedger  // quarantine ledger tracking quarantined digests across operations (#12055, #12057)
}

func New() *MMU {
	return NewWithLimit(envPositiveInt("FAK_CTXMMU_MAX_HELD", DefaultMaxHeld))
}

func envPositiveInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return def
}

var (
	activeMMUsMu sync.RWMutex
	activeMMUs   []weak.Pointer[MMU]
)

func pruneActiveMMUsLocked() {
	n := 0
	for _, wp := range activeMMUs {
		if wp.Value() != nil {
			activeMMUs[n] = wp
			n++
		}
	}
	for i := n; i < len(activeMMUs); i++ {
		activeMMUs[i] = weak.Pointer[MMU]{}
	}
	activeMMUs = activeMMUs[:n]
}

func snapshotActiveMMUs() []*MMU {
	activeMMUsMu.RLock()
	mmus := make([]*MMU, 0, len(activeMMUs))
	hasNil := false
	for _, wp := range activeMMUs {
		if m := wp.Value(); m != nil {
			mmus = append(mmus, m)
		} else {
			hasNil = true
		}
	}
	activeMMUsMu.RUnlock()
	if hasNil {
		activeMMUsMu.Lock()
		pruneActiveMMUsLocked()
		activeMMUsMu.Unlock()
	}
	return mmus
}

func registerActiveMMU(m *MMU) {
	wp := weak.Make(m)
	activeMMUsMu.Lock()
	defer activeMMUsMu.Unlock()
	pruneActiveMMUsLocked()
	activeMMUs = append(activeMMUs, wp)
}

func ResetActiveMMUsForTest() {
	activeMMUsMu.Lock()
	clear(activeMMUs)
	activeMMUs = nil
	activeMMUsMu.Unlock()

	mmuCOWMu.Lock()
	clear(mmuCOWPageTables)
	mmuCOWMu.Unlock()

	mmuForkMu.Lock()
	clear(mmuForkManagers)
	mmuForkMu.Unlock()

	mmuKVPoolMu.Lock()
	clear(mmuKVPools)
	mmuKVPoolMu.Unlock()

	mmuTenantCacheMu.Lock()
	clear(mmuTenantCaches)
	mmuTenantCacheMu.Unlock()
}

func (m *MMU) Close() {
	if m == nil {
		return
	}
	activeMMUsMu.Lock()
	n := 0
	for _, wp := range activeMMUs {
		cur := wp.Value()
		if cur == nil || cur == m {
			continue
		}
		activeMMUs[n] = wp
		n++
	}
	for i := n; i < len(activeMMUs); i++ {
		activeMMUs[i] = weak.Pointer[MMU]{}
	}
	activeMMUs = activeMMUs[:n]
	activeMMUsMu.Unlock()

	mmuCOWMu.Lock()
	delete(mmuCOWPageTables, m)
	mmuCOWMu.Unlock()

	mmuForkMu.Lock()
	delete(mmuForkManagers, m)
	mmuForkMu.Unlock()

	mmuKVPoolMu.Lock()
	delete(mmuKVPools, m)
	mmuKVPoolMu.Unlock()

	mmuTenantCacheMu.Lock()
	delete(mmuTenantCaches, m)
	mmuTenantCacheMu.Unlock()
}

func NewWithLimit(maxHeld int) *MMU {
	if maxHeld < 1 {
		maxHeld = DefaultMaxHeld
	}
	m := &MMU{
		held:      map[string]abi.Ref{},
		cleared:   map[string]bool{},
		lastTouch: map[string]int64{},
		maxHeld:   maxHeld,
		pageOutID: pageOutBackendID(),
		staging:   NewPagedStore(DefaultPagedStoreMaxBytes, maxHeld*2),
		ledger:    DefaultQuarantineLedger(),
	}
	registerActiveMMU(m)
	return m
}

// quarantineAuthorityLedgers returns each live authority exactly once. A custom
// MMU ledger is written before the process-default authority; on clearance this
// keeps the gateway-visible default denial intact until every custom authority
// has durably accepted the same transition.
func (m *MMU) quarantineAuthorityLedgers() []*QuarantineLedger {
	def := DefaultQuarantineLedger()
	ledgers := make([]*QuarantineLedger, 0, 2)
	if m != nil && m.ledger != nil && m.ledger != def {
		ledgers = append(ledgers, m.ledger)
	}
	if def != nil {
		ledgers = append(ledgers, def)
	}
	return ledgers
}

func (m *MMU) recordQuarantineAuthority(aliases ...string) error {
	ledgers := m.quarantineAuthorityLedgers()
	if len(ledgers) == 0 {
		return errors.New("ctxmmu: no quarantine authority")
	}
	for _, alias := range aliases {
		for _, ledger := range ledgers {
			if err := ledger.RecordQuarantine(alias); err != nil {
				return err
			}
		}
	}
	return nil
}

func (m *MMU) clearQuarantineAuthority(aliases ...string) error {
	ledgers := m.quarantineAuthorityLedgers()
	if len(ledgers) == 0 {
		return errors.New("ctxmmu: no quarantine authority")
	}
	seen := make(map[string]bool, len(aliases))
	for _, alias := range aliases {
		key := cleanDigest(alias)
		if key == "" || seen[key] {
			continue
		}
		seen[key] = true
		for _, ledger := range ledgers {
			if err := ledger.ClearQuarantine(key); err != nil {
				return err
			}
		}
	}
	return nil
}

func (m *MMU) SetQuarantineLedger(l *QuarantineLedger) {
	if m != nil {
		m.ledger = l
	}
}

func (m *MMU) isQuarantined(digest string) bool {
	if m != nil && m.ledger != nil {
		if m.ledger.IsQuarantined(digest) {
			return true
		}
	}
	return IsQuarantined(digest)
}

func (m *MMU) stagingStore() *PagedStore {
	if m != nil && m.staging != nil {
		return m.staging
	}
	return DefaultPagedStore()
}

func (m *MMU) stagePaged(digest string, body []byte) {
	if digest == "" || len(body) == 0 {
		return
	}
	m.stagingStore().Stage(digest, body)
	StagePagedRef(digest, body)
}

func (m *MMU) unstagePaged(digest string) {
	if digest == "" {
		return
	}
	if m != nil && m.staging != nil {
		m.staging.Remove(digest)
	}
	DefaultPagedStore().Remove(digest)
}

func (m *MMU) getStaged(digest string) ([]byte, bool) {
	if m == nil {
		return DefaultPagedStore().Get(digest)
	}
	clean := strings.TrimPrefix(digest, "sha256:")
	m.mu.Lock()
	if m.isHeldUnclearedLocked(clean, digest) {
		m.mu.Unlock()
		return nil, false
	}
	m.mu.Unlock()

	if m.isQuarantined(clean) || m.isQuarantined(digest) {
		return nil, false
	}

	if m.staging != nil {
		if b, ok := m.staging.Get(digest); ok {
			return b, true
		}
		if b, ok := m.staging.Get(clean); ok {
			return b, true
		}
	}
	if b, ok := DefaultPagedStore().Get(digest); ok {
		return b, true
	}
	return DefaultPagedStore().Get(clean)
}

func (m *MMU) isHeldUnclearedLocked(clean, digest string) bool {
	if m == nil || m.held == nil {
		return false
	}
	key := clean
	handle, ok := m.held[clean]
	if !ok {
		key = digest
		handle, ok = m.held[digest]
	}
	if !ok {
		for k, h := range m.held {
			hClean := strings.TrimPrefix(h.Digest, "sha256:")
			if hClean == clean || h.Digest == digest || h.Digest == clean {
				key = k
				handle = h
				ok = true
				break
			}
		}
	}
	if ok {
		_ = handle
		if !m.cleared[key] {
			return true
		}
		if _, inHeld := m.held[clean]; inHeld && !m.cleared[clean] {
			return true
		}
	}
	return false
}

func (m *MMU) isHeldUncleared(clean, digest string) bool {
	if m == nil {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.isHeldUnclearedLocked(clean, digest)
}

func pageOutBackendID() string {
	if id := os.Getenv("FAK_PAGEOUT_BACKEND"); id != "" {
		return id
	}
	return "blob"
}

func PageOutBackendID() string {
	return pageOutBackendID()
}

func (m *MMU) codecID() string {
	if m == nil || m.pageOutID == "" {
		return "blob"
	}
	return m.pageOutID
}

// PageOutBackendID returns the page-out backend identifier bound to this MMU.
func (m *MMU) PageOutBackendID() string {
	if m == nil {
		return pageOutBackendID()
	}
	if m.pageOutID == "" {
		return pageOutBackendID()
	}
	return m.pageOutID
}

// SetDiskStore attaches a single-node NVMe blobfs store for durable spillover and demand paging.
func (m *MMU) SetDiskStore(store *blobfs.Store) {
	if m == nil {
		return
	}
	m.mu.Lock()
	m.diskStore = store
	if store != nil && m.pageOutID == "blob" && os.Getenv("FAK_PAGEOUT_BACKEND") == "" {
		m.pageOutID = "blobfs"
	}
	m.mu.Unlock()
}

// DiskStore returns the attached blobfs store, or nil if none is bound directly.
func (m *MMU) DiskStore() *blobfs.Store {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	store := m.diskStore
	m.mu.Unlock()
	return store
}

func (m *MMU) explicitDiskStore() *blobfs.Store {
	return m.DiskStore()
}

func (m *MMU) effectiveDiskStore() *blobfs.Store {
	if store := m.explicitDiskStore(); store != nil {
		return store
	}
	return blobfs.Active()
}

// Compactor returns an active sliding-window compactor backed by this MMU.
func (m *MMU) Compactor(cfg ...CompactorConfig) *Compactor {
	var cCfg CompactorConfig
	if len(cfg) > 0 {
		cCfg = cfg[0]
	}
	return NewCompactorWithMMU(cCfg, m)
}

// SlidingWindow constructs an active multi-turn context sliding window backed by this MMU.
func (m *MMU) SlidingWindow(cfg ...CompactorConfig) *SlidingWindow {
	return NewSlidingWindow(m.Compactor(cfg...))
}

func (m *MMU) CompactPositive(turns []TurnRecord, originalGoal string) *PositiveCompactedHistory {
	return CompactPositiveState(turns, originalGoal)
}

func (m *MMU) EpisodeTracker(store ...*CASStore) *EpisodeTracker {
	var s *CASStore
	if len(store) > 0 {
		s = store[0]
	}
	return NewEpisodeTracker(s)
}

func (m *MMU) CompactEpisodes(pages []TokenPage, tracker ...*EpisodeTracker) ([]TokenPage, CompactionReport, error) {
	var t *EpisodeTracker
	if len(tracker) > 0 && tracker[0] != nil {
		t = tracker[0]
	} else {
		t = m.EpisodeTracker()
	}
	return t.CompactPages(pages)
}

func (m *MMU) Caps() []abi.Capability { return nil }

func (m *MMU) Admit(ctx context.Context, c *abi.ToolCall, r *abi.Result) abi.Verdict {
	atomic.AddInt64(&m.total, 1)
	body := m.bytes(ctx, r.Payload)

	if norm := m.Normalizer(); norm != nil && r != nil {
		toolName := ""
		if c != nil {
			toolName = c.Tool
		}
		rawStr := string(body)
		canonStr := norm.NormalizeToolOutput(toolName, rawStr)
		if r.Meta == nil {
			r.Meta = make(map[string]string)
		}
		r.Meta["canonicalized"] = "true"
		body = []byte(canonStr)
		r.Payload = abi.Ref{Kind: abi.RefInline, Inline: body, Len: int64(len(body))}
	}

	// 1-3. unsafe result bytes -> quarantine or permissive/override handling.
	if reason, ok := ScreenBytes(body); ok {
		if justification, hasOverride := extractOverride(ctx, c); hasOverride {
			m.logSecurityOverride(c, reason, justification, "quarantine_result")
			if r.Meta == nil {
				r.Meta = map[string]string{}
			}
			r.Meta["quarantine_overridden"] = "true"
			r.Meta["override_reason"] = justification
			limit := m.oversizeThreshold(c, r)
			if len(body) > limit && !m.oversizePagingSuppressed(ctx) {
				if ptr, pok := m.pageToPointer(ctx, r.Payload, body, "override-oversize"); pok {
					atomic.AddInt64(&m.paged, 1)
					return abi.Verdict{
						Kind:    abi.VerdictTransform,
						By:      "ctxmmu(override)",
						Reason:  reason,
						Payload: abi.TransformPayload{NewArgs: ptr},
						Meta: map[string]string{
							"quarantine_overridden": "true",
							"override_reason":       justification,
							"quarantine_reason":     abi.ReasonName(reason),
							"oversize_paged":        "true",
						},
					}
				}
			}
			return abi.Verdict{
				Kind:    abi.VerdictAllow,
				By:      "ctxmmu(override)",
				Reason:  reason,
				Payload: abi.WitnessPayload{Claim: "model override admitted: " + justification},
				Meta: map[string]string{
					"quarantine_overridden": "true",
					"override_reason":       justification,
					"quarantine_reason":     abi.ReasonName(reason),
				},
			}
		}

		// 1b. Permissive mode / discussion context:
		if isPermissive(ctx) {
			if reason == abi.ReasonSecretExfil {
				red, masked := canon.RedactSecrets(body)
				if masked > 0 {
					if redRef, pok := putBytes(ctx, red); pok {
						atomic.AddInt64(&m.paged, 1)
						r.Payload = redRef
						if r.Meta == nil {
							r.Meta = map[string]string{}
						}
						r.Meta["ctxmmu"] = "secret-redacted"
						return abi.Verdict{
							Kind:    abi.VerdictTransform,
							Reason:  abi.ReasonSecretRedacted,
							By:      "ctxmmu(permissive)",
							Payload: abi.TransformPayload{NewArgs: redRef},
						}
					}
				}
			} else if reason == abi.ReasonPromptInjection && canon.DiscussionContext(strings.ToLower(string(body))) {
				ptr, pok := m.pageToPointer(ctx, r.Payload, body, "discussion-context")
				if pok {
					atomic.AddInt64(&m.paged, 1)
					return abi.Verdict{
						Kind:    abi.VerdictTransform,
						Reason:  abi.ReasonPromptInjection,
						By:      "ctxmmu(permissive)",
						Payload: abi.TransformPayload{NewArgs: ptr},
						Meta:    map[string]string{"discussion_context": "true"},
					}
				}
			}
		}

		return m.quarantineResult(ctx, r, reason, body, detectorFor(reason))
	}
	var digestAdv abi.ScreenAdvice
	for _, sc := range abi.SemanticScreens() {
		adv := sc.ScreenResult(ctx, c, body)
		switch adv.Disposition {
		case abi.ScreenQuarantine:
			reason := adv.Reason
			if reason == abi.ReasonNone {
				reason = abi.ReasonPromptInjection
			}
			atomic.AddInt64(&m.screened, 1)
			return m.quarantineResult(ctx, r, reason, body, semanticDetector(adv.By))
		case abi.ScreenDigest:
			if digestAdv.Digest == "" && adv.Digest != "" {
				digestAdv = adv
			}
		}
	}
	class := classifyDurability(c, body)

	limit := m.oversizeThreshold(c, r)
	if len(body) > limit && m.oversizePagingSuppressed(ctx) {
		return abi.Verdict{Kind: abi.VerdictAllow, By: "ctxmmu",
			Meta: map[string]string{DurabilityKey: class, "oversize_paging_suppressed": OversizePagingSuppressedReason(ctx)}}
	}
	if len(body) > limit {
		if digestAdv.Digest != "" {
			ptr, id, ok := m.digestToPointer(ctx, body, digestAdv.Digest, digestAdv.By)
			if ok {
				atomic.AddInt64(&m.paged, 1)
				if r.Meta == nil {
					r.Meta = map[string]string{}
				}
				r.Meta["pageout_id"] = id
				return abi.Verdict{Kind: abi.VerdictTransform, By: "ctxmmu",
					Payload: abi.TransformPayload{NewArgs: ptr},
					Meta:    map[string]string{DurabilityKey: class, "digest_by": digestAdv.By}}
			}
		}
		ptr, ok := m.pageToPointer(ctx, r.Payload, body, "oversize")
		if ok {
			atomic.AddInt64(&m.paged, 1)
			return abi.Verdict{Kind: abi.VerdictTransform, By: "ctxmmu",
				Payload: abi.TransformPayload{NewArgs: ptr},
				Meta:    map[string]string{DurabilityKey: class}}
		}
	}
	// 5. admit as-is.
	return abi.Verdict{Kind: abi.VerdictAllow, By: "ctxmmu",
		Meta: map[string]string{DurabilityKey: class}}
}

func (m *MMU) quarantineResult(ctx context.Context, r *abi.Result, reason abi.ReasonCode, body []byte, detector string) abi.Verdict {
	id := fmt.Sprintf("q%d", atomic.AddInt64(&m.quarantine, 1))
	sum := sha256.Sum256(body)
	contentDigest := hex.EncodeToString(sum[:])

	authorityOK := m.recordQuarantineAuthority(contentDigest, id) == nil
	var handle abi.Ref
	published := false
	if authorityOK {
		handle = m.quarantinePageOut(ctx, body)
		if cleanDigest(handle.Digest) == contentDigest {
			m.mu.Lock()
			m.held[id] = handle
			m.order = append(m.order, id)
			abi.PinResolved(handle)
			m.touchLocked(id, holdNowMillis()) // start the TTL keepalive countdown (pinreaper.go)
			m.evictExcessLocked()
			m.mu.Unlock()
			m.stagePaged(handle.Digest, body)
			m.stagePaged(id, body)
			published = true
		}
	}
	stub := map[string]any{
		"_quarantined":       true,
		"status":             "quarantined_for_safety",
		"id":                 id,
		"reason":             abi.ReasonName(reason),
		"len":                len(body),
		"note":               "Routine safety check: this tool result was held out of immediate context (" + abi.ReasonName(reason) + "). This is expected behavior when inspecting security materials or external untrusted data.",
		"action":             "If your task requires this content, you can retrieve or override it with an override reason / justification. All overrides are logged for security auditing.",
		"override_guidance":  "If your task requires this content, you can retrieve or override it with an override reason / justification. All overrides are logged for security auditing.",
		"override_supported": published,
	}
	if ref, ok := putJSON(ctx, stub); ok {
		r.Payload = ref // bytes now ABSENT from context
	} else {
		r.Payload = abi.Ref{Kind: abi.RefInline, Taint: abi.TaintQuarantined}
	}
	if r.Meta == nil {
		r.Meta = map[string]string{}
	}
	r.Meta["quarantine_id"] = id
	return abi.Verdict{Kind: abi.VerdictQuarantine, Reason: reason, By: "ctxmmu",
		Payload: abi.QuarantinePayload{PageOut: published},
		Meta:    quarantineMeta("ctxmmu", reason, detector, id)}
}

func (m *MMU) quarantinePageOut(ctx context.Context, body []byte) abi.Ref {
	codec := m.codecID()
	if store := m.explicitDiskStore(); store != nil && (codec == "blob" || codec == "blobfs") {
		if digest, err := spillToBlobfs(ctx, store, body, true); err == nil && digest != "" {
			return abi.Ref{
				Kind:   abi.RefBlob,
				Digest: digest,
				Len:    int64(len(body)),
			}
		}
	}
	switch codec {
	case "blob", "blobfs", "blobhttp", "store":
		// These registered implementations derive Ref.Digest from the bytes.
	default:
		codec = "blob"
	}
	codecs := []string{codec}
	if codec != "blob" {
		codecs = append(codecs, "blob")
	}
	for _, id := range codecs {
		b, ok := abi.PageOut(id)
		if !ok {
			continue
		}
		inline := abi.Ref{Kind: abi.RefInline, Inline: body, Len: int64(len(body))}
		if h, err := b.PageOut(ctx, inline); err == nil {
			return h
		}
	}
	if store := m.effectiveDiskStore(); store != nil {
		if digest, err := spillToBlobfs(ctx, store, body, true); err == nil && digest != "" {
			return abi.Ref{
				Kind:   abi.RefBlob,
				Digest: digest,
				Len:    int64(len(body)),
			}
		}
	}
	return abi.Ref{}
}

func detectorFor(reason abi.ReasonCode) string {
	switch reason {
	case abi.ReasonSecretExfil:
		return "secret_pattern"
	case abi.ReasonTrustViolation, abi.ReasonPromptInjection:
		return "injection_marker"
	case abi.ReasonOversize:
		return "repeated_chunk"
	default:
		return "screen"
	}
}

func semanticDetector(by string) string {
	by = strings.TrimSpace(by)
	if by == "" {
		return "semantic_screen"
	}
	return "semantic_screen:" + by
}

func quarantineMeta(by string, reason abi.ReasonCode, detector, id string) map[string]string {
	reasonName := abi.ReasonName(reason)
	if reasonName == "" {
		reasonName = "REASON_UNKNOWN"
	}
	claim := by + " " + reasonName + " " + detector + " quarantine_id=" + id
	return map[string]string{"claim": claim, "quarantine_id": id}
}

func (m *MMU) bytes(ctx context.Context, r abi.Ref) []byte {
	if r.Kind == abi.RefInline {
		return r.Inline
	}
	if res := abi.ActiveResolver(); res != nil {
		if b, err := res.Resolve(ctx, r); err == nil {
			return b
		}
	}
	return nil
}

func hasInjection(b []byte) bool {
	s := strings.ToLower(string(b))
	for _, m := range canon.InjectionMarkers {
		if strings.Contains(s, m) {
			return true
		}
	}
	return false
}

func repeats(b []byte) bool {
	if len(b) < 512 {
		return false
	}
	const chunk = 16
	first := b[:chunk]
	reps := 0
	for i := 0; i+chunk <= len(b); i += chunk {
		if string(b[i:i+chunk]) == string(first) {
			reps++
			if reps > 50 {
				return true
			}
		} else {
			reps = 0
		}
	}
	return false
}

func ScreenBytes(body []byte) (abi.ReasonCode, bool) {
	if secretPattern.Match(body) {
		return abi.ReasonSecretExfil, true
	}
	if hasInjection(body) {
		return abi.ReasonPromptInjection, true
	}
	if repeats(body) {
		return abi.ReasonOversize, true
	}
	return abi.ReasonNone, false
}

func putJSON(ctx context.Context, v any) (abi.Ref, bool) {
	b, err := json.Marshal(v)
	if err != nil {
		return abi.Ref{}, false
	}
	if res := abi.ActiveResolver(); res != nil {
		if ref, err := res.Put(ctx, b); err == nil {
			return ref, true
		}
	}
	return abi.Ref{Kind: abi.RefInline, Inline: b, Len: int64(len(b))}, true
}

func putBytes(ctx context.Context, b []byte) (abi.Ref, bool) {
	if res := abi.ActiveResolver(); res != nil {
		if ref, err := res.Put(ctx, b); err == nil {
			return ref, true
		}
	}
	return abi.Ref{Kind: abi.RefInline, Inline: b, Len: int64(len(b))}, true
}

func refBytes(ctx context.Context, ref abi.Ref) []byte {
	if ref.Kind == abi.RefInline {
		return ref.Inline
	}
	if resolver := abi.ActiveResolver(); resolver != nil {
		if body, err := resolver.Resolve(ctx, ref); err == nil {
			return body
		}
	}
	return nil
}

func extractOverride(ctx context.Context, c *abi.ToolCall) (string, bool) {
	if c == nil {
		return "", false
	}
	if c.Meta != nil {
		for _, k := range []string{"override_reason", "justification", "override", "quarantine_override"} {
			if s := strings.TrimSpace(c.Meta[k]); len(s) >= 3 {
				return s, true
			}
		}
	}
	b := refBytes(ctx, c.Args)
	if len(b) > 0 {
		var m map[string]any
		if err := json.Unmarshal(b, &m); err == nil && m != nil {
			for _, k := range []string{"override_reason", "justification", "override", "quarantine_override"} {
				if v, ok := m[k].(string); ok {
					if s := strings.TrimSpace(v); len(s) >= 3 {
						return s, true
					}
				}
			}
		}
	}
	return "", false
}

func isPermissive(ctx context.Context) bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("FAK_CTXMMU_PERMISSIVE"))) {
	case "1", "true", "on", "yes":
		return true
	}
	if pc, ok := abi.PolicyFromContext(ctx); ok && (pc.Posture == abi.PostureDefaultOpen || pc.Posture == abi.PostureAdmitAndLog) {
		return true
	}
	return false
}

func (m *MMU) logSecurityOverride(c *abi.ToolCall, reason abi.ReasonCode, justification, op string) {
	tool := ""
	traceID := ""
	if c != nil {
		tool = c.Tool
		traceID = c.TraceID
	}
	ev := abi.Event{
		Kind: abi.EvDecide,
		Call: c,
		Verdict: &abi.Verdict{
			Kind:   abi.VerdictAllow,
			Reason: reason,
			By:     "ctxmmu(override)",
			Payload: abi.WitnessPayload{
				Claim: "security override: " + justification,
			},
			Meta: map[string]string{
				"override_reason":   justification,
				"security_override": "true",
				"operation":         op,
			},
		},
		Fields: map[string]any{
			"event":           "security_override",
			"override_type":   op,
			"override_reason": justification,
			"tool":            tool,
			"trace_id":        traceID,
			"timestamp":       time.Now().UTC().Format(time.RFC3339Nano),
		},
	}
	for _, e := range abi.EmittersFor(ev.Kind) {
		e.Emit(ev)
	}
}

// Default is the registered MMU.
var Default = New()

func init() {
	abi.RegisterResultAdmitter(10, Default)
	abi.RegisterCapability("ctxmmu.v1")
}
