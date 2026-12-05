package gateway

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compactcohere"
)

func inboundProtectedPrefixDigest(raw []byte) string {
	if len(raw) == 0 {
		return ""
	}
	marker := []byte("cache_control")
	idx := bytes.Index(raw, marker)
	if idx < 0 {
		return ""
	}
	end := idx + len(marker)
	if close := bytes.IndexByte(raw[end:], '}'); close >= 0 {
		end = end + close + 1
	}
	sum := sha256.Sum256(raw[:end])
	return hex.EncodeToString(sum[:])
}

func fakBailReasonFor(reason string) string {
	if reason == agent.CompactReasonNone || reason == agent.CompactReasonUnderBudget {
		return ""
	}
	return reason
}

type harnessCoherenceMetrics struct {
	ttl                    time.Duration
	residentCeiling        int64
	ceilingStreakToYield   int
	nonHoldRewritesToReset int

	mu     sync.Mutex
	coords map[string]*coordEntry // trace -> per-session coordinator + last-turn wall clock

	// observedTurns is the denominator: served passthrough turns folded into a coordinator.
	observedTurns      uint64
	events             map[compactcohere.PrefixEvent]uint64
	harnessRewrites    uint64
	quarantineAtRisk   uint64
	burstsObserved     uint64
	prefixGuardTurns   uint64
	prefixGuardStable  uint64
	prefixGuardMutated uint64
	prefixGuardUnknown uint64
	overCeilingTurns   uint64
	rewriteNoDrops     uint64
	recommendResets    uint64
	resetsFired        uint64
	lastResident       int64
	posture            compactcohere.Posture
}

type coordEntry struct {
	coord       *compactcohere.Coordinator
	lastTurn    time.Time
	turns       uint64 // served passthrough turns folded into this trace so far
	heldPeak    int64
	guardDigest string
}

const maxCoherenceSessions = 8192

func (h *harnessCoherenceMetrics) evictColdestCoordLocked() {
	var victim string
	var best time.Time
	for id, e := range h.coords {
		if victim == "" || e.lastTurn.Before(best) || (e.lastTurn.Equal(best) && id < victim) {
			victim, best = id, e.lastTurn
		}
	}
	delete(h.coords, victim)
}

func (h *harnessCoherenceMetrics) coordEntryLocked(trace string, fresh func() *coordEntry) *coordEntry {
	entry := h.coords[trace]
	if entry == nil {
		if len(h.coords) >= maxCoherenceSessions {
			h.evictColdestCoordLocked()
		}
		entry = fresh()
		h.coords[trace] = entry
	}
	return entry
}

func newHarnessCoherenceMetrics(ttl time.Duration) *harnessCoherenceMetrics {
	if ttl <= 0 {
		ttl = compactcohere.DefaultProviderCacheTTL
	}
	return &harnessCoherenceMetrics{
		ttl:                    ttl,
		residentCeiling:        resolveCtxYieldCeiling(os.Getenv("FAK_CTX_YIELD_CEILING")),
		ceilingStreakToYield:   compactcohere.DefaultCeilingStreakToYield,
		nonHoldRewritesToReset: compactcohere.DefaultNonHoldRewritesToReset,
		coords:                 map[string]*coordEntry{},
		events:                 map[compactcohere.PrefixEvent]uint64{},
		posture:                compactcohere.PostureBlock,
	}
}

func resolveCtxYieldCeiling(raw string) int64 {
	v, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || v <= 0 {
		return compactcohere.DefaultResidentCeiling
	}
	return v
}

func (h *harnessCoherenceMetrics) observe(trace string, now time.Time, digest string, fakFired bool, fakBail string, fakWorldBreak, sealed bool, cacheRead, cacheCreate, inputTokens int64) compactcohere.Decision {
	if h == nil {
		return compactcohere.Decision{}
	}
	h.mu.Lock()
	defer h.mu.Unlock()

	entry := h.coordEntryLocked(trace, func() *coordEntry {
		return &coordEntry{coord: compactcohere.NewConfig(compactcohere.Config{
			TTL:                    h.ttl,
			ResidentCeiling:        h.residentCeiling,
			CeilingStreakToYield:   h.ceilingStreakToYield,
			NonHoldRewritesToReset: h.nonHoldRewritesToReset,
		})}
	})
	var idle time.Duration
	if !entry.lastTurn.IsZero() {
		idle = now.Sub(entry.lastTurn)
	}
	entry.lastTurn = now
	entry.turns++

	obs := compactcohere.TurnObservation{
		InboundPrefixDigest: digest,
		FakCompactFired:     fakFired,
		FakBailReason:       fakBail,
		FakWorldBreak:       fakWorldBreak,
		SealedSpanPresent:   sealed,
		CacheReadTokens:     cacheRead,
		CacheCreationTokens: cacheCreate,
		InputTokens:         inputTokens,
		IdleSinceLastTurn:   idle,
	}
	d := entry.coord.Observe(obs)

	h.observedTurns++
	h.events[d.Event]++
	if d.Event == compactcohere.EventHarnessRewrite {
		h.harnessRewrites++
	}
	if d.QuarantineAtRisk {
		h.quarantineAtRisk++
	}
	if d.BurstObserved {
		h.burstsObserved++
	}
	if d.OverCeiling {
		h.overCeilingTurns++
	}
	if d.RewriteNoDrop {
		h.rewriteNoDrops++
	}
	if d.Action == compactcohere.ActionRecommendReset {
		h.recommendResets++
	}
	h.lastResident = d.ResidentTokens
	if d.ResidentTokens > entry.heldPeak {
		entry.heldPeak = d.ResidentTokens
	}
	h.posture = d.HarnessPosture
	return d
}

func (h *harnessCoherenceMetrics) observePrefixGuard(trace, digest string) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.prefixGuardTurns++
	if digest == "" {
		h.prefixGuardUnknown++
		return
	}
	entry := h.coordEntryLocked(trace, func() *coordEntry { return &coordEntry{} })
	switch entry.guardDigest {
	case "":
		// First anchored turn primes the baseline; the prefix is trivially self-consistent.
		entry.guardDigest = digest
		h.prefixGuardStable++
	case digest:
		h.prefixGuardStable++
	default:
		entry.guardDigest = digest
		h.prefixGuardMutated++
	}
}

func (m *gatewayMetrics) observePrefixGuard(trace, digest string) {
	if m == nil || m.harnessCoherence == nil {
		return
	}
	m.harnessCoherence.observePrefixGuard(trace, digest)
}

func (h *harnessCoherenceMetrics) recordCoherenceResetFired() {
	if h == nil {
		return
	}
	h.mu.Lock()
	h.resetsFired++
	h.mu.Unlock()
}

func (h *harnessCoherenceMetrics) idleExceeds(trace string, now time.Time, ttl1h bool) bool {
	if h == nil || trace == "" {
		return false
	}
	threshold := h.ttl
	if ttl1h {
		threshold = time.Hour
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	entry := h.coords[trace]
	if entry == nil || entry.lastTurn.IsZero() {
		return false
	}
	return now.Sub(entry.lastTurn) > threshold
}

func (m *gatewayMetrics) coldMessageSpanCache(trace string, now time.Time, ttl1h bool) bool {
	if m == nil || m.harnessCoherence == nil {
		return false
	}
	return m.harnessCoherence.idleExceeds(trace, now, ttl1h)
}

func (h *harnessCoherenceMetrics) servedTurns(trace string) uint64 {
	return coordField(h, trace, func(e *coordEntry) uint64 { return e.turns })
}

func coordField[T any](h *harnessCoherenceMetrics, trace string, pick func(*coordEntry) T) T {
	var zero T
	if h == nil || trace == "" {
		return zero
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	entry := h.coords[trace]
	if entry == nil {
		return zero
	}
	return pick(entry)
}

func (m *gatewayMetrics) servedTurnCount(trace string) uint64 {
	if m == nil || m.harnessCoherence == nil {
		return 0
	}
	return m.harnessCoherence.servedTurns(trace)
}

func (h *harnessCoherenceMetrics) heldResidentPeak(trace string) int64 {
	return coordField(h, trace, func(e *coordEntry) int64 { return e.heldPeak })
}

// heldResidentPeakTokens is the gatewayMetrics-level, nil-safe accessor for heldResidentPeak.
func (m *gatewayMetrics) heldResidentPeakTokens(trace string) int64 {
	if m == nil || m.harnessCoherence == nil {
		return 0
	}
	return m.harnessCoherence.heldResidentPeak(trace)
}

type harnessCoherenceInputs struct {
	inboundPrefixDigest string
	fakBail             string
}

func (m *gatewayMetrics) observeHarnessCoherence(trace string, now time.Time, digest string, fakFired bool, fakBail string, fakWorldBreak, sealed bool, cacheRead, cacheCreate, inputTokens int64) compactcohere.Decision {
	if m == nil || m.harnessCoherence == nil {
		return compactcohere.Decision{}
	}
	return m.harnessCoherence.observe(trace, now, digest, fakFired, fakBail, fakWorldBreak, sealed, cacheRead, cacheCreate, inputTokens)
}

func (m *gatewayMetrics) recordCoherenceResetFired() {
	if m == nil || m.harnessCoherence == nil {
		return
	}
	m.harnessCoherence.recordCoherenceResetFired()
}

func (s *Server) observeHarnessCoherenceAndArm(trace string, now time.Time, digest string, fakFired bool, fakBail string, fakWorldBreak, sealed bool, cacheRead, cacheCreate, inputTokens int64) compactcohere.Decision {
	d := s.metrics.observeHarnessCoherence(trace, now, digest, fakFired, fakBail, fakWorldBreak, sealed, cacheRead, cacheCreate, inputTokens)
	if s.prefixGuard {
		s.metrics.observePrefixGuard(trace, digest)
	}
	if d.EscalateReset && s.resetOnBudget != nil {
		s.armCoherenceReset(trace)
	}
	return d
}

func (m *gatewayMetrics) harnessCoherenceSummary() HarnessCoherenceSummary {
	if m == nil || m.harnessCoherence == nil {
		return HarnessCoherenceSummary{Posture: string(compactcohere.PostureBlock)}
	}
	return m.harnessCoherence.summary()
}

type harnessCoherenceSnapshot struct {
	observedTurns    uint64
	events           map[compactcohere.PrefixEvent]uint64
	harnessRewrites  uint64
	quarantineAtRisk uint64
	burstsObserved   uint64
	overCeilingTurns uint64
	rewriteNoDrops   uint64
	recommendResets  uint64
	resetsFired      uint64
	lastResident     int64
	posture          compactcohere.Posture

	prefixGuardTurns   uint64
	prefixGuardStable  uint64
	prefixGuardMutated uint64
	prefixGuardUnknown uint64
}

func (h *harnessCoherenceMetrics) snapshot() harnessCoherenceSnapshot {
	out := harnessCoherenceSnapshot{
		events:  map[compactcohere.PrefixEvent]uint64{},
		posture: compactcohere.PostureBlock,
	}
	if h == nil {
		return out
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	out.observedTurns = h.observedTurns
	for k, v := range h.events {
		out.events[k] = v
	}
	out.harnessRewrites = h.harnessRewrites
	out.quarantineAtRisk = h.quarantineAtRisk
	out.burstsObserved = h.burstsObserved
	out.overCeilingTurns = h.overCeilingTurns
	out.rewriteNoDrops = h.rewriteNoDrops
	out.recommendResets = h.recommendResets
	out.resetsFired = h.resetsFired
	out.lastResident = h.lastResident
	out.posture = h.posture
	out.prefixGuardTurns = h.prefixGuardTurns
	out.prefixGuardStable = h.prefixGuardStable
	out.prefixGuardMutated = h.prefixGuardMutated
	out.prefixGuardUnknown = h.prefixGuardUnknown
	return out
}

var allEvents = []compactcohere.PrefixEvent{
	compactcohere.EventStable,
	compactcohere.EventFakCut,
	compactcohere.EventFakWorldBreak,
	compactcohere.EventHarnessRewrite,
	compactcohere.EventColdTTL,
}

func (h *harnessCoherenceMetrics) writeHarnessCoherenceMetrics(b *strings.Builder) {
	snap := h.snapshot()

	writeCounter(b, "fak_harness_coherence_turns_total",
		"WITNESSED (fak authored): served Anthropic passthrough turns folded into the harness-coherence coordinator. The denominator for the event family below.", int64(snap.observedTurns))

	writeHelpType(b, "fak_harness_coherence_events_total",
		"WITNESSED (fak authored): served turns by attributed prefix event (stable|fak_cut|fak_world_break|harness_rewrite|cold_ttl). harness_rewrite is the harness acting as a cache-DESTROYING second compactor (the inbound protected-prefix digest changed in a way fak never causes); cold_ttl is the provider cache going cold on an unchanged prefix. Attributed from CONTENT-FREE facts only (a prefix digest delta, fak's own compaction outcome, the provider's relayed cache counters, the idle gap).", "counter")
	for _, ev := range allEvents { // stable order; emit at 0 so the panel exists pre-first-turn
		fmt.Fprintf(b, "fak_harness_coherence_events_total{event=%q} %d\n", string(ev), snap.events[ev])
	}

	writeCounter(b, "fak_harness_coherence_harness_rewrites_total",
		"WITNESSED (fak authored): turns on which the HARNESS rewrote its own history (auto-compaction / /compact) — the inbound protected-prefix digest changed, which fak never causes (it forwards the prefix verbatim). Each bursts the provider cache (a cache_creation event), the opposite of what fak's cache-preserving compaction just worked to avoid.", int64(snap.harnessRewrites))

	writeCounter(b, "fak_harness_coherence_quarantine_at_risk_total",
		"WITNESSED (fak authored): harness-rewrite turns where a fak-sealed (quarantined) span preceded the rewrite — the poisoned span may have been folded into the harness summary, surviving the kernel's quarantine. The trust hole this policy exists to make observable (fak controls the wire, not the harness transcript).", int64(snap.quarantineAtRisk))

	writeCounter(b, "fak_harness_coherence_bursts_total",
		"WITNESSED (fak authored): turns that (will) cost a provider cache_creation burst — a harness rewrite or a cold-TTL rebuild. Lets an operator read the provider-cache cost of the two managers colliding.", int64(snap.burstsObserved))

	writeCounter(b, "fak_harness_coherence_over_ceiling_total",
		"WITNESSED (fak authored): served turns whose RESIDENT window (input + cache_creation + cache_read) exceeded the resident-token ceiling (FAK_CTX_YIELD_CEILING, default ~160k). A sustained streak yields the net back to the harness — fak is not bounding the window (#3158).", int64(snap.overCeilingTurns))

	writeCounter(b, "fak_harness_coherence_rewrite_no_drop_total",
		"WITNESSED (fak authored): harness rewrites judged NON-HOLDING — after the rewrite the resident window climbed back over the ceiling before the next rewrite, so the summary did not durably bound the window. The previously-invisible 'the compaction bailed' event (#3159).", int64(snap.rewriteNoDrops))

	writeCounter(b, "fak_harness_coherence_recommend_reset_total",
		"WITNESSED (fak authored): turns recommending a hard RESET — a cold-TTL rebuild (#774) or the non-holding-rewrite escalation (#3159). A recommendation surface; whether a reset is ACTUATED is reset_fired_total below.", int64(snap.recommendResets))

	writeCounter(b, "fak_harness_coherence_reset_fired_total",
		"WITNESSED (fak authored): coherence resets ACTUATED through the ResetOnBudget seam after the non-holding-rewrite escalation (#3159). Stays 0 when the host wired no resetter — actuation reuses the host's opt-in callback.", int64(snap.resetsFired))

	writeHelpType(b, "fak_harness_coherence_resident_tokens",
		"OBSERVED (relayed verbatim): the most recent served turn's RESIDENT window size (input + cache_creation + cache_read). A gauge an operator watches approach the ceiling; the size signal the yield and non-holding-rewrite policy (#3158/#3159) turn on.", "gauge")
	fmt.Fprintf(b, "fak_harness_coherence_resident_tokens %d\n", snap.lastResident)

	writeCounter(b, "fak_prefix_guard_turns_total",
		"WITNESSED (fak authored): served passthrough turns folded into the prefix-determinism guard (#2182, the runtime form of #1602/#1604) while the lever was armed (--prefix-guard on the gateway Config, or the FAK_ABLATE_PREFIX_GUARD=1 ablation arm). 0 means the guard is off. The denominator for the verdict counters below.", int64(snap.prefixGuardTurns))

	writeHelpType(b, "fak_prefix_guard_verdicts_total",
		"WITNESSED (fak authored): armed turns by prefix-determinism verdict — stable (the inbound protected-prefix digest matched the trace's last-accepted baseline), mutated (it diverged: the cacheable prefix burst, so provider-cache economics should NOT be relied on for this span), unknown (no cache_control anchor ⇒ no protected prefix to compare). Content-free: only the digest is compared, never prompt bytes.", "counter")
	fmt.Fprintf(b, "fak_prefix_guard_verdicts_total{verdict=%q} %d\n", "stable", snap.prefixGuardStable)
	fmt.Fprintf(b, "fak_prefix_guard_verdicts_total{verdict=%q} %d\n", "mutated", snap.prefixGuardMutated)
	fmt.Fprintf(b, "fak_prefix_guard_verdicts_total{verdict=%q} %d\n", "unknown", snap.prefixGuardUnknown)

	writeHelpType(b, "fak_harness_coherence_posture",
		"The CURRENT standing PreCompact posture the actuator (#1133, rung C) enforces when `fak guard` installs the Claude Code hook: 1 = block (exit 2 — suppress the harness's auto-compaction while fak's cache-preserving compaction is coping; the default), 0 = allow (exit 0 — fak's compaction has bailed for a sustained streak, so the harness is the only context net left).", "gauge")
	fmt.Fprintf(b, "fak_harness_coherence_posture %d\n", postureGauge(snap.posture))
}

func postureGauge(p compactcohere.Posture) int {
	if p == compactcohere.PostureBlock {
		return 1
	}
	return 0
}

type HarnessCoherenceSummary struct {
	ObservedTurns    uint64            `json:"observed_turns"`
	Events           map[string]uint64 `json:"events,omitempty"`
	HarnessRewrites  uint64            `json:"harness_rewrites"`
	QuarantineAtRisk uint64            `json:"quarantine_at_risk"`
	BurstsObserved   uint64            `json:"bursts_observed"`
	OverCeiling      uint64            `json:"over_ceiling"`
	RewriteNoDrop    uint64            `json:"rewrite_no_drop"`
	RecommendResets  uint64            `json:"recommend_resets"`
	ResetsFired      uint64            `json:"resets_fired"`
	ResidentTokens   int64             `json:"resident_tokens"`
	Posture          string            `json:"posture"`
}

func (h *harnessCoherenceMetrics) summary() HarnessCoherenceSummary {
	snap := h.snapshot()
	sum := HarnessCoherenceSummary{
		ObservedTurns:    snap.observedTurns,
		HarnessRewrites:  snap.harnessRewrites,
		QuarantineAtRisk: snap.quarantineAtRisk,
		BurstsObserved:   snap.burstsObserved,
		OverCeiling:      snap.overCeilingTurns,
		RewriteNoDrop:    snap.rewriteNoDrops,
		RecommendResets:  snap.recommendResets,
		ResetsFired:      snap.resetsFired,
		ResidentTokens:   snap.lastResident,
		Posture:          string(snap.posture),
	}
	if snap.observedTurns > 0 {
		ev := make(map[string]uint64, len(snap.events))
		keys := make([]string, 0, len(snap.events))
		for k := range snap.events {
			keys = append(keys, string(k))
		}
		sort.Strings(keys)
		for _, k := range keys {
			if v := snap.events[compactcohere.PrefixEvent(k)]; v > 0 {
				ev[k] = v
			}
		}
		if len(ev) > 0 {
			sum.Events = ev
		}
	}
	return sum
}
