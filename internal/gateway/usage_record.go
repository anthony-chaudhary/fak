package gateway

import (
	"encoding/json"
	"net/http"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/vcachegov"
)

const UsageRecordEventName = "gateway_usage_record"

// usageAlignmentSchema is the versioned contract of the query endpoint.
const usageAlignmentSchema = "fak.gateway.usage-alignment.v1"

const CacheAlignedThreshold = 0.80

const usageRecordCap = 1024

// usageAlignmentDefaultN is the default "last N" the query endpoint reports.
const usageAlignmentDefaultN = 50

// Join agreement classes for the per-request native-warm-state reconciliation.
const (
	usageJoinAligned     = "aligned"
	usageJoinMisaligned  = "misaligned"
	usageJoinWarmUnknown = "warm_unknown"
)

type UsageRecord struct {
	Ordinal uint64 `json:"request_ordinal"`
	Family  string `json:"family"`
	// Wire names the served surface (anthropic_messages, openai_chat_completions, …).
	Wire   string `json:"wire"`
	Stream bool   `json:"stream"`
	Effort string `json:"effort,omitempty"`

	// InputTokens is the provider's own prompt/input counter, verbatim.
	InputTokens int64 `json:"input_tokens"`
	// OutputTokens is the provider's completion counter, verbatim.
	OutputTokens    int64 `json:"output_tokens"`
	ReasoningTokens int64 `json:"reasoning_tokens"`
	// CachedTokens is the provider-normalized prompt-cache hit (OBSERVED).
	CachedTokens     int64 `json:"cached_tokens"`
	CacheWriteTokens int64 `json:"cache_write_tokens"`

	CacheRatio float64 `json:"cache_ratio"`
	// CacheAligned reports CacheRatio >= CacheAlignedThreshold at emission.
	CacheAligned bool `json:"cache_aligned"`

	UnixMillis int64 `json:"unix_millis"`
}

type usageJoinView struct {
	// Class is the agreement verdict: aligned, misaligned, or warm_unknown.
	Class                   string            `json:"class"`
	NativeWarmExpected      bool              `json:"native_warm_expected"`
	ProviderServedFromCache bool              `json:"provider_served_from_cache"`
	NativeGovernorDecision  string            `json:"native_governor_decision,omitempty"`
	Provenance              map[string]string `json:"provenance"`
}

// usageRecordView is one query-response row: the stable record plus its join.
type usageRecordView struct {
	UsageRecord
	Join usageJoinView `json:"join"`
}

// usageAlignmentSummary aggregates the queried window.
type usageAlignmentSummary struct {
	Count             int     `json:"count"`
	CacheAligned      int     `json:"cache_aligned"`
	CacheAlignedRatio float64 `json:"cache_aligned_ratio"`
	JoinAligned       int     `json:"join_aligned"`
	JoinMisaligned    int     `json:"join_misaligned"`
	JoinWarmUnknown   int     `json:"join_warm_unknown"`
}

// usageAlignmentWindow describes the queried slice of the retained window.
type usageAlignmentWindow struct {
	Requests    int  `json:"requests"`
	Capped      bool `json:"capped"`
	RetainedCap int  `json:"retained_cap"`
}

// usageAlignmentReport is the /v1/fak/usage/cache-alignment response.
type usageAlignmentReport struct {
	Schema           string                `json:"schema"`
	AlignedThreshold float64               `json:"aligned_threshold"`
	Window           usageAlignmentWindow  `json:"window"`
	Summary          usageAlignmentSummary `json:"summary"`
	Records          []usageRecordView     `json:"records"`
}

func (m *gatewayMetrics) recordUsageTurn(traceID, wire string, stream bool, usage agent.Usage, unixMillis int64) (UsageRecord, bool) {
	if m == nil {
		return UsageRecord{}, false
	}
	family := strings.TrimSpace(traceID)
	if family == "" {
		family = "unknown"
	}
	cached := int64(clampNonNeg(usage.CachedPromptTokens()))
	uncached := int64(clampNonNeg(usage.UncachedPromptTokens()))
	rec := UsageRecord{
		Family:           family,
		Wire:             wire,
		Stream:           stream,
		InputTokens:      int64(clampNonNeg(usage.PromptTokens)),
		OutputTokens:     int64(clampNonNeg(usage.CompletionTokens)),
		ReasoningTokens:  int64(clampNonNeg(usageReasoningTokens(usage))),
		CachedTokens:     cached,
		CacheWriteTokens: int64(clampNonNeg(usage.CacheCreationInputTokens)),
		UnixMillis:       unixMillis,
	}
	rec.CacheRatio = usageCacheRatio(cached, uncached)
	rec.CacheAligned = rec.CacheRatio >= CacheAlignedThreshold

	m.usageMu.Lock()
	if m.usageOrdinals == nil {
		m.usageOrdinals = map[string]uint64{}
	}
	m.usageOrdinals[family]++
	rec.Ordinal = m.usageOrdinals[family]
	m.usageRecords = append(m.usageRecords, rec)
	if len(m.usageRecords) > usageRecordCap {
		trimmed := make([]UsageRecord, usageRecordCap)
		copy(trimmed, m.usageRecords[len(m.usageRecords)-usageRecordCap:])
		m.usageRecords = trimmed
		m.usageRecordsDropped = true
	}
	m.usageMu.Unlock()
	return rec, true
}

func (m *gatewayMetrics) usageRecordsSnapshot() ([]UsageRecord, bool) {
	if m == nil {
		return nil, false
	}
	m.usageMu.Lock()
	defer m.usageMu.Unlock()
	out := make([]UsageRecord, len(m.usageRecords))
	copy(out, m.usageRecords)
	return out, m.usageRecordsDropped
}

func usageReasoningTokens(usage agent.Usage) int {
	if usage.CompletionTokensDetails == nil {
		return 0
	}
	return usage.CompletionTokensDetails.ReasoningTokens
}

func usageCacheRatio(cached, uncached int64) float64 {
	denom := cached + uncached
	if denom <= 0 {
		return 0
	}
	return float64(cached) / float64(denom)
}

func (r UsageRecord) logEvent() map[string]any {
	b, err := json.Marshal(r)
	if err != nil {
		return nil
	}
	ev := map[string]any{}
	if err := json.Unmarshal(b, &ev); err != nil {
		return nil
	}
	ev["event"] = UsageRecordEventName
	return ev
}

func (s *Server) emitUsageRecordEvent(traceID string, rec UsageRecord) {
	if s == nil || s.logf == nil {
		return
	}
	ev := rec.logEvent()
	if ev == nil {
		return
	}
	if trace := strings.TrimSpace(traceID); trace != "" {
		ev["trace_id"] = trace
		if owner, ok := s.traceOwnerOf(trace); ok && owner != "" {
			ev["principal"] = owner
		}
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	s.logf("%s", b)
}

func (s *Server) handleFakUsageCacheAlignment(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	writeJSON(w, http.StatusOK, s.usageAlignmentReport(usageAlignmentNFromRequest(r)))
}

func usageAlignmentNFromRequest(r *http.Request) int {
	n := usageAlignmentDefaultN
	if r != nil {
		if parsed, err := strconv.Atoi(strings.TrimSpace(r.URL.Query().Get("n"))); err == nil && parsed > 0 {
			n = parsed
		}
	}
	if n > usageRecordCap {
		n = usageRecordCap
	}
	return n
}

func (s *Server) usageAlignmentReport(n int) usageAlignmentReport {
	rep := usageAlignmentReport{
		Schema:           usageAlignmentSchema,
		AlignedThreshold: CacheAlignedThreshold,
		Window:           usageAlignmentWindow{RetainedCap: usageRecordCap},
	}
	if s == nil || s.metrics == nil {
		return rep
	}
	records, capped := s.metrics.usageRecordsSnapshot()
	rep.Window.Capped = capped
	if len(records) > n {
		records = records[len(records)-n:]
	}
	rep.Window.Requests = len(records)
	latestPosture := s.metrics.usageNativeWarmReceipts()
	familyActive := s.metrics.usageFamiliesWithCacheActivity()
	for _, rec := range records {
		view := usageRecordView{UsageRecord: rec}
		dec := latestPosture[rec.Family]
		if !familyActive[rec.Family] || dec == nil {
			view.Join = usageJoinView{
				Class:                   usageJoinWarmUnknown,
				ProviderServedFromCache: rec.CachedTokens > 0,
				Provenance:              usageJoinProvenance(),
			}
			if dec != nil {
				view.Join.NativeGovernorDecision = dec.Decision
			}
		} else {
			view.Join = usageJoinFor(rec, dec)
		}
		switch view.Join.Class {
		case usageJoinAligned:
			rep.Summary.JoinAligned++
		case usageJoinMisaligned:
			rep.Summary.JoinMisaligned++
		default:
			rep.Summary.JoinWarmUnknown++
		}
		if rec.CacheAligned {
			rep.Summary.CacheAligned++
		}
		rep.Records = append(rep.Records, view)
	}
	rep.Summary.Count = len(records)
	if rep.Summary.Count > 0 {
		rep.Summary.CacheAlignedRatio = float64(rep.Summary.CacheAligned) / float64(rep.Summary.Count)
	}
	return rep
}

func usageJoinProvenance() map[string]string {
	return map[string]string{
		"provider_cache":    "OBSERVED",
		"native_warm_state": "DECISION",
	}
}

func usageJoinFor(rec UsageRecord, dec *vcacheGovernorDecisionRecord) usageJoinView {
	view := usageJoinView{
		Class:                   usageAlignmentClass(rec, dec),
		ProviderServedFromCache: rec.CachedTokens > 0,
		NativeGovernorDecision:  dec.Decision,
		Provenance:              usageJoinProvenance(),
	}
	switch vcachegov.GovernorDecision(dec.Decision) {
	case vcachegov.DecisionRideNatural, vcachegov.DecisionHeartbeatPin:
		view.NativeWarmExpected = true
	}
	return view
}

func usageAlignmentClass(rec UsageRecord, dec *vcacheGovernorDecisionRecord) string {
	if dec == nil {
		return usageJoinWarmUnknown
	}
	served := rec.CachedTokens > 0
	switch vcachegov.GovernorDecision(dec.Decision) {
	case vcachegov.DecisionRideNatural, vcachegov.DecisionHeartbeatPin:
		if served {
			return usageJoinAligned
		}
		return usageJoinMisaligned
	case vcachegov.DecisionNoCache, vcachegov.DecisionExplicitCache:
		if !served && rec.CacheWriteTokens == 0 {
			return usageJoinAligned
		}
		return usageJoinMisaligned
	default:
		// Lapse posture (lazy_rebuild / evict): the prefix was meant to go cold.
		if !served {
			return usageJoinAligned
		}
		return usageJoinMisaligned
	}
}

func (m *gatewayMetrics) usageNativeWarmReceipts() map[string]*vcacheGovernorDecisionRecord {
	if m == nil || m.vcacheGovernor == nil {
		return nil
	}
	records := m.vcacheGovernorDecisionRecords()
	latest := make(map[string]*vcacheGovernorDecisionRecord, len(records))
	for i := range records {
		latest[records[i].Family] = &records[i]
	}
	return latest
}

func (m *gatewayMetrics) usageFamiliesWithCacheActivity() map[string]bool {
	turns, _ := m.vcacheTurnsSnapshot()
	active := make(map[string]bool, len(turns))
	for _, t := range turns {
		if t.CacheRead > 0 || t.CacheCreation > 0 {
			active[t.Family] = true
		}
	}
	return active
}
