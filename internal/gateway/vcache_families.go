package gateway

import (
	"strings"

	"github.com/anthony-chaudhary/fak/internal/vcachegov"
	"github.com/anthony-chaudhary/fak/internal/vcacheobserve"
)

const vcacheTurnCap = 4096

func (m *gatewayMetrics) observeVCacheTurn(family string, unixMillis int64, input, read, create int) {
	m.observeVCacheTurnWithPreparation(family, unixMillis, input, read, create, nil)
}

func (m *gatewayMetrics) observeVCacheTurnWithPreparation(family string, unixMillis int64, input, read, create int, preparation *vcacheobserve.PromptPreparation) {
	if m == nil {
		return
	}
	family = strings.TrimSpace(family)
	if family == "" {
		family = "unknown"
	}
	turn := vcacheobserve.Turn{
		PromptPreparation: preparation,
		Family:            family,
		UnixMillis:        unixMillis,
		InputTokens:       int64(clampNonNeg(input)),
		CacheRead:         int64(clampNonNeg(read)),
		CacheCreation:     int64(clampNonNeg(create)),
	}
	m.vcacheMu.Lock()
	m.vcacheTurns = append(m.vcacheTurns, turn)
	if len(m.vcacheTurns) > vcacheTurnCap {
		trimmed := make([]vcacheobserve.Turn, vcacheTurnCap)
		copy(trimmed, m.vcacheTurns[len(m.vcacheTurns)-vcacheTurnCap:])
		m.vcacheTurns = trimmed
		m.vcacheTurnsDropped = true
	}
	snap := make([]vcacheobserve.Turn, len(m.vcacheTurns))
	copy(snap, m.vcacheTurns)
	m.vcacheMu.Unlock()
	m.observeVCacheGovernorDecision(turn.Family, turn.UnixMillis, snap)
	m.observeVCacheWarmthDemotion(turn.Family, turn.UnixMillis, snap)
}

func (m *gatewayMetrics) vcacheTurnsSnapshot() ([]vcacheobserve.Turn, bool) {
	if m == nil {
		return nil, false
	}
	m.vcacheMu.Lock()
	out := make([]vcacheobserve.Turn, len(m.vcacheTurns))
	copy(out, m.vcacheTurns)
	capped := m.vcacheTurnsDropped
	m.vcacheMu.Unlock()
	if len(out) == 0 {
		return m.contextOnlyVCacheTurn(), capped
	}
	m.attachVCacheContextEvidence(out)
	return out, capped
}

func (m *gatewayMetrics) attachVCacheContextEvidence(turns []vcacheobserve.Turn) {
	if m == nil || len(turns) == 0 {
		return
	}
	events, shed, dropped, ok := vcacheContextEvidence(m.compactionSnapshotData(), m.ctxViewRewriteSnapshotData())
	if !ok {
		return
	}
	turns[0].ContextEvents = events
	turns[0].ContextShedTokens = shed
	turns[0].ContextDroppedTurns = dropped
}

func (m *gatewayMetrics) contextOnlyVCacheTurn() []vcacheobserve.Turn {
	if m == nil {
		return nil
	}
	events, shed, dropped, ok := vcacheContextEvidence(m.compactionSnapshotData(), m.ctxViewRewriteSnapshotData())
	if !ok {
		return nil
	}
	return []vcacheobserve.Turn{{
		Family:              "context",
		ContextEvents:       events,
		ContextShedTokens:   shed,
		ContextDroppedTurns: dropped,
	}}
}

func vcacheContextEvidence(compact compactionSnapshot, ctxView ctxViewRewriteSnapshot) (events, shed, dropped int64, ok bool) {
	if compactEvents, compactShed, compactDropped, compactOK := vcacheContextEvidenceFromCompaction(compact); compactOK {
		events = saturatingInt64Add(events, compactEvents)
		shed = saturatingInt64Add(shed, compactShed)
		dropped = saturatingInt64Add(dropped, compactDropped)
		ok = true
	}
	if ctxView.events > 0 || ctxView.shed > 0 || ctxView.dropped > 0 {
		events = saturatingInt64Add(events, uint64ToInt64(ctxView.events))
		shed = saturatingInt64Add(shed, uint64ToInt64(ctxView.shed))
		dropped = saturatingInt64Add(dropped, uint64ToInt64(ctxView.dropped))
		ok = true
	}
	return events, shed, dropped, ok
}

func vcacheContextEvidenceFromCompaction(compact compactionSnapshot) (events, shed, dropped int64, ok bool) {
	fired := compact.attempts["fired"]
	if fired == 0 && compact.shed > 0 {
		fired = 1
	}
	if fired == 0 && compact.shed == 0 && compact.dropped == 0 {
		return 0, 0, 0, false
	}
	return uint64ToInt64(fired), uint64ToInt64(compact.shed), uint64ToInt64(compact.dropped), true
}

func attachVCacheContextEconomics(turns []vcacheobserve.Turn, compactHistoryBudget int) {
	if len(turns) == 0 || compactHistoryBudget <= 0 {
		return
	}
	for i := range turns {
		events := turns[i].ContextEvents
		shed := turns[i].ContextShedTokens
		if events <= 0 || shed <= 0 {
			continue
		}
		if turns[i].ContextBaselineTokens > 0 || turns[i].ContextCostTokens > 0 {
			return
		}
		cost := saturatingInt64Mul(int64(compactHistoryBudget), events)
		turns[i].ContextCostTokens = cost
		turns[i].ContextBaselineTokens = saturatingInt64Add(cost, shed)
		return
	}
}

func uint64ToInt64(n uint64) int64 {
	const maxInt64 = uint64(^uint64(0) >> 1)
	if n > maxInt64 {
		return int64(maxInt64)
	}
	return int64(n)
}

func saturatingInt64Mul(a, b int64) int64 {
	if a <= 0 || b <= 0 {
		return 0
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	if a > maxInt64/b {
		return maxInt64
	}
	return a * b
}

func saturatingInt64Add(a, b int64) int64 {
	if a < 0 {
		a = 0
	}
	if b < 0 {
		b = 0
	}
	const maxInt64 = int64(^uint64(0) >> 1)
	if a > maxInt64-b {
		return maxInt64
	}
	return a + b
}

func clampNonNeg(n int) int {
	if n < 0 {
		return 0
	}
	return n
}

func vcacheWindowHasCacheActivity(turns []vcacheobserve.Turn) bool {
	for _, t := range turns {
		if t.CacheRead > 0 || t.CacheCreation > 0 {
			return true
		}
	}
	return false
}

var vcacheGovernorDecisionOrder = []vcachegov.GovernorDecision{
	vcachegov.DecisionRideNatural,
	vcachegov.DecisionHeartbeatPin,
	vcachegov.DecisionLazyRebuild,
	vcachegov.DecisionEvict,
	vcachegov.DecisionNoCache,
	vcachegov.DecisionExplicitCache,
}

func vcacheGovernorDecisionCounts(turns []vcacheobserve.Turn) map[vcachegov.GovernorDecision]int {
	if len(turns) == 0 || !vcacheWindowHasCacheActivity(turns) {
		return nil
	}
	rep := vcacheobserve.Observe(turns, vcacheobserve.DefaultMultipliers())
	if len(rep.Families) == 0 {
		return nil
	}
	counts := make(map[vcachegov.GovernorDecision]int, len(vcacheGovernorDecisionOrder))
	for _, d := range vcacheGovernorDecisionOrder {
		counts[d] = 0
	}
	for _, fam := range rep.Families {
		counts[fam.GovernorDecision]++
	}
	return counts
}

type debugVCacheFamiliesVars struct {
	PromptPreparation *vcacheobserve.PreparationTotals `json:"prompt_preparation,omitempty"`
	TurnsObserved     int                              `json:"turns_observed"`    // OBSERVED: turns in the rolling window
	FamilyCount       int                              `json:"family_count"`      // distinct prefix families seen
	WindowCapped      bool                             `json:"window_capped"`     // true once drop-oldest trimmed the window
	SavedTokenEquiv   float64                          `json:"saved_token_equiv"` // NET OBSERVED-derived, over the window
	Status            string                           `json:"status"`            // DECISION: PROVEN/REFUTED over the window
	Concentration     debugVCacheConcentration         `json:"concentration"`     // DECISION: measured Zipf + flat/defeated gate
	GradeMeasured     string                           `json:"grade_measured"`    // DECISION: scored with the account's measured skew
	GradeSynthetic    string                           `json:"grade_synthetic"`   // DECISION: scored with the scorecard's synthetic defaults
	Families          []debugVCacheFamilyVars          `json:"families"`
	Provenance        map[string]string                `json:"provenance"` // value-class -> OBSERVED|DECISION
}

// debugVCacheFamilyVars is one prefix family's live observe slice.
type debugVCacheFamilyVars struct {
	Key               string  `json:"key"`
	Turns             int     `json:"turns"`
	HitRate           float64 `json:"hit_rate"`             // OBSERVED
	SavedTokenEquiv   float64 `json:"saved_token_equiv"`    // NET OBSERVED-derived
	Status            string  `json:"status"`               // DECISION: PROVEN/REFUTED
	GovernorDecision  string  `json:"governor_decision"`    // DECISION: the M5 steady-state verdict
	ArrivalRatePerSec float64 `json:"arrival_rate_per_sec"` // OBSERVED
	WarmthTrueWarm    int     `json:"warmth_true_warm"`     // DECISION: belief vs observed read
	WarmthFalseWarm   int     `json:"warmth_false_warm"`    // DECISION: the lethal believed-warm-but-cold miss
	WarmthTrueCold    int     `json:"warmth_true_cold"`     // DECISION
	WarmthFalseCold   int     `json:"warmth_false_cold"`    // DECISION: a warming chance the belief missed
}

type debugVCacheConcentration struct {
	ZipfS          float64 `json:"zipf_s"`
	Measured       bool    `json:"measured"`
	Defeated       bool    `json:"defeated"`
	Recommendation string  `json:"recommendation,omitempty"`
}

func vcacheFamiliesVars(turns []vcacheobserve.Turn, windowCapped bool) *debugVCacheFamiliesVars {
	if len(turns) == 0 {
		return nil
	}
	if !vcacheWindowHasCacheActivity(turns) {
		return nil // a no-cache workload emits no per-family block (no phantom)
	}

	rep := vcacheobserve.Observe(turns, vcacheobserve.DefaultMultipliers())
	out := &debugVCacheFamiliesVars{
		TurnsObserved:     rep.Turns,
		PromptPreparation: rep.PromptPreparation,
		FamilyCount:       rep.FamilyCount,
		WindowCapped:      windowCapped,
		SavedTokenEquiv:   rep.Aggregate.SavedTokenEquiv,
		Status:            string(rep.Aggregate.Status),
		Concentration: debugVCacheConcentration{
			ZipfS:          rep.Concentration.ZipfS,
			Measured:       rep.Concentration.Measured,
			Defeated:       rep.Concentration.Defeated,
			Recommendation: rep.Concentration.Recommendation,
		},
		GradeMeasured:  rep.GradeMeasured,
		GradeSynthetic: rep.GradeSynthetic,
		Provenance: map[string]string{
			"hit_rate":             string(vcacheobserve.Observed),
			"arrival_rate_per_sec": string(vcacheobserve.Observed),
			"saved_token_equiv":    string(vcacheobserve.Observed),
			"governor_decision":    string(vcacheobserve.Decision),
			"warmth":               string(vcacheobserve.Decision),
			"concentration":        string(vcacheobserve.Decision),
			"grade":                string(vcacheobserve.Decision),
			"status":               string(vcacheobserve.Decision),
		},
	}
	for _, fam := range rep.Families {
		out.Families = append(out.Families, debugVCacheFamilyVars{
			Key:               fam.Key,
			Turns:             fam.Turns,
			HitRate:           fam.HitRate,
			SavedTokenEquiv:   fam.Economics.SavedTokenEquiv,
			Status:            string(fam.Economics.Status),
			GovernorDecision:  string(fam.GovernorDecision),
			ArrivalRatePerSec: fam.ArrivalRatePerSec,
			WarmthTrueWarm:    fam.Prediction.TrueWarm,
			WarmthFalseWarm:   fam.Prediction.FalseWarm,
			WarmthTrueCold:    fam.Prediction.TrueCold,
			WarmthFalseCold:   fam.Prediction.FalseCold,
		})
	}
	return out
}
