package gateway

import (
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/negframe"
	"github.com/anthony-chaudhary/fak/internal/sessionsteer"
)

const maxCtxValueSessions = 8192

const ctxValueWindow = 8

type StepClass string

const (
	// StepClassAny — wide headroom: a large, multi-file step fits in the window.
	StepClassAny        StepClass = "any"
	StepClassBounded    StepClass = "bounded"
	StepClassCheckpoint StepClass = "checkpoint"
	StepClassRebuild    StepClass = "rebuild"
	StepClassUnknown    StepClass = "unknown"
)

const (
	ctxStepCheckpointPercent  = compactionNudgeNearPercent // 80
	ctxStepBoundedPercent     = 50
	ctxStepCheckpointTurns    = 4.0
	ctxStepBoundedTurns       = 12.0
	ctxRebuildWindowTurns     = 2
	ctxCadenceCheckpointShare = 0.8
	ctxCadenceBoundedShare    = 0.5
)

type sessionCtxValue struct {
	turns              int  // every served turn (all wires), not just compacted ones
	contextEvents      int  // turns where fak's own compaction/planned-view transform fired
	turnsSinceEvent    int  // turns since the last context event; == turns when none yet
	lastTurnEvent      bool // the most recent turn was a context event
	ttl1hActive        bool // the 1h prompt-cache TTL-upgrade rung fired for this session
	ttl1hMessagePrefix bool // that rung upgraded at least one message-prefix breakpoint

	consecutiveEvents int
	noticedClass      StepClass

	ring  [ctxValueWindow]int
	count int
	next  int

	lastResident int
	peakResident int

	totalOutput        int64 // cumulative completion tokens (the session's reply volume)
	totalResidentTurns int64 // cumulative resident tokens across turns (prefill volume)

	footprint *ctxFootprintBytes
}

// push records one turn's resident-token count into the growth ring.
func (v *sessionCtxValue) push(resident int) {
	if v.count < ctxValueWindow {
		v.count++
	}
	v.ring[v.next] = resident
	v.next = (v.next + 1) % ctxValueWindow
}

// resetRing starts a fresh window era (called when a context event fires).
func (v *sessionCtxValue) resetRing() {
	v.count = 0
	v.next = 0
}

func (v *sessionCtxValue) growthPerTurn() float64 {
	if v.count < 2 {
		return 0
	}
	oldest := v.ring[(v.next-v.count+2*ctxValueWindow)%ctxValueWindow]
	newest := v.ring[(v.next-1+ctxValueWindow)%ctxValueWindow]
	if newest <= oldest {
		return 0
	}
	return float64(newest-oldest) / float64(v.count-1)
}

type ctxValueState struct {
	Turns           int
	ContextEvents   int
	TurnsSinceEvent int
	LastTurnEvent   bool
	Resident        int
	Budget          int
	GrowthPerTurn   float64 // <= 0 means unknown
}

func (st ctxValueState) estTurnsToEvent() float64 {
	if st.Budget <= 0 || st.GrowthPerTurn <= 0 {
		return 0
	}
	headroom := st.Budget - st.Resident
	if headroom <= 0 {
		return 0
	}
	return float64(headroom) / st.GrowthPerTurn
}

// CtxValueTokens is the token LEVEL: how full the window is and how fast it grows.
type CtxValueTokens struct {
	ResidentTokens     int               `json:"resident_tokens"`
	PeakResidentTokens int               `json:"peak_resident_tokens"`
	BudgetTokens       int               `json:"budget_tokens"` // 0 = no resident budget configured
	Headroom           *CtxValueHeadroom `json:"headroom,omitempty"`
	GrowthPerTurn      float64           `json:"growth_tokens_per_turn"` // 0 = no usable slope yet
	Provenance         string            `json:"provenance"`             // OBSERVED (provider-relayed counters)
}

type CtxValueHeadroom struct {
	Tokens int     `json:"tokens"` // budget - resident; negative = past the cut line
	Pct    float64 `json:"pct"`    // share of the budget still free (may be negative)
}

// CtxValueTurns is the reply-loop LEVEL: turn counts and the context-event cadence.
type CtxValueTurns struct {
	TurnsObserved          int     `json:"turns_observed"`
	ContextEvents          int     `json:"context_events"`
	TurnsSinceContextEvent int     `json:"turns_since_context_event"`
	AvgTurnsBetweenEvents  float64 `json:"avg_turns_between_events,omitempty"` // 0 = no event yet
	EstTurnsToContextEvent float64 `json:"est_turns_to_context_event,omitempty"`
	EstProvenance          string  `json:"est_provenance,omitempty"` // FORECAST when the estimate is set
	Provenance             string  `json:"provenance"`               // WITNESSED (fak counted its own turns/events)
}

// CtxValueSession is the whole-arc LEVEL: cumulative volumes and a closed phase.
type CtxValueSession struct {
	TotalOutputTokens       int64  `json:"total_output_tokens"`
	TotalResidentTokenTurns int64  `json:"total_resident_token_turns"`
	Phase                   string `json:"phase"`      // fresh | building | cruising | crowding | post_event
	Provenance              string `json:"provenance"` // WITNESSED
}

type CtxStepAdvice struct {
	StepClass  StepClass `json:"step_class"`
	Affordance string    `json:"affordance"`
	Basis      string    `json:"basis"` // token_headroom | event_cadence | context_event | none
	Reason     string    `json:"reason"`
	Provenance string    `json:"provenance"` // DECISION
}

const (
	cacheTTLWindow5mMs int64 = 5 * 60 * 1000
	cacheTTLWindow1hMs int64 = 60 * 60 * 1000
)

type CtxValueWakeup struct {
	TTLTier                   string `json:"ttl_tier"`                     // "5m" | "1h" — which cache window applies
	WindowMs                  int64  `json:"window_ms"`                    // the cache TTL window length in ms
	WindowProvenance          string `json:"window_provenance"`            // OBSERVED (provider-owned TTL)
	WakeupByMs                int64  `json:"wakeup_by_ms"`                 // latest next-turn offset from the last served turn (ms) that stays in-window
	PastWindowReprefillTokens int    `json:"past_window_reprefill_tokens"` // resident prompt re-prefilled uncached if the next turn lands past the window
	HorizonProvenance         string `json:"horizon_provenance"`           // WITNESSED (fak upgrade decision + arithmetic)
}

func ctxWakeupHorizon(ttl1h bool, resident int) CtxValueWakeup {
	tier, window := "5m", cacheTTLWindow5mMs
	if ttl1h {
		tier, window = "1h", cacheTTLWindow1hMs
	}
	return CtxValueWakeup{
		TTLTier:                   tier,
		WindowMs:                  window,
		WindowProvenance:          "OBSERVED",
		WakeupByMs:                window,
		PastWindowReprefillTokens: maxNonNeg(resident),
		HorizonProvenance:         "WITNESSED",
	}
}

// CtxValueReport is one session's multi-level managed-context report.
type CtxValueReport struct {
	Schema     string             `json:"schema"`
	TraceID    string             `json:"trace_id"`
	Tokens     CtxValueTokens     `json:"tokens"`
	Turns      CtxValueTurns      `json:"turns"`
	Session    CtxValueSession    `json:"session"`
	StepAdvice CtxStepAdvice      `json:"step_advice"`
	Wakeup     CtxValueWakeup     `json:"wakeup"`
	Footprint  *CtxValueFootprint `json:"footprint,omitempty"`
	Expense    CtxExpense         `json:"expense"`
}

// CtxValueSnapshot is the multi-session HTTP body: every tracked session's report.
type CtxValueSnapshot struct {
	Schema       string           `json:"schema"`
	BudgetTokens int              `json:"budget_tokens"`
	Sessions     []CtxValueReport `json:"sessions"`
}

const ctxValueSchema = "fak-ctxvalue-report/1"

type ContextValueRequest struct {
	TraceID string `json:"trace_id"`
}

func adviseCtxStep(st ctxValueState) CtxStepAdvice {
	a := CtxStepAdvice{Provenance: "DECISION"}
	switch {
	case st.Turns == 0:
		a.StepClass, a.Basis = StepClassUnknown, "none"
		a.Reason = "no served turns observed for this session yet"
	case st.LastTurnEvent || (st.ContextEvents > 0 && st.TurnsSinceEvent < ctxRebuildWindowTurns):
		a.StepClass, a.Basis = StepClassRebuild, "context_event"
		a.Reason = fmt.Sprintf("context event %d turn(s) ago rewrote the window; re-anchor from durable state before a wide step", st.TurnsSinceEvent)
	case st.Budget > 0 && st.Resident > 0:
		a.Basis = "token_headroom"
		usedPct := float64(st.Resident) * 100 / float64(st.Budget)
		est := st.estTurnsToEvent()
		switch {
		case st.Resident*100 >= st.Budget*ctxStepCheckpointPercent || (est > 0 && est < ctxStepCheckpointTurns):
			a.StepClass = StepClassCheckpoint
		case st.Resident*100 >= st.Budget*ctxStepBoundedPercent || (est > 0 && est < ctxStepBoundedTurns):
			a.StepClass = StepClassBounded
		default:
			a.StepClass = StepClassAny
		}
		a.Reason = fmt.Sprintf("resident %s of %s budget (%.0f%% used)",
			HumanTokenEquiv(float64(st.Resident)), HumanTokenEquiv(float64(st.Budget)), usedPct)
		if est > 0 {
			a.Reason += fmt.Sprintf(", est %.1f turn(s) to the next context event", est)
		}
	case st.ContextEvents > 0:
		a.Basis = "event_cadence"
		avg := float64(st.Turns) / float64(st.ContextEvents)
		share := float64(st.TurnsSinceEvent) / avg
		switch {
		case share >= ctxCadenceCheckpointShare:
			a.StepClass = StepClassCheckpoint
		case share >= ctxCadenceBoundedShare:
			a.StepClass = StepClassBounded
		default:
			a.StepClass = StepClassAny
		}
		a.Reason = fmt.Sprintf("no token budget configured; %d turn(s) since the last context event vs a %.1f-turn average cycle", st.TurnsSinceEvent, avg)
	default:
		a.StepClass, a.Basis = StepClassUnknown, "none"
		a.Reason = "no resident budget configured and no context event observed; the window edge is not visible from the guard"
	}
	headroom := int64(0)
	if st.Budget > st.Resident {
		headroom = int64(st.Budget - st.Resident)
	}
	a.Affordance = negframe.Reframe(sessionsteer.StepAdviceAffordance(string(a.StepClass), headroom))
	return a
}

// ctxPhase folds the same state into the closed session-level phase.
func ctxPhase(st ctxValueState) string {
	switch {
	case st.Turns == 0:
		return "fresh"
	case st.LastTurnEvent || (st.ContextEvents > 0 && st.TurnsSinceEvent < ctxRebuildWindowTurns):
		return "post_event"
	case st.Budget > 0 && st.Resident*100 >= st.Budget*ctxStepCheckpointPercent:
		return "crowding"
	case st.Budget > 0 && st.Resident*100 >= st.Budget*ctxStepBoundedPercent:
		return "cruising"
	case st.Turns < 3:
		return "fresh"
	default:
		return "building"
	}
}

func (s *Server) observeCtxValue(trace string, uncachedPrompt, cacheRead, cacheCreation, completion int, compacted bool) {
	if s == nil || strings.TrimSpace(trace) == "" {
		return
	}
	resident := maxNonNeg(uncachedPrompt) + maxNonNeg(cacheRead) + maxNonNeg(cacheCreation)
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	v := s.ctxValueForLocked(trace)
	if v == nil {
		return
	}
	v.turns++
	if compacted {
		v.contextEvents++
		v.turnsSinceEvent = 0
		v.lastTurnEvent = true
		v.resetRing() // the growth slope never spans a window rewrite
		v.consecutiveEvents++
		if v.consecutiveEvents == ctxThrashConsecutiveRefills {
			s.metrics.recordCompactionThrash()
		}
	} else {
		v.turnsSinceEvent++
		v.lastTurnEvent = false
		v.consecutiveEvents = 0
	}
	v.push(resident)
	v.lastResident = resident
	if resident > v.peakResident {
		v.peakResident = resident
	}
	v.totalOutput += int64(maxNonNeg(completion))
	v.totalResidentTurns += int64(resident)
	advice := adviseCtxStep(ctxValueState{Turns: v.turns, ContextEvents: v.contextEvents, TurnsSinceEvent: v.turnsSinceEvent, LastTurnEvent: v.lastTurnEvent, Resident: v.lastResident, Budget: s.compactHistoryBudget, GrowthPerTurn: v.growthPerTurn()})
	checkpoint := s.autoCheckpoint
	if checkpoint != nil && (advice.StepClass == StepClassCheckpoint || advice.StepClass == StepClassRebuild) {
		go checkpoint(trace, "compaction")
	}
}

func (s *Server) ctxValueForLocked(trace string) *sessionCtxValue {
	if trace == "" {
		return nil
	}
	if s.ctxValue == nil {
		s.ctxValue = make(map[string]*sessionCtxValue)
	}
	if v, ok := s.ctxValue[trace]; ok {
		return v
	}
	if len(s.ctxValue) >= maxCtxValueSessions {
		s.ctxValue = make(map[string]*sessionCtxValue) // generational reset
	}
	v := &sessionCtxValue{}
	s.ctxValue[trace] = v
	return v
}

func (s *Server) noteCtxValueTTL1h(trace string) { s.noteCtxValueTTL1hScope(trace, false) }

func (s *Server) noteCtxValueTTL1hScope(trace string, messagePrefix bool) {
	if s == nil || strings.TrimSpace(trace) == "" {
		return
	}
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	if v := s.ctxValueForLocked(trace); v != nil {
		v.ttl1hActive = true
		v.ttl1hMessagePrefix = v.ttl1hMessagePrefix || messagePrefix
	}
}

func (s *Server) ttl1hActiveFor(trace string) bool {
	return s.ttl1hStateFor(trace, func(v *sessionCtxValue) bool { return v.ttl1hActive })
}

func (s *Server) ttl1hMessagePrefixFor(trace string) bool {
	return s.ttl1hStateFor(trace, func(v *sessionCtxValue) bool { return v.ttl1hMessagePrefix })
}

func (s *Server) ttl1hStateFor(trace string, selectState func(*sessionCtxValue) bool) bool {
	if s == nil || strings.TrimSpace(trace) == "" {
		return false
	}
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	if v, ok := s.ctxValue[trace]; ok {
		return selectState(v)
	}
	return false
}

// ctxValueStateLocked folds the accumulator into the pure policy input.
func (s *Server) ctxValueStateLocked(v *sessionCtxValue) ctxValueState {
	return ctxValueState{
		Turns:           v.turns,
		ContextEvents:   v.contextEvents,
		TurnsSinceEvent: v.turnsSinceEvent,
		LastTurnEvent:   v.lastTurnEvent,
		Resident:        v.lastResident,
		Budget:          s.compactHistoryBudget,
		GrowthPerTurn:   v.growthPerTurn(),
	}
}

func (s *Server) ctxValueReportLocked(trace string, v *sessionCtxValue) CtxValueReport {
	st := s.ctxValueStateLocked(v)
	r := CtxValueReport{
		Schema:  ctxValueSchema,
		TraceID: trace,
		Tokens: CtxValueTokens{
			ResidentTokens:     v.lastResident,
			PeakResidentTokens: v.peakResident,
			BudgetTokens:       st.Budget,
			GrowthPerTurn:      st.GrowthPerTurn,
			Provenance:         "OBSERVED",
		},
		Turns: CtxValueTurns{
			TurnsObserved:          v.turns,
			ContextEvents:          v.contextEvents,
			TurnsSinceContextEvent: v.turnsSinceEvent,
			Provenance:             "WITNESSED",
		},
		Session: CtxValueSession{
			TotalOutputTokens:       v.totalOutput,
			TotalResidentTokenTurns: v.totalResidentTurns,
			Phase:                   ctxPhase(st),
			Provenance:              "WITNESSED",
		},
		StepAdvice: adviseCtxStep(st),
		Wakeup:     ctxWakeupHorizon(v.ttl1hActive, v.lastResident),
	}
	if st.Budget > 0 {
		r.Tokens.Headroom = &CtxValueHeadroom{
			Tokens: st.Budget - st.Resident,
			Pct:    float64(st.Budget-st.Resident) * 100 / float64(st.Budget),
		}
	}
	if v.contextEvents > 0 {
		r.Turns.AvgTurnsBetweenEvents = float64(v.turns) / float64(v.contextEvents)
	}
	if est := st.estTurnsToEvent(); est > 0 {
		r.Turns.EstTurnsToContextEvent = est
		r.Turns.EstProvenance = "FORECAST"
	}
	// The ESTIMATED as-sent footprint (#3233), surfaced beside the OBSERVED tokens.
	r.Footprint = v.footprint.report()
	// The DECISION on per-turn expense, graded on that footprint's total volume.
	r.Expense = s.ctxExpenseForLocked(v)
	return r
}

func (s *Server) CtxValueReportFor(trace string) CtxValueReport {
	trace = strings.TrimSpace(trace)
	if s == nil || trace == "" {
		return CtxValueReport{Schema: ctxValueSchema, StepAdvice: adviseCtxStep(ctxValueState{}), Wakeup: ctxWakeupHorizon(false, 0)}
	}
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	if v, ok := s.ctxValue[trace]; ok {
		return s.ctxValueReportLocked(trace, v)
	}
	r := CtxValueReport{Schema: ctxValueSchema, TraceID: trace}
	r.Session.Phase = ctxPhase(ctxValueState{})
	r.Session.Provenance = "WITNESSED"
	r.Tokens.Provenance = "OBSERVED"
	r.Turns.Provenance = "WITNESSED"
	r.StepAdvice = adviseCtxStep(ctxValueState{Budget: s.compactHistoryBudget})
	r.Wakeup = ctxWakeupHorizon(false, 0)
	r.Expense = assessCtxExpense(ctxExpenseState{WarnTokens: s.ctxExpenseWarn, BlockTokens: s.ctxExpenseBlock})
	return r
}

func (s *Server) ctxValueSnapshot(traceFilter string) CtxValueSnapshot {
	snap := CtxValueSnapshot{Schema: ctxValueSchema, Sessions: []CtxValueReport{}}
	if s == nil {
		return snap
	}
	snap.BudgetTokens = s.compactHistoryBudget
	s.ctxValueMu.Lock()
	defer s.ctxValueMu.Unlock()
	for trace, v := range s.ctxValue {
		if v.turns == 0 {
			continue // note-minted (e.g. the TTL rung) but no served turn yet — no phantom
		}
		if traceFilter != "" && trace != traceFilter {
			continue
		}
		snap.Sessions = append(snap.Sessions, s.ctxValueReportLocked(trace, v))
	}
	sort.Slice(snap.Sessions, func(i, j int) bool { return snap.Sessions[i].TraceID < snap.Sessions[j].TraceID })
	return snap
}

func (s *Server) handleFakCtxValue(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(s.ctxValueSnapshot(strings.TrimSpace(r.URL.Query().Get("trace"))))
}
