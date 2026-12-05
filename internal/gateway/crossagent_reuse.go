package gateway

import (
	"sort"
	"strings"
	"sync"
)

const (
	crossAgentCap             = 256
	crossAgentChildCap        = 4096
	crossAgentMaxChildIDBytes = 256
)

type crossAgentSeries struct {
	childIDs               map[string]struct{}
	turns                  int
	unidentifiedChildTurns uint64
	childCensusIncomplete  bool
	promptTotal            uint64
	sharedTotal            uint64
}

type crossAgentRow struct {
	ParentSessionID string
	// SubagentCount is a lower bound when ChildCensusIncomplete is set.
	SubagentCount                int
	ChildCensusIncomplete        bool
	UnidentifiedChildTurns       uint64
	PromptTokens                 uint64
	SharedTokens                 uint64
	AvoidedPrefillLatencySeconds float64
}

func (r crossAgentRow) ReusePct() float64 {
	if r.PromptTokens == 0 {
		return 0
	}
	return float64(r.SharedTokens) / float64(r.PromptTokens) * 100
}

// crossAgentRollup is the fleet-wide fold over every coordinator series.
type crossAgentRollup struct {
	// CrossAgentSubagentCount backs the existing served subagent-turn metric.
	CrossAgentSubagentCount      int
	DistinctChildLowerBound      int
	ChildCensusIncomplete        bool
	UnidentifiedChildTurns       uint64
	CrossAgentPromptTokens       uint64
	CrossAgentSharedTokens       uint64
	CrossAgentReusePct           float64
	AvoidedPrefillLatencySeconds float64
}

type crossAgentReuseLedger struct {
	mu sync.Mutex
	// series keys on the PARENT (coordinator) trace id; child turns fold into their parent.
	series                 map[string]*crossAgentSeries
	trackedChildren        int
	prefillSecondsPerToken float64
}

// newCrossAgentReuseLedger builds an empty ledger for the served attribution observer.
func newCrossAgentReuseLedger() *crossAgentReuseLedger {
	return &crossAgentReuseLedger{series: map[string]*crossAgentSeries{}}
}

func (l *crossAgentReuseLedger) getOrMakeLocked(parent string) *crossAgentSeries {
	if s := l.series[parent]; s != nil {
		return s
	}
	if len(l.series) >= crossAgentCap {
		l.evictLeastSharedLocked()
	}
	s := &crossAgentSeries{}
	l.series[parent] = s
	return s
}

func (l *crossAgentReuseLedger) evictLeastSharedLocked() {
	var victim string
	var best uint64
	first := true
	for id, s := range l.series {
		if first || s.sharedTotal < best || (s.sharedTotal == best && id < victim) {
			victim, best, first = id, s.sharedTotal, false
		}
	}
	l.deleteSeriesLocked(victim, l.series[victim])
}

func (l *crossAgentReuseLedger) deleteSeriesLocked(parent string, series *crossAgentSeries) {
	l.trackedChildren -= len(series.childIDs)
	delete(l.series, parent)
}

// recordChildLocked retains each child once per parent while bounding identity storage.
func (l *crossAgentReuseLedger) recordChildLocked(series *crossAgentSeries, child string) {
	if child == "" {
		series.unidentifiedChildTurns++
		series.childCensusIncomplete = true
		return
	}
	if len(child) > crossAgentMaxChildIDBytes {
		series.childCensusIncomplete = true
		return
	}
	if _, known := series.childIDs[child]; known {
		return
	}
	if l.trackedChildren >= crossAgentChildCap {
		series.childCensusIncomplete = true
		return
	}
	if series.childIDs == nil {
		series.childIDs = make(map[string]struct{})
	}
	series.childIDs[strings.Clone(child)] = struct{}{}
	l.trackedChildren++
}

func (l *crossAgentReuseLedger) ObserveCrossAgentTurn(parentTrace, childTrace, subagentType string, promptTokens, sharedTokens int) {
	if l == nil || parentTrace == "" || promptTokens <= 0 {
		return
	}
	if childTrace == parentTrace {
		return // coordinator's own turn: intra-agent, not cross-agent
	}
	if sharedTokens < 0 {
		sharedTokens = 0
	}
	if sharedTokens > promptTokens {
		sharedTokens = promptTokens
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	s := l.getOrMakeLocked(parentTrace)
	s.turns++
	l.recordChildLocked(s, childTrace)
	s.promptTotal += uint64(promptTokens)
	s.sharedTotal += uint64(sharedTokens)
}

func (l *crossAgentReuseLedger) SetPrefillRate(secondsPerToken float64) {
	if l == nil || secondsPerToken <= 0 {
		return
	}
	l.mu.Lock()
	l.prefillSecondsPerToken = secondsPerToken
	l.mu.Unlock()
}

func (l *crossAgentReuseLedger) Snapshot() []crossAgentRow {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	rows := make([]crossAgentRow, 0, len(l.series))
	for parent, s := range l.series {
		rows = append(rows, l.rowLocked(parent, s))
	}
	l.mu.Unlock()
	sort.Slice(rows, func(i, j int) bool { return rows[i].ParentSessionID < rows[j].ParentSessionID })
	return rows
}

func (l *crossAgentReuseLedger) Rollup() crossAgentRollup {
	if l == nil {
		return crossAgentRollup{}
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	var roll crossAgentRollup
	for _, s := range l.series {
		roll.CrossAgentSubagentCount += s.turns
		roll.DistinctChildLowerBound += len(s.childIDs)
		roll.ChildCensusIncomplete = roll.ChildCensusIncomplete || s.childCensusIncomplete
		roll.UnidentifiedChildTurns += s.unidentifiedChildTurns
		roll.CrossAgentPromptTokens += s.promptTotal
		roll.CrossAgentSharedTokens += s.sharedTotal
	}
	if roll.CrossAgentPromptTokens > 0 {
		roll.CrossAgentReusePct = float64(roll.CrossAgentSharedTokens) / float64(roll.CrossAgentPromptTokens) * 100
		roll.AvoidedPrefillLatencySeconds = float64(roll.CrossAgentSharedTokens) * l.prefillSecondsPerToken
	}
	return roll
}

// rowLocked projects one series; the caller holds l.mu.
func (l *crossAgentReuseLedger) rowLocked(parent string, s *crossAgentSeries) crossAgentRow {
	row := crossAgentRow{
		ParentSessionID:        parent,
		SubagentCount:          len(s.childIDs),
		ChildCensusIncomplete:  s.childCensusIncomplete,
		UnidentifiedChildTurns: s.unidentifiedChildTurns,
		PromptTokens:           s.promptTotal,
		SharedTokens:           s.sharedTotal,
	}
	row.AvoidedPrefillLatencySeconds = float64(s.sharedTotal) * l.prefillSecondsPerToken
	return row
}

func (l *crossAgentReuseLedger) retain(live map[string]struct{}) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	for id, series := range l.series {
		if _, ok := live[id]; !ok {
			l.deleteSeriesLocked(id, series)
		}
	}
}
