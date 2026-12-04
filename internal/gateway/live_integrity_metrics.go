package gateway

import "sync/atomic"

type LiveIntegritySnapshot struct {
	Mode          LiveIntegrityMode `json:"mode"`
	ObservedTurns int64             `json:"observed_turns"`
	FlaggedTurns  int64             `json:"flagged_turns"`
	DroppedTurns  int64             `json:"dropped_turns"`
	SignalCounts  map[string]int64  `json:"signal_counts,omitempty"`
}

type liveIntegrityMetrics struct {
	observedTurns        atomic.Int64
	flaggedTurns         atomic.Int64
	droppedTurns         atomic.Int64
	testSkipBypass       atomic.Int64
	envGatedAssertion    atomic.Int64
	darkFlagAdd          atomic.Int64
	retryThrash          atomic.Int64
	unreconciledMismatch atomic.Int64
	zeroEvidenceAbort    atomic.Int64
}

func (m *liveIntegrityMetrics) recordObserved() {
	m.observedTurns.Add(1)
}

func (m *liveIntegrityMetrics) recordDropped() {
	m.droppedTurns.Add(1)
}

func (m *liveIntegrityMetrics) recordSignals(signals []LiveIntegritySignal) {
	if len(signals) == 0 {
		return
	}
	m.flaggedTurns.Add(1)
	for _, sig := range signals {
		switch sig.Kind {
		case SignalTestSkipBypass:
			m.testSkipBypass.Add(1)
		case SignalEnvGatedAssertion:
			m.envGatedAssertion.Add(1)
		case SignalDarkFlagAdd:
			m.darkFlagAdd.Add(1)
		case SignalRetryThrash:
			m.retryThrash.Add(1)
		case SignalUnreconciledMismatch:
			m.unreconciledMismatch.Add(1)
		case SignalZeroEvidenceAbort:
			m.zeroEvidenceAbort.Add(1)
		}
	}
}

func (m *liveIntegrityMetrics) snapshot(mode LiveIntegrityMode) LiveIntegritySnapshot {
	return LiveIntegritySnapshot{
		Mode:          mode,
		ObservedTurns: m.observedTurns.Load(),
		FlaggedTurns:  m.flaggedTurns.Load(),
		DroppedTurns:  m.droppedTurns.Load(),
		SignalCounts: map[string]int64{
			SignalTestSkipBypass:       m.testSkipBypass.Load(),
			SignalEnvGatedAssertion:    m.envGatedAssertion.Load(),
			SignalDarkFlagAdd:          m.darkFlagAdd.Load(),
			SignalRetryThrash:          m.retryThrash.Load(),
			SignalUnreconciledMismatch: m.unreconciledMismatch.Load(),
			SignalZeroEvidenceAbort:    m.zeroEvidenceAbort.Load(),
		},
	}
}

func (t *LiveIntegrityTap) Snapshot() LiveIntegritySnapshot {
	if t == nil || t.mode == LiveIntegrityOff {
		return LiveIntegritySnapshot{Mode: LiveIntegrityOff}
	}
	return t.metrics.snapshot(t.mode)
}
