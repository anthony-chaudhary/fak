package model

import (
	"fmt"
	"sync"
)

type denseResidentLedger struct {
	mu       sync.Mutex
	bound    int64
	retained int64
}

func (m *Model) denseLedger() *denseResidentLedger {
	if m == nil || m.denseResidentBoundBytes <= 0 {
		return nil
	}
	if m.denseResidentLedger == nil {
		m.denseResidentLedger = &denseResidentLedger{bound: m.denseResidentBoundBytes}
	}
	return m.denseResidentLedger
}

func (b *QuantBuilder) SetDenseResidentBound(bytes int64) {
	if b == nil || b.m == nil {
		return
	}
	if bytes < 0 {
		bytes = 0
	}
	b.m.denseResidentBoundBytes = bytes
}

func (l *denseResidentLedger) canRetainLocked(incoming int64) bool {
	if l == nil || l.bound <= 0 {
		return true
	}
	return incoming >= 0 && l.retained >= 0 && l.retained <= l.bound && incoming <= l.bound-l.retained
}

func (l *denseResidentLedger) chargeRetainedLocked(incoming int64) bool {
	if l == nil || l.bound <= 0 {
		return true
	}
	if !l.canRetainLocked(incoming) {
		return false
	}
	l.retained += incoming
	return true
}

func denseResidentBoundPanic(op string, bound, incoming, retained int64) string {
	return fmt.Sprintf("model: dense resident bound %d exceeded: %s would retain %d more "+
		"(%d already retained) — the declared streamed-dense working set must bound retained "+
		"materialized dense bytes (#13253).", bound, op, incoming, retained)
}
