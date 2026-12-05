package gateway

import "time"

const (
	// defaultEjectBase is the first dispatch-ejection window and the per-repeat increment.
	defaultEjectBase = 30 * time.Second
	defaultEjectMax  = 5 * time.Minute
)

func (m *FleetMembership) ejectedLocked(w *memberWorker) bool {
	return !w.ejectedUntil.IsZero() && m.now().Before(w.ejectedUntil)
}

// ejectLocked opens (or escalates) w's ejection window. Caller holds the lock.
func (m *FleetMembership) ejectLocked(w *memberWorker) {
	now := m.now()
	if !w.ejectedUntil.IsZero() && now.Sub(w.ejectedUntil) >= m.ejectMax {
		w.ejections = 0
	}
	if limit := int(m.ejectMax/m.ejectBase) + 1; w.ejections < limit {
		w.ejections++
	}
	d := time.Duration(w.ejections) * m.ejectBase
	if d > m.ejectMax {
		d = m.ejectMax
	}
	w.ejectedUntil = now.Add(d)
}

func (w *memberWorker) failOpenCandidate() bool {
	return w.health == HealthUnhealthy && !w.draining
}
