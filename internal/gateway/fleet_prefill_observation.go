package gateway

import (
	"context"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type observedPrefillAttempt struct{ tokens int }

type observedPrefillEpoch struct{ marker byte }

func (w *memberWorker) statusWithObservedPrefillLocked() WorkerStatus {
	s := WorkerStatus{Incarnation: w.incarnation, Spec: w.spec, Health: w.health, Draining: w.draining, Inflight: w.inflight, BookedOutputBlocks: w.bookedOutputBlocks}
	s.ObservedPrefillAttempts = len(w.observedPrefills)
	max := int(^uint(0) >> 1)
	for attempt := range w.observedPrefills {
		if attempt.tokens > max-s.ObservedPrefillTokens {
			s.ObservedPrefillTokens = max
			s.ObservedPrefillOverflow = true
		} else {
			s.ObservedPrefillTokens += attempt.tokens
		}
	}
	return s
}

func (r *fleetReservation) startObservedPrefill(worker *memberWorker, epoch *observedPrefillEpoch, prompt, cached int) func(bool) {
	if r == nil || r.fleet == nil || worker == nil || epoch == nil || prompt < 0 || cached < 0 || cached > prompt {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	m := r.fleet
	m.mu.Lock()
	defer m.mu.Unlock()
	if r.released || r.prefillEpoch != epoch || r.engine != EngineNative || r.worker != worker || m.workers[r.workerID] != worker {
		return nil
	}
	attempt := &observedPrefillAttempt{tokens: prompt - cached}
	if worker.observedPrefills == nil {
		worker.observedPrefills = make(map[*observedPrefillAttempt]struct{})
	}
	worker.observedPrefills[attempt] = struct{}{}
	return func(bool) {
		m.mu.Lock()
		delete(worker.observedPrefills, attempt)
		m.mu.Unlock()
	}
}

func (route reservedPlannerReplica) withObservedPrefill(ctx context.Context) context.Context {
	p, ok := route.replica.Planner.(*agent.InKernelPlanner)
	r := route.reservation
	if !ok || p == nil || r == nil || r.fleet == nil {
		return ctx
	}
	r.mu.Lock()
	worker, epoch := r.worker, r.prefillEpoch
	valid := !r.released && r.engine == EngineNative && r.workerID == route.replica.Name
	r.mu.Unlock()
	if !valid {
		return ctx
	}
	bound, _ := p.TryWithOwnedPrefillObservation(ctx, func(prompt, cached int) func(bool) {
		return r.startObservedPrefill(worker, epoch, prompt, cached)
	})
	return bound
}
