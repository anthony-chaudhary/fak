package gateway

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

type scriptedProbe struct {
	mu     sync.Mutex
	result map[string]bool // worker id -> next probe result (absent => true)
	calls  map[string]int
}

func newScriptedProbe() *scriptedProbe {
	return &scriptedProbe{result: map[string]bool{}, calls: map[string]int{}}
}

func (s *scriptedProbe) set(id string, ok bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.result[id] = ok
}

func (s *scriptedProbe) probe(_ context.Context, spec WorkerSpec) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls[spec.ID]++
	ok, set := s.result[spec.ID]
	return !set || ok // default healthy until the test says otherwise
}

func admissibleIDs(m *FleetMembership) map[string]bool {
	out := map[string]bool{}
	for _, s := range m.Admissible() {
		out[s.ID] = true
	}
	return out
}

func TestFleetMembershipRegistryAndInitialAdmission(t *testing.T) {
	sp := newScriptedProbe()
	m := NewFleetMembership(MembershipConfig{Probe: sp.probe})
	if err := m.Add(WorkerSpec{ID: "w1", Role: RolePrefill, Engine: EngineExternal, Endpoint: "h1:8000"}); err != nil {
		t.Fatalf("Add w1: %v", err)
	}
	if err := m.Add(WorkerSpec{ID: "w2", Role: RoleDecode, Engine: EngineNative, Endpoint: "h2:8000"}); err != nil {
		t.Fatalf("Add w2: %v", err)
	}
	if err := m.Add(WorkerSpec{ID: "w1"}); !errors.Is(err, ErrWorkerExists) {
		t.Fatalf("duplicate Add error = %v, want ErrWorkerExists", err)
	}

	if got := m.Admissible(); len(got) != 0 {
		t.Fatalf("unprobed fleet admissible = %+v, want none", got)
	}

	m.ProbeOnce(context.Background()) // both default-healthy
	adm := admissibleIDs(m)
	if !adm["w1"] || !adm["w2"] {
		t.Fatalf("after probe admissible = %v, want both", adm)
	}

	snap := m.Snapshot()
	if len(snap) != 2 {
		t.Fatalf("snapshot len = %d, want 2", len(snap))
	}
	if snap[0].Spec.Role != RolePrefill || snap[0].Spec.Engine != EngineExternal || snap[0].Health != HealthHealthy {
		t.Fatalf("w1 status = %+v, want prefill/external/healthy", snap[0])
	}
	if snap[1].Spec.Role != RoleDecode || snap[1].Spec.Engine != EngineNative {
		t.Fatalf("w2 status = %+v, want decode/native", snap[1])
	}
}

func TestFleetMembershipDropsUnhealthyWithinBoundAndHysteresis(t *testing.T) {
	sp := newScriptedProbe()
	const unhealthyAfter = 3
	m := NewFleetMembership(MembershipConfig{UnhealthyAfter: unhealthyAfter, Probe: sp.probe})
	mustAdd(t, m, WorkerSpec{ID: "w1"})
	m.ProbeOnce(context.Background())
	if !admissibleIDs(m)["w1"] {
		t.Fatalf("w1 not admissible after a healthy probe")
	}

	sp.set("w1", false)
	m.ProbeOnce(context.Background())
	if !admissibleIDs(m)["w1"] {
		t.Fatalf("single transient failure flapped w1 out (failStreak=1 < %d)", unhealthyAfter)
	}
	sp.set("w1", true)
	m.ProbeOnce(context.Background()) // recovery resets the streak
	if !admissibleIDs(m)["w1"] {
		t.Fatalf("w1 dropped after recovery")
	}

	sp.set("w1", false)
	for tick := 1; tick <= unhealthyAfter; tick++ {
		m.ProbeOnce(context.Background())
		admitted := admissibleIDs(m)["w1"]
		switch {
		case tick < unhealthyAfter && !admitted:
			t.Fatalf("w1 dropped after %d failed ticks, want it to survive until %d (hysteresis)", tick, unhealthyAfter)
		case tick == unhealthyAfter && admitted:
			t.Fatalf("w1 still admissible after %d failed ticks, want it dropped within the bound", unhealthyAfter)
		}
	}
}

func TestFleetMembershipDrainFinishesInflightBeforeRemoval(t *testing.T) {
	sp := newScriptedProbe()
	m := NewFleetMembership(MembershipConfig{Probe: sp.probe})
	mustAdd(t, m, WorkerSpec{ID: "w1"})
	mustAdd(t, m, WorkerSpec{ID: "w2"})
	m.ProbeOnce(context.Background())

	if err := m.Acquire("w1"); err != nil {
		t.Fatalf("Acquire w1: %v", err)
	}

	if err := m.Drain("w1"); err != nil {
		t.Fatalf("Drain w1: %v", err)
	}
	if admissibleIDs(m)["w1"] {
		t.Fatalf("drained w1 still admissible for NEW work")
	}
	if err := m.Acquire("w1"); !errors.Is(err, ErrNoHealthyWorker) {
		t.Fatalf("Acquire on draining w1 = %v, want ErrNoHealthyWorker (no new work)", err)
	}
	if len(m.Snapshot()) != 2 {
		t.Fatalf("w1 removed before its in-flight request finished")
	}

	m.Release("w1")
	snap := m.Snapshot()
	if len(snap) != 1 || snap[0].Spec.ID != "w2" {
		t.Fatalf("after Release snapshot = %+v, want only w2", snap)
	}
}

func TestFleetMembershipDispatchFailoverAndTypedVerdict(t *testing.T) {
	sp := newScriptedProbe()
	m := NewFleetMembership(MembershipConfig{Probe: sp.probe})
	mustAdd(t, m, WorkerSpec{ID: "w1"})
	mustAdd(t, m, WorkerSpec{ID: "w2"})
	m.ProbeOnce(context.Background())

	first, err := m.pickKeyedForModel("", nil, "")
	if err != nil {
		t.Fatalf("pickKeyedForModel: %v", err)
	}
	other := "w1"
	if first.ID == "w1" {
		other = "w2"
	}
	var served []string
	got, err := m.Dispatch(context.Background(), func(_ context.Context, spec WorkerSpec) error {
		served = append(served, spec.ID)
		if spec.ID == first.ID {
			return errors.New("connection refused")
		}
		return nil
	})
	if err != nil {
		t.Fatalf("Dispatch with one healthy fallback: %v", err)
	}
	if got.ID != other {
		t.Fatalf("served by %q, want failover to %q", got.ID, other)
	}
	if len(served) != 2 || served[0] != first.ID || served[1] != other {
		t.Fatalf("send order = %v, want [%s %s] (tried %s then failed over)", served, first.ID, other, first.ID)
	}
	if !hasEvent(m.DrainEvents(), EventFailover, first.ID) {
		t.Fatalf("no failover event recorded for %s", first.ID)
	}

	_, err = m.Dispatch(context.Background(), func(_ context.Context, _ WorkerSpec) error {
		return errors.New("down")
	})
	if !errors.Is(err, ErrNoHealthyWorker) {
		t.Fatalf("all-fail Dispatch err = %v, want ErrNoHealthyWorker", err)
	}

	empty := NewFleetMembership(MembershipConfig{Probe: sp.probe})
	if _, err := empty.Dispatch(context.Background(), func(context.Context, WorkerSpec) error { return nil }); !errors.Is(err, ErrNoHealthyWorker) {
		t.Fatalf("empty Dispatch err = %v, want ErrNoHealthyWorker", err)
	}
}

// fak-native worker.
func TestFleetMembershipUniformAcrossEngineKinds(t *testing.T) {
	for _, kind := range []EngineKind{EngineExternal, EngineNative} {
		kind := kind
		t.Run(string(kind), func(t *testing.T) {
			sp := newScriptedProbe()
			m := NewFleetMembership(MembershipConfig{UnhealthyAfter: 2, Probe: sp.probe})
			mustAdd(t, m, WorkerSpec{ID: "w", Engine: kind})
			m.ProbeOnce(context.Background())
			if !admissibleIDs(m)["w"] {
				t.Fatalf("%s worker not admissible after healthy probe", kind)
			}
			sp.set("w", false)
			m.ProbeOnce(context.Background())
			m.ProbeOnce(context.Background())
			if admissibleIDs(m)["w"] {
				t.Fatalf("%s worker not evicted after sustained failure", kind)
			}
		})
	}
}

func TestFleetMembershipEmitsPerWorkerTransitions(t *testing.T) {
	sp := newScriptedProbe()
	m := NewFleetMembership(MembershipConfig{HealthyAfter: 1, UnhealthyAfter: 1, Probe: sp.probe})
	mustAdd(t, m, WorkerSpec{ID: "w1"})
	m.ProbeOnce(context.Background()) // unknown -> healthy
	sp.set("w1", false)
	m.ProbeOnce(context.Background()) // healthy -> unhealthy
	_ = m.Drain("w1")                 // drain (idle -> removed)

	events := m.DrainEvents()
	wantKinds := []MembershipKind{EventAdded, EventHealthChanged, EventHealthChanged, EventDrainStarted, EventRemoved}
	if len(events) != len(wantKinds) {
		t.Fatalf("events = %+v, want %d transitions", events, len(wantKinds))
	}
	for i, ev := range events {
		if ev.Kind != wantKinds[i] {
			t.Fatalf("event[%d].Kind = %q, want %q (%+v)", i, ev.Kind, wantKinds[i], events)
		}
		if ev.WorkerID != "w1" {
			t.Fatalf("event[%d] missing per-worker label: %+v", i, ev)
		}
	}
	if got := m.DrainEvents(); len(got) != 0 {
		t.Fatalf("DrainEvents did not clear: %+v", got)
	}
}

func TestFleetMembershipRunHealthLoopProbesThenStops(t *testing.T) {
	sp := newScriptedProbe()
	m := NewFleetMembership(MembershipConfig{Probe: sp.probe})
	mustAdd(t, m, WorkerSpec{ID: "w1"})

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel up front: the immediate probe still runs, then the loop returns.
	done := make(chan struct{})
	go func() {
		m.RunHealthLoop(ctx, time.Hour)
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("RunHealthLoop did not return on context cancel")
	}
	if !admissibleIDs(m)["w1"] {
		t.Fatalf("immediate probe did not run before the loop returned")
	}
}

func mustAdd(t *testing.T, m *FleetMembership, spec WorkerSpec) {
	t.Helper()
	if err := m.Add(spec); err != nil {
		t.Fatalf("Add %q: %v", spec.ID, err)
	}
}

func hasEvent(events []MembershipEvent, kind MembershipKind, id string) bool {
	for _, ev := range events {
		if ev.Kind == kind && ev.WorkerID == id {
			return true
		}
	}
	return false
}
