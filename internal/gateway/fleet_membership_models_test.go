package gateway

import (
	"context"
	"errors"
	"reflect"
	"testing"
)

func twoModelFleet(t *testing.T) *FleetMembership {
	t.Helper()
	m := NewFleetMembership(MembershipConfig{
		HealthyAfter:   1,
		UnhealthyAfter: 2,
		Probe:          func(context.Context, WorkerSpec) bool { return true },
	})
	mustAdd(t, m, WorkerSpec{ID: "glm-w", Endpoint: "h1:8000", Models: []string{"glm-4.6"}})
	mustAdd(t, m, WorkerSpec{ID: "qwen-w", Endpoint: "h2:8000", Models: []string{"qwen3-32b"}})
	m.ProbeOnce(context.Background())
	return m
}

func legacyFleet(t *testing.T, ids ...string) *FleetMembership {
	t.Helper()
	m := NewFleetMembership(MembershipConfig{
		HealthyAfter:   1,
		UnhealthyAfter: 2,
		Probe:          func(context.Context, WorkerSpec) bool { return true },
	})
	for _, id := range ids {
		mustAdd(t, m, WorkerSpec{ID: id, Endpoint: id})
	}
	m.ProbeOnce(context.Background())
	return m
}

func TestFleetMembershipFiltersByModel(t *testing.T) {
	t.Run("partition", func(t *testing.T) {
		m := twoModelFleet(t)
		for i := 0; i < 8; i++ {
			got, err := m.PickForModel("glm-4.6")
			if err != nil {
				t.Fatalf("PickForModel(glm-4.6) #%d: %v", i, err)
			}
			if got.ID != "glm-w" {
				t.Fatalf("pick #%d for glm-4.6 landed on %q (holds %v), want glm-w", i, got.ID, got.Models)
			}
			got, err = m.PickForModel("qwen3-32b")
			if err != nil {
				t.Fatalf("PickForModel(qwen3-32b) #%d: %v", i, err)
			}
			if got.ID != "qwen-w" {
				t.Fatalf("pick #%d for qwen3-32b landed on %q (holds %v), want qwen-w", i, got.ID, got.Models)
			}
		}
		for _, tc := range []struct{ model, want string }{{"glm-4.6", "glm-w"}, {"qwen3-32b", "qwen-w"}} {
			cands, err := m.CandidatesForModel(tc.model)
			if err != nil {
				t.Fatalf("CandidatesForModel(%s): %v", tc.model, err)
			}
			if len(cands) != 1 || cands[0].ID != tc.want {
				t.Fatalf("CandidatesForModel(%s) = %+v, want exactly %s", tc.model, cands, tc.want)
			}
		}
	})

	t.Run("empty Models is unconstrained not empty", func(t *testing.T) {
		m := NewFleetMembership(MembershipConfig{
			HealthyAfter: 1, UnhealthyAfter: 2,
			Probe: func(context.Context, WorkerSpec) bool { return true },
		})
		mustAdd(t, m, WorkerSpec{ID: "glm-w", Models: []string{"glm-4.6"}})
		mustAdd(t, m, WorkerSpec{ID: "any-w"}) // the pre-labeling shape
		m.ProbeOnce(context.Background())

		for i := 0; i < 4; i++ {
			got, err := m.PickForModel("qwen3-32b")
			if err != nil {
				t.Fatalf("PickForModel(qwen3-32b) #%d: %v", i, err)
			}
			if got.ID != "any-w" {
				t.Fatalf("pick #%d for qwen3-32b = %q, want the unconstrained any-w", i, got.ID)
			}
		}
		cands, err := m.CandidatesForModel("glm-4.6")
		if err != nil {
			t.Fatalf("CandidatesForModel(glm-4.6): %v", err)
		}
		var ids []string
		for _, c := range cands {
			ids = append(ids, c.ID)
		}
		if !reflect.DeepEqual(ids, []string{"glm-w", "any-w"}) {
			t.Fatalf("CandidatesForModel(glm-4.6) = %v, want both glm-w and any-w", ids)
		}
	})

	t.Run("unheld model is a distinct typed error", func(t *testing.T) {
		m := twoModelFleet(t)
		_, err := m.PickForModel("llama-3.1-70b")
		if !errors.Is(err, ErrNoWorkerForModel) {
			t.Fatalf("PickForModel(unheld) err = %v, want ErrNoWorkerForModel", err)
		}
		if errors.Is(err, ErrNoHealthyWorker) {
			t.Fatalf("ErrNoWorkerForModel is aliased onto ErrNoHealthyWorker: %v", err)
		}
		if errors.Is(ErrNoHealthyWorker, ErrNoWorkerForModel) {
			t.Fatal("ErrNoHealthyWorker matches ErrNoWorkerForModel; the two verdicts are not distinct")
		}
	})
}

func TestFleetMembershipModelFilterPrecedesHealthFilter(t *testing.T) {
	sp := newScriptedProbe()
	m := NewFleetMembership(MembershipConfig{HealthyAfter: 1, UnhealthyAfter: 1, Probe: sp.probe})
	mustAdd(t, m, WorkerSpec{ID: "glm-w", Models: []string{"glm-4.6"}})
	mustAdd(t, m, WorkerSpec{ID: "qwen-w", Models: []string{"qwen3-32b"}})
	ctx := context.Background()
	m.ProbeOnce(ctx) // both healthy

	if err := m.Acquire("glm-w"); err != nil { // keeps the drain below from removing it
		t.Fatalf("Acquire(glm-w): %v", err)
	}
	sp.set("glm-w", false)
	m.ProbeOnce(ctx) // the only glm holder is now unhealthy

	if got, err := m.PickForModel("glm-4.6"); err != nil || got.ID != "glm-w" {
		t.Fatalf("holder down: PickForModel(glm-4.6) = %q, %v; want glm-w (fail-open), nil", got.ID, err)
	}

	if err := m.Drain("glm-w"); err != nil {
		t.Fatalf("Drain(glm-w): %v", err)
	}
	_, err := m.PickForModel("glm-4.6")
	if !errors.Is(err, ErrNoHealthyWorker) {
		t.Fatalf("holder draining: PickForModel(glm-4.6) err = %v, want ErrNoHealthyWorker", err)
	}
	if errors.Is(err, ErrNoWorkerForModel) {
		t.Fatalf("an outage was reported as a configuration fault: %v", err)
	}
	if spec, err := m.PickForModel("glm-4.6"); err == nil {
		t.Fatalf("placement fell through to %q for a model it does not hold", spec.ID)
	}

	if got, err := m.PickForModel("qwen3-32b"); err != nil || got.ID != "qwen-w" {
		t.Fatalf("PickForModel(qwen3-32b) = %q, %v; want qwen-w, nil", got.ID, err)
	}
	_, err = m.PickForModel("llama-3.1-70b")
	if !errors.Is(err, ErrNoWorkerForModel) || errors.Is(err, ErrNoHealthyWorker) {
		t.Fatalf("unheld model on a healthy fleet: err = %v, want ErrNoWorkerForModel only", err)
	}

	empty := NewFleetMembership(MembershipConfig{})
	if _, err := empty.PickForModel("glm-4.6"); !errors.Is(err, ErrNoHealthyWorker) || errors.Is(err, ErrNoWorkerForModel) {
		t.Fatalf("empty roster: err = %v, want ErrNoHealthyWorker only", err)
	}
}

func TestFleetMembershipEmptyModelsSelectsDeterministically(t *testing.T) {
	const picks = 7

	viaPick := make([]string, 0, picks)
	m1 := legacyFleet(t, "w1", "w2", "w3")
	for i := 0; i < picks; i++ {
		spec, ok := m1.Pick()
		if !ok {
			t.Fatalf("Pick() #%d reported no admissible worker on a healthy fleet", i)
		}
		viaPick = append(viaPick, spec.ID)
	}
	for i := 1; i < len(viaPick); i++ {
		if viaPick[i] != viaPick[0] {
			t.Fatalf("Pick() is not deterministic (no cursor should move it): %v", viaPick)
		}
	}

	viaEmptyModel := make([]string, 0, picks)
	m2 := legacyFleet(t, "w1", "w2", "w3")
	for i := 0; i < picks; i++ {
		spec, err := m2.PickForModel("")
		if err != nil {
			t.Fatalf("PickForModel(\"\") #%d: %v", i, err)
		}
		viaEmptyModel = append(viaEmptyModel, spec.ID)
	}
	if !reflect.DeepEqual(viaEmptyModel, viaPick) {
		t.Fatalf("PickForModel(\"\") = %v, want %v (identical to Pick)", viaEmptyModel, viaPick)
	}

	viaAnyModel := make([]string, 0, picks)
	m3 := legacyFleet(t, "w1", "w2", "w3")
	for i := 0; i < picks; i++ {
		spec, err := m3.PickForModel("some-model-nobody-labeled")
		if err != nil {
			t.Fatalf("PickForModel(any) #%d over an unlabeled fleet: %v", i, err)
		}
		viaAnyModel = append(viaAnyModel, spec.ID)
	}
	if !reflect.DeepEqual(viaAnyModel, viaPick) {
		t.Fatalf("unlabeled fleet, model query = %v, want %v (the model filter is a no-op here)", viaAnyModel, viaPick)
	}

	if got := admissibleIDs(m1); len(got) != 3 || !got["w1"] || !got["w2"] || !got["w3"] {
		t.Fatalf("Admissible() = %v, want all three workers", got)
	}
	for _, st := range m1.Snapshot() {
		if st.Spec.Models != nil {
			t.Fatalf("unlabeled worker %q Snapshot Models = %v, want nil", st.Spec.ID, st.Spec.Models)
		}
	}

	empty := NewFleetMembership(MembershipConfig{})
	if _, err := empty.Dispatch(context.Background(), func(context.Context, WorkerSpec) error { return nil }); !errors.Is(err, ErrNoHealthyWorker) {
		t.Fatalf("empty roster Dispatch err = %v, want ErrNoHealthyWorker", err)
	}
	if _, ok := empty.Pick(); ok {
		t.Fatal("empty roster Pick() reported ok")
	}
}

func TestFleetMembershipAddNormalizesModels(t *testing.T) {
	ctx := context.Background()
	m := NewFleetMembership(MembershipConfig{
		HealthyAfter: 1, UnhealthyAfter: 2,
		Probe: func(context.Context, WorkerSpec) bool { return true },
	})
	caller := []string{" glm-4.6 "} // padded, and the caller keeps the buffer
	mustAdd(t, m, WorkerSpec{ID: "glm-w", Models: caller})
	mustAdd(t, m, WorkerSpec{ID: "blank-w", Models: []string{"", "   "}})
	caller[0] = "qwen3-32b" // caller reuses its own backing array afterwards
	m.ProbeOnce(ctx)

	cands, err := m.CandidatesForModel("glm-4.6")
	if err != nil {
		t.Fatalf("CandidatesForModel(glm-4.6): %v", err)
	}
	var ids []string
	for _, c := range cands {
		ids = append(ids, c.ID)
	}
	if !reflect.DeepEqual(ids, []string{"glm-w", "blank-w"}) {
		t.Fatalf("CandidatesForModel(glm-4.6) = %v, want [glm-w blank-w]", ids)
	}
	for i := 0; i < 3; i++ {
		got, err := m.PickForModel("qwen3-32b")
		if err != nil {
			t.Fatalf("PickForModel(qwen3-32b) #%d: %v", i, err)
		}
		if got.ID != "blank-w" {
			t.Fatalf("pick #%d = %q; a blank label must normalize to UNCONSTRAINED and a caller mutation must not leak in", i, got.ID)
		}
	}
	for _, st := range m.Snapshot() {
		if st.Spec.ID == "blank-w" && st.Spec.Models != nil {
			t.Fatalf("blank-w Models = %v, want nil (unconstrained)", st.Spec.Models)
		}
		if st.Spec.ID == "glm-w" && !reflect.DeepEqual(st.Spec.Models, []string{"glm-4.6"}) {
			t.Fatalf("glm-w Models = %v, want [glm-4.6]", st.Spec.Models)
		}
	}
}

func TestFleetMembershipDispatchForModelNeverDialsAWrongUpstream(t *testing.T) {
	ctx := context.Background()

	t.Run("unheld model dials nothing", func(t *testing.T) {
		m := twoModelFleet(t)
		dialed := 0
		_, err := m.DispatchForModel(ctx, "llama-3.1-70b", func(context.Context, WorkerSpec) error {
			dialed++
			return nil
		})
		if dialed != 0 {
			t.Fatalf("dialed %d upstream(s) for a model no worker holds; want 0", dialed)
		}
		if !errors.Is(err, ErrNoWorkerForModel) || errors.Is(err, ErrNoHealthyWorker) {
			t.Fatalf("DispatchForModel(unheld) err = %v, want ErrNoWorkerForModel only", err)
		}
	})

	t.Run("failover stays inside the model", func(t *testing.T) {
		m := NewFleetMembership(MembershipConfig{
			HealthyAfter: 1, UnhealthyAfter: 5,
			Probe: func(context.Context, WorkerSpec) bool { return true },
		})
		mustAdd(t, m, WorkerSpec{ID: "glm-a", Models: []string{"glm-4.6"}})
		mustAdd(t, m, WorkerSpec{ID: "qwen-w", Models: []string{"qwen3-32b"}})
		mustAdd(t, m, WorkerSpec{ID: "glm-b", Models: []string{"glm-4.6"}})
		m.ProbeOnce(ctx)

		var visited []string
		first, err := m.pickKeyedForModel("glm-4.6", nil, "")
		if err != nil {
			t.Fatalf("pickKeyedForModel(glm-4.6): %v", err)
		}
		spec, err := m.DispatchForModel(ctx, "glm-4.6", func(_ context.Context, s WorkerSpec) error {
			visited = append(visited, s.ID)
			if s.ID == first.ID {
				return errors.New("upstream reset")
			}
			return nil
		})
		if err != nil {
			t.Fatalf("DispatchForModel(glm-4.6): %v", err)
		}
		if spec.ID != "glm-b" && spec.ID != "glm-a" {
			t.Fatalf("failover served %q, want within {glm-a, glm-b}", spec.ID)
		}
		if spec.ID == first.ID {
			t.Fatalf("failover re-served the failed worker %q", first.ID)
		}
		if len(visited) != 2 || visited[0] != first.ID || visited[1] == "qwen-w" {
			t.Fatalf("failover visited %v; it must stay inside the model and never touch qwen-w", visited)
		}
	})

	t.Run("all holders failing is still an outage", func(t *testing.T) {
		m := NewFleetMembership(MembershipConfig{
			HealthyAfter: 1, UnhealthyAfter: 5,
			Probe: func(context.Context, WorkerSpec) bool { return true },
		})
		mustAdd(t, m, WorkerSpec{ID: "glm-a", Models: []string{"glm-4.6"}})
		mustAdd(t, m, WorkerSpec{ID: "qwen-w", Models: []string{"qwen3-32b"}})
		m.ProbeOnce(ctx)
		var visited []string
		_, err := m.DispatchForModel(ctx, "glm-4.6", func(_ context.Context, s WorkerSpec) error {
			visited = append(visited, s.ID)
			return errors.New("upstream reset")
		})
		if !errors.Is(err, ErrNoHealthyWorker) {
			t.Fatalf("every holder failing: err = %v, want ErrNoHealthyWorker", err)
		}
		if errors.Is(err, ErrNoWorkerForModel) {
			t.Fatalf("a real outage was typed as a configuration fault: %v", err)
		}
		if !reflect.DeepEqual(visited, []string{"glm-a"}) {
			t.Fatalf("visited %v; failover must not spill onto the qwen worker", visited)
		}
	})
}
