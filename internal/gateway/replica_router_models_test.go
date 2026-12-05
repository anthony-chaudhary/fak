package gateway

import (
	"context"
	"errors"
	"testing"
)

func modelFleet(t *testing.T, holdings map[string][]string) *FleetMembership {
	t.Helper()
	m := NewFleetMembership(MembershipConfig{
		HealthyAfter: 1, UnhealthyAfter: 2,
		Probe: func(context.Context, WorkerSpec) bool { return true },
	})
	for _, id := range []string{"glm-w", "qwen-w"} {
		if models, ok := holdings[id]; ok {
			mustAdd(t, m, WorkerSpec{ID: id, Endpoint: id, Models: models})
		}
	}
	m.ProbeOnce(context.Background())
	return m
}

func glmQwenRouter(t *testing.T, model string) (*ReplicaDispatch, *replicaDispatchTestPlanner, *replicaDispatchTestPlanner) {
	t.Helper()
	glm := &replicaDispatchTestPlanner{name: "glm-upstream"}
	qwen := &replicaDispatchTestPlanner{name: "qwen-upstream"}
	router, err := NewReplicaDispatch(model, []PlannerReplica{
		{Name: "glm-w", Planner: glm},
		{Name: "qwen-w", Planner: qwen},
	})
	if err != nil {
		t.Fatalf("NewReplicaDispatch(%s): %v", model, err)
	}
	return router, glm, qwen
}

func TestReplicaDispatchRoutesOnlyToWorkersHoldingItsModel(t *testing.T) {
	router, glm, qwen := glmQwenRouter(t, "glm-4.6")
	router.WithMembership(modelFleet(t, map[string][]string{
		"glm-w":  {"glm-4.6"},
		"qwen-w": {"qwen3-32b"},
	}))

	got := dispatchCounts(t, router, 6)
	if got["qwen-upstream"] != 0 {
		t.Fatalf("router for glm-4.6 dialed the qwen upstream %d time(s): %v", got["qwen-upstream"], got)
	}
	if got["glm-upstream"] != 6 {
		t.Fatalf("dispatch counts = %v, want all 6 on glm-upstream", got)
	}
	if c, _ := qwen.counts(); c != 0 {
		t.Fatalf("qwen planner Complete count = %d, want 0", c)
	}
	if c, _ := glm.counts(); c != 6 {
		t.Fatalf("glm planner Complete count = %d, want 6", c)
	}
}

func TestReplicaDispatchModelVerdictIsDistinctFromOutage(t *testing.T) {
	ctx := context.Background()

	t.Run("no worker holds the router model", func(t *testing.T) {
		router, glm, qwen := glmQwenRouter(t, "llama-3.1-70b")
		router.WithMembership(modelFleet(t, map[string][]string{
			"glm-w":  {"glm-4.6"},
			"qwen-w": {"qwen3-32b"},
		}))
		_, err := router.Complete(ctx, nil, nil)
		if !errors.Is(err, ErrNoWorkerForModel) {
			t.Fatalf("Complete err = %v, want ErrNoWorkerForModel", err)
		}
		if errors.Is(err, ErrNoHealthyWorker) {
			t.Fatalf("router merged the configuration verdict into the outage verdict: %v", err)
		}
		if c, _ := glm.counts(); c != 0 {
			t.Fatalf("glm planner dialed %d time(s) for an unheld model", c)
		}
		if c, _ := qwen.counts(); c != 0 {
			t.Fatalf("qwen planner dialed %d time(s) for an unheld model", c)
		}
	})

	t.Run("the holder is unhealthy fails open onto it", func(t *testing.T) {
		sp := newScriptedProbe()
		mem := NewFleetMembership(MembershipConfig{HealthyAfter: 1, UnhealthyAfter: 1, Probe: sp.probe})
		mustAdd(t, mem, WorkerSpec{ID: "glm-w", Endpoint: "glm-w", Models: []string{"glm-4.6"}})
		mustAdd(t, mem, WorkerSpec{ID: "qwen-w", Endpoint: "qwen-w", Models: []string{"qwen3-32b"}})
		mem.ProbeOnce(ctx)
		router, glm, qwen := glmQwenRouter(t, "glm-4.6")
		router.WithMembership(mem)

		sp.set("glm-w", false)
		mem.ProbeOnce(ctx)

		if _, err := router.Complete(ctx, nil, nil); err != nil {
			t.Fatalf("holder unhealthy: Complete err = %v, want fail-open success", err)
		}
		if c, _ := glm.counts(); c != 1 {
			t.Fatalf("glm planner dialed %d time(s), want 1 (fail-open)", c)
		}
		if c, _ := qwen.counts(); c != 0 {
			t.Fatalf("router fell through to the qwen upstream %d time(s)", c)
		}
	})

	t.Run("the holder is draining", func(t *testing.T) {
		sp := newScriptedProbe()
		mem := NewFleetMembership(MembershipConfig{HealthyAfter: 1, UnhealthyAfter: 1, Probe: sp.probe})
		mustAdd(t, mem, WorkerSpec{ID: "glm-w", Endpoint: "glm-w", Models: []string{"glm-4.6"}})
		mustAdd(t, mem, WorkerSpec{ID: "qwen-w", Endpoint: "qwen-w", Models: []string{"qwen3-32b"}})
		mem.ProbeOnce(ctx)
		router, _, qwen := glmQwenRouter(t, "glm-4.6")
		router.WithMembership(mem)

		if err := mem.Acquire("glm-w"); err != nil { // keeps the drain from removing it
			t.Fatalf("Acquire(glm-w): %v", err)
		}
		if err := mem.Drain("glm-w"); err != nil {
			t.Fatalf("Drain(glm-w): %v", err)
		}

		_, err := router.Complete(ctx, nil, nil)
		if !errors.Is(err, ErrNoHealthyWorker) {
			t.Fatalf("holder draining: Complete err = %v, want ErrNoHealthyWorker", err)
		}
		if errors.Is(err, ErrNoWorkerForModel) {
			t.Fatalf("an outage was typed as a configuration fault: %v", err)
		}
		if c, _ := qwen.counts(); c != 0 {
			t.Fatalf("router fell through to the qwen upstream %d time(s)", c)
		}
	})
}

func TestReplicaDispatchUnlabeledMembershipIsUnchanged(t *testing.T) {
	router, _, _ := glmQwenRouter(t, "fleet")
	router.WithMembership(modelFleet(t, map[string][]string{
		"glm-w":  nil,
		"qwen-w": nil,
	}))
	got := dispatchCounts(t, router, 4)
	if got["glm-upstream"] != 2 || got["qwen-upstream"] != 2 {
		t.Fatalf("unlabeled membership round-robin = %v, want 2 each", got)
	}
}

type pickFirstPolicy struct{ saw [][]string }

func (p *pickFirstPolicy) Pick(candidates []PlannerReplica, _ []string, _ func(string) int) (PlannerReplica, bool) {
	var names []string
	for _, c := range candidates {
		names = append(names, c.Name)
	}
	p.saw = append(p.saw, names)
	if len(candidates) == 0 {
		return PlannerReplica{}, false
	}
	return candidates[0], true
}

func TestReplicaDispatchPolicyPathIsModelFiltered(t *testing.T) {
	ctx := context.Background()
	holdings := map[string][]string{"glm-w": {"glm-4.6"}, "qwen-w": {"qwen3-32b"}}

	router, _, qwen := glmQwenRouter(t, "glm-4.6")
	pol := &pickFirstPolicy{}
	router.WithMembership(modelFleet(t, holdings)).WithPickPolicy(pol)
	if _, err := router.Complete(ctx, nil, nil); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if len(pol.saw) != 1 || len(pol.saw[0]) != 1 || pol.saw[0][0] != "glm-w" {
		t.Fatalf("policy saw candidates %v, want exactly [[glm-w]]", pol.saw)
	}
	if c, _ := qwen.counts(); c != 0 {
		t.Fatalf("policy path dialed the qwen upstream %d time(s)", c)
	}

	unheld, _, _ := glmQwenRouter(t, "llama-3.1-70b")
	pol2 := &pickFirstPolicy{}
	unheld.WithMembership(modelFleet(t, holdings)).WithPickPolicy(pol2)
	if _, err := unheld.Complete(ctx, nil, nil); !errors.Is(err, ErrNoWorkerForModel) {
		t.Fatalf("policy path unheld model: err = %v, want ErrNoWorkerForModel", err)
	}
	if len(pol2.saw) != 0 {
		t.Fatalf("policy was consulted %d time(s) for a model no worker holds", len(pol2.saw))
	}
}
