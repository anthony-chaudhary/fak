package gateway

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

type modelRecordingPlanner struct {
	model string
	calls int
}

func (p *modelRecordingPlanner) Model() string { return p.model }

func (p *modelRecordingPlanner) Complete(_ context.Context, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	p.calls++
	return &agent.Completion{Message: agent.Message{Role: "assistant", Content: p.model}}, nil
}

func TestReplicaDispatchBindsAdmissionToRequestModel(t *testing.T) {
	pA := &modelRecordingPlanner{model: "model-a"}
	pB := &modelRecordingPlanner{model: "model-b"}
	dispatch, err := NewReplicaDispatch("model-a", []PlannerReplica{
		{Name: "w-a", Planner: pA},
		{Name: "w-b", Planner: pB},
	})
	if err != nil {
		t.Fatalf("NewReplicaDispatch: %v", err)
	}
	fm := NewFleetMembership(MembershipConfig{
		HealthyAfter:   1,
		UnhealthyAfter: 1,
		Probe:          func(context.Context, WorkerSpec) bool { return true },
	})
	if err := fm.Add(WorkerSpec{ID: "w-a", Endpoint: "w-a", Models: []string{"model-a"}}); err != nil {
		t.Fatalf("Add w-a: %v", err)
	}
	if err := fm.Add(WorkerSpec{ID: "w-b", Endpoint: "w-b", Models: []string{"model-b"}}); err != nil {
		t.Fatalf("Add w-b: %v", err)
	}
	dispatch.WithMembership(fm)
	fm.ProbeOnce(context.Background())

	comp, err := dispatch.Complete(context.Background(), []agent.Message{{Role: "user", Content: "hi"}}, nil, agent.WithModel("model-b"))
	if err != nil {
		t.Fatalf("Complete(model-b): %v", err)
	}
	if comp.Message.Content != "model-b" || pB.calls != 1 || pA.calls != 0 {
		t.Fatalf("unexpected routing: content=%q pA=%d pB=%d", comp.Message.Content, pA.calls, pB.calls)
	}

	if _, err := dispatch.Complete(context.Background(), []agent.Message{{Role: "user", Content: "hi"}}, nil, agent.WithModel("model-c")); !errors.Is(err, ErrNoWorkerForModel) {
		t.Fatalf("Complete(model-c): got %v, want ErrNoWorkerForModel", err)
	}
}
