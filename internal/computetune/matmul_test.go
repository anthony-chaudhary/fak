package computetune

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestMatMulImplementationRunsComputeOperationAndDispatches(t *testing.T) {
	backend := compute.Pick("cpu-ref")
	inputs := func(Profile) (compute.Tensor, compute.Tensor, error) {
		weight := compute.NewF32(backend, []int{2, 3}, []float32{1, 0, 0, 0, 2, 0})
		input := compute.NewF32(backend, []int{3}, []float32{4, 5, 6})
		return weight, input, nil
	}
	fallback := MatMulImplementation{CandidateID: "cpu-ref", Backend: backend, Inputs: inputs}
	selected := MatMulImplementation{CandidateID: "cpu-selected", Backend: backend, Inputs: inputs}
	p := profile(1, 2, 3)
	manifest, err := NewManifest([]Entry{{Profile: p, CandidateID: selected.ID()}})
	if err != nil {
		t.Fatal(err)
	}

	got, id, err := DispatchMatMul(context.Background(), p, manifest, map[string]Candidate{selected.ID(): selected}, fallback)
	if err != nil {
		t.Fatal(err)
	}
	if id != selected.ID() || !reflect.DeepEqual(got, []float32{4, 10}) {
		t.Fatalf("real MatMul dispatch got=%v id=%q", got, id)
	}
}

func TestMatMulImplementationTuneAuditedVariesInputsPerTrial(t *testing.T) {
	backend := compute.Pick("cpu-ref")
	weight := compute.NewF32(backend, []int{2, 3}, []float32{1, 0, 0, 0, 2, 0})
	input := compute.NewF32(backend, []int{3}, []float32{4, 5, 6})
	inputs := func(Profile) (compute.Tensor, compute.Tensor, error) {
		return weight, input, nil
	}
	ref := MatMulImplementation{CandidateID: "ref", Backend: backend, Inputs: inputs}
	honest := MatMulImplementation{CandidateID: "honest", Backend: backend, Inputs: inputs}
	// Static cache returns the unperturbed trial-0 output regardless of TrialSpec.
	staticCached := fakeCandidate{
		id: "static-cached",
		result: func(Profile) ([]float32, error) {
			return []float32{4, 10}, nil
		},
	}
	measure := func(ctx context.Context, c Candidate, p Profile) (time.Duration, []float32, error) {
		out, err := c.Run(ctx, p)
		if err != nil {
			return 0, nil, err
		}
		if c.ID() == "honest" {
			return 2 * time.Microsecond, out, nil
		}
		if c.ID() == "static-cached" {
			return time.Microsecond, out, nil
		}
		return 10 * time.Microsecond, out, nil
	}
	p := profile(1, 2, 3)
	pol := Policy{Warmup: 1, Repeats: 3, Statistic: "median", TimerDomain: "host-monotonic", FallbackCandidate: "ref"}
	m, rep, err := TuneAudited(context.Background(), []Profile{p}, []Candidate{ref, honest, staticCached}, ref, nil, measure, pol)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := m.Lookup(p); got != "honest" {
		t.Fatalf("selected %q, want honest", got)
	}
	if sc := resultByID(rep.Profiles[0].Candidates, "static-cached"); sc == nil || sc.Correct || !strings.Contains(sc.RefusalReason, "mismatch") {
		t.Fatalf("static-cached must fail TuneAudited varied trials, got %+v", sc)
	}
}
