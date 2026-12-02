package model

import (
	"context"
	"errors"
	"math"
	"reflect"
	"sync"
	"testing"
)

// fak-test:runtime medium est=8s lane=default
func TestV41ColdCohortParityAndLayerOrder(t *testing.T) {
	t.Setenv(v41StepBatchEnv, "0")
	for _, prompts := range [][][]int{
		{{1, 2, 3}},
		{{1, 2}, {1, 3, 4}},
		{{1}, {1, 3}, {1, 4, 5, 6}},
		{{1, 2}, {1, 3, 4}, {1, 5, 6, 7}, {1, 7, 2, 3, 4}},
	} {
		m := v41CompressorTestFixtureIndex(t, 128)
		owner := &sync.Mutex{}
		backend := newExecutionOwnerTestBackend(owner)
		lanes := make([]V41ColdPrefillLane, len(prompts))
		refs := make([]*Session, len(prompts))
		type visit struct{ lane, layer int }
		var visits []visit
		for i, prompt := range prompts {
			s := v41DenseTestSession(t, m, backend)
			ref := v41DenseTestSession(t, m, backend)
			t.Cleanup(s.Close)
			t.Cleanup(ref.Close)
			state := s.v41State()
			project := state.denseProjection()
			lane := i
			state.setDenseProjection(func(layer int, leaf string, x []float32, out, in, n int) ([]float32, v41DenseProjectionOutcome, error) {
				if leaf == "attn.wq_a.weight" {
					visits = append(visits, visit{lane: lane, layer: layer})
				}
				return project(layer, leaf, x, out, in, n)
			})
			lanes[i] = V41ColdPrefillLane{ID: uint64(100 + i), Context: context.Background(), Session: s, IDs: append([]int(nil), prompt...)}
			refs[i] = ref
		}
		got, err := m.PrefillV41ColdCohort(lanes)
		if err != nil || !got.Selected || len(got.Lanes) != len(prompts) {
			t.Fatalf("lanes=%d selected=%v err=%v", len(prompts), got.Selected, err)
		}
		wantVisits := make([]visit, 0, len(prompts)*m.Cfg.NumLayers)
		for layer := 0; layer < m.Cfg.NumLayers; layer++ {
			for lane := range prompts {
				wantVisits = append(wantVisits, visit{lane: lane, layer: layer})
			}
		}
		if !reflect.DeepEqual(visits, wantVisits) {
			t.Fatalf("visits=%v want layer-major %v", visits, wantVisits)
		}
		for i, prompt := range prompts {
			want := refs[i].Prefill(prompt)
			lane := got.Lanes[i]
			if lane.ID != lanes[i].ID || lane.Err != nil || !lane.Committed || !reflect.DeepEqual(lane.Logits, want) {
				t.Fatalf("lane %d result differs: %+v", i, lane)
			}
			if !reflect.DeepEqual(captureV41ForwardSnapshot(lanes[i].Session.v41Forward), captureV41ForwardSnapshot(refs[i].v41Forward)) {
				t.Fatalf("lane %d cold state differs", i)
			}
			next := (prompt[len(prompt)-1] + 13) % m.Cfg.VocabSize
			if a, b := lanes[i].Session.Step(next), refs[i].Step(next); !reflect.DeepEqual(a, b) {
				t.Fatalf("lane %d next-step logits differ", i)
			}
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41ColdCohortPreselectionAndCancellation(t *testing.T) {
	t.Setenv(v41StepBatchEnv, "0")
	m := v41CompressorTestFixtureIndex(t, 128)
	owner := &sync.Mutex{}
	backend := newExecutionOwnerTestBackend(owner)
	s := v41DenseTestSession(t, m, backend)
	t.Cleanup(s.Close)
	beforeCalls := backend.calls.Load()
	bad := []V41ColdPrefillLane{{ID: 1, Session: s, IDs: []int{1}}, {ID: 1, Session: s, IDs: []int{2}}}
	got, err := m.PrefillV41ColdCohort(bad)
	if !errors.Is(err, ErrV41BatchUnavailable) || got.Selected || s.v41Forward != nil || backend.calls.Load() != beforeCalls {
		t.Fatalf("preselection touched execution: result=%+v err=%v calls=%d/%d", got, err, backend.calls.Load(), beforeCalls)
	}

	cancelled := v41DenseTestSession(t, m, backend)
	live := v41DenseTestSession(t, m, backend)
	t.Cleanup(cancelled.Close)
	t.Cleanup(live.Close)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	got, err = m.PrefillV41ColdCohort([]V41ColdPrefillLane{
		{ID: 2, Context: ctx, Session: cancelled, IDs: []int{1, 2}},
		{ID: 3, Session: live, IDs: []int{1, 3}},
	})
	if err != nil || !got.Selected || !errors.Is(got.Lanes[0].Err, context.Canceled) || got.Lanes[0].Committed || cancelled.v41Forward != nil || !got.Lanes[1].Committed {
		t.Fatalf("cancellation result=%+v err=%v", got, err)
	}
	for _, value := range got.Lanes[1].Logits {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatal("live lane returned non-finite logits")
		}
	}
}

// fak-test:runtime fast est=2s lane=default
func TestV41ColdCohortCancellationAfterFinalLayerRollsBackBeforeHead(t *testing.T) {
	t.Setenv(v41StepBatchEnv, "0")
	m := v41CompressorTestFixtureIndex(t, 128)
	owner := &sync.Mutex{}
	backend := newExecutionOwnerTestBackend(owner)
	cancelled := v41DenseTestSession(t, m, backend)
	live := v41DenseTestSession(t, m, backend)
	t.Cleanup(cancelled.Close)
	t.Cleanup(live.Close)
	ctx, cancel := context.WithCancel(context.Background())
	state := cancelled.v41State()
	project := state.denseProjection()
	state.setDenseProjection(func(layer int, leaf string, x []float32, out, in, n int) ([]float32, v41DenseProjectionOutcome, error) {
		result, outcome, err := project(layer, leaf, x, out, in, n)
		if layer == m.Cfg.NumLayers-1 && leaf == "attn.wq_a.weight" {
			cancel()
		}
		return result, outcome, err
	})
	got, err := m.PrefillV41ColdCohort([]V41ColdPrefillLane{
		{ID: 1, Context: ctx, Session: cancelled, IDs: []int{1, 2, 3}},
		{ID: 2, Session: live, IDs: []int{1, 3, 4}},
	})
	if err != nil || !got.Selected || !errors.Is(got.Lanes[0].Err, context.Canceled) || got.Lanes[0].Committed ||
		len(cancelled.v41State().history) != 0 || len(cancelled.v41State().layers) != 0 || !got.Lanes[1].Committed {
		t.Fatalf("post-layer cancellation crossed commit: result=%+v err=%v history=%v layers=%d", got, err, cancelled.v41State().history, len(cancelled.v41State().layers))
	}
}
