package modelengine

import (
	"context"
	"slices"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=2s
func TestNativeSchedPrefixCohortPartitionAndRouting(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())

	sharedA := []int{11, 12, 13, 14, 15, 16, 17, 18}
	sharedB := []int{21, 22, 23, 24, 25, 26, 27, 28}
	prompts := map[string][]int{
		"a1": append(append([]int(nil), sharedA...), 101),
		"a2": append(append([]int(nil), sharedA...), 102),
		"b1": append(append([]int(nil), sharedB...), 201),
		"b2": append(append([]int(nil), sharedB...), 202),
		"b3": append(append([]int(nil), sharedB...), 203),
		"s1": {91, 92, 93, 94, 95, 96, 97, 98, 99},
	}

	var (
		mu             sync.Mutex
		cascadeBatches [][]*model.Session
		cascadePrefs   [][]int
		serialSessions []*model.Session
	)

	s := newNativeSchedulerWithPrefixCohorts(m, prefixDedupPlainPrepare(prompts), PrefixCohortSchedulerConfig{
		Enabled:         true,
		MinCohortSize:   2,
		MinPrefixTokens: 8,
		CascadeStepBatch: func(bs *model.BatchSession, ids []int, sharedPrefix []int) [][]float32 {
			mu.Lock()
			cascadeBatches = append(cascadeBatches, append([]*model.Session(nil), bs.Seqs...))
			cascadePrefs = append(cascadePrefs, append([]int(nil), sharedPrefix...))
			mu.Unlock()
			return bs.StepBatch(ids)
		},
	})
	gen := s.fwd.Load()
	origStep := gen.Impl.Step
	s.prefixCohortState().mu.Lock()
	s.prefixCohortState().base.Step = func(sess *model.Session, id int) []float32 {
		mu.Lock()
		serialSessions = append(serialSessions, sess)
		mu.Unlock()
		return origStep(sess, id)
	}
	s.prefixCohortState().mu.Unlock()

	nativeSchedulerBeginManualDrain(t, s)
	defer nativeSchedulerEndManualDrain(s)

	names := []string{"a1", "a2", "b1", "b2", "b3", "s1"}
	lanes := make([]*schedLane, len(names))
	for i, name := range names {
		req, err := s.Admit(context.Background(), inlineCall(name, `{}`))
		if err != nil {
			t.Fatalf("admit %s: %v", name, err)
		}
		lanes[i] = req.(*schedLane)
	}

	part := s.PartitionActiveLanes(lanes)
	if len(part.Cohorts) != 2 || len(part.SingletonIndices) != 1 {
		t.Fatalf("partition = %d cohorts, %d singletons; want 2, 1", len(part.Cohorts), len(part.SingletonIndices))
	}

	outs := prefixDedupDrainAll(t, s, lanes...)
	for i, ln := range lanes {
		if len(outs[i]) != genTokens {
			t.Fatalf("lane %s emitted %d tokens, want %d", names[i], len(outs[i]), genTokens)
		}
		res, err := ln.Result()
		if err != nil || res == nil || res.Status != abi.StatusOK {
			t.Fatalf("lane %s result = %+v err = %v, want OK", names[i], res, err)
		}
	}

	stats := s.PrefixCohortStats()
	if !stats.Enabled {
		t.Fatal("expected prefix cohort routing enabled")
	}
	if stats.CrossCohortLeakageErrors != 0 {
		t.Fatalf("cross-cohort leakage errors = %d, want 0", stats.CrossCohortLeakageErrors)
	}
	if stats.CascadeCohortsDispatched == 0 || stats.StandardDecodeLanesDispatched == 0 {
		t.Fatalf("stats = %+v, expected both cascade cohorts and standard decode lanes", stats)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(cascadeBatches) == 0 || len(serialSessions) == 0 {
		t.Fatalf("expected both cascade batches (%d) and serial singleton steps (%d)", len(cascadeBatches), len(serialSessions))
	}
	for i, pref := range cascadePrefs {
		if !slices.Equal(pref, sharedA) && !slices.Equal(pref, sharedB) {
			t.Fatalf("cascade batch %d had unexpected shared prefix %v", i, pref)
		}
	}
}

// fak-test:runtime fast est=2s
func TestNativeSchedPrefixCohortZeroLeakageAcrossSteps(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())

	prefX := []int{1, 2, 3, 4, 5, 6}
	prefY := []int{7, 8, 9, 10, 11, 12}
	prompts := map[string][]int{
		"x1": append(append([]int(nil), prefX...), 100),
		"x2": append(append([]int(nil), prefX...), 101),
		"y1": append(append([]int(nil), prefY...), 200),
		"y2": append(append([]int(nil), prefY...), 201),
	}

	var (
		mu       sync.Mutex
		sawMixed bool
	)
	s := newNativeSchedulerWithPrefixCohorts(m, prefixDedupPlainPrepare(prompts), PrefixCohortSchedulerConfig{
		Enabled:         true,
		MinCohortSize:   2,
		MinPrefixTokens: 4,
		CascadeStepBatch: func(bs *model.BatchSession, ids []int, sharedPrefix []int) [][]float32 {
			mu.Lock()
			if len(bs.Seqs) != 2 {
				sawMixed = true
			}
			mu.Unlock()
			return bs.StepBatch(ids)
		},
	})

	nativeSchedulerBeginManualDrain(t, s)
	defer nativeSchedulerEndManualDrain(s)

	names := []string{"x1", "y1", "x2", "y2"}
	lanes := make([]*schedLane, len(names))
	for i, name := range names {
		req, err := s.Admit(context.Background(), inlineCall(name, `{}`))
		if err != nil {
			t.Fatalf("admit %s: %v", name, err)
		}
		lanes[i] = req.(*schedLane)
	}

	outs := prefixDedupDrainAll(t, s, lanes...)
	for i, ln := range lanes {
		if len(outs[i]) != genTokens {
			t.Fatalf("lane %s emitted %d tokens, want %d", names[i], len(outs[i]), genTokens)
		}
		res, err := ln.Result()
		if err != nil || res == nil || res.Status != abi.StatusOK {
			t.Fatalf("lane %s result = %+v err = %v", names[i], res, err)
		}
	}

	mu.Lock()
	mixed := sawMixed
	mu.Unlock()
	if mixed {
		t.Fatal("detected cross-cohort leakage in CascadeStepBatch")
	}

	stats := s.PrefixCohortStats()
	if stats.CrossCohortLeakageErrors != 0 {
		t.Fatalf("cross-cohort leakage errors = %d, want 0", stats.CrossCohortLeakageErrors)
	}
	if stats.CascadeCohortsDispatched < 2 {
		t.Fatalf("expected at least 2 cascade cohorts dispatched, got %+v", stats)
	}
}

// fak-test:runtime fast est=2s
func TestNativeSchedPrefixCohortDynamicReconfigure(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	prompts := map[string][]int{
		"p1": {1, 2, 3, 4, 10},
		"p2": {1, 2, 3, 4, 20},
		"p3": {1, 2, 3, 4, 30},
	}
	s := newNativeScheduler(m, prefixDedupPlainPrepare(prompts))
	if err := s.ConfigurePrefixCohort(PrefixCohortSchedulerConfig{
		Enabled:         true,
		MinCohortSize:   2,
		MinPrefixTokens: 4,
	}); err != nil {
		t.Fatalf("ConfigurePrefixCohort: %v", err)
	}
	nativeSchedulerBeginManualDrain(t, s)
	defer nativeSchedulerEndManualDrain(s)

	var lanes []*schedLane
	for _, name := range []string{"p1", "p2", "p3"} {
		req, err := s.Admit(context.Background(), inlineCall(name, `{}`))
		if err != nil {
			t.Fatalf("admit %s: %v", name, err)
		}
		lanes = append(lanes, req.(*schedLane))
	}
	part := s.PartitionActiveLanes(lanes)
	if err := ctxmmu.VerifyNoCrossCohortLeakage([]ctxmmu.PrefixCohortRequest{
		{ID: lanes[0].seqNo, Tokens: lanes[0].prompt},
		{ID: lanes[1].seqNo, Tokens: lanes[1].prompt},
		{ID: lanes[2].seqNo, Tokens: lanes[2].prompt},
	}, part); err != nil {
		t.Fatalf("VerifyNoCrossCohortLeakage: %v", err)
	}
	if len(part.Cohorts) != 1 || len(part.Cohorts[0].Indices) != 3 {
		t.Fatalf("expected 1 cohort of 3, got %+v", part)
	}

	outs := prefixDedupDrainAll(t, s, lanes...)
	for i := range lanes {
		if len(outs[i]) != genTokens {
			t.Fatalf("lane %d emitted %d tokens, want %d", i, len(outs[i]), genTokens)
		}
	}
	if err := s.ConfigurePrefixCohort(PrefixCohortSchedulerConfig{Enabled: false}); err != nil {
		t.Fatalf("disable ConfigurePrefixCohort: %v", err)
	}
	if s.PrefixCohortStats().Enabled {
		t.Fatal("expected Enabled=false after disable")
	}
}
