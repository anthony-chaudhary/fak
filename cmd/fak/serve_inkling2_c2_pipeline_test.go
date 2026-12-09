package main

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
)

func TestServeInkling2C2AdmissionDispatchesImmediatelyWhenInflightReached(t *testing.T) {
	clk := newFakeInkling2Clock()
	var inflight atomic.Int64
	inflight.Store(2)
	adm := inkling2Admission{gap: 80 * time.Millisecond, maxWait: 100 * time.Millisecond, max: 8, clock: clk}
	queue := make(chan *inkling2QueuedRequest, 4)
	r1 := &inkling2QueuedRequest{ctx: context.Background(), done: make(chan inkling2QueuedResult, 1)}
	r2 := &inkling2QueuedRequest{ctx: context.Background(), done: make(chan inkling2QueuedResult, 1)}
	gotCh := make(chan []*inkling2QueuedRequest, 1)
	go func() {
		gotCh <- adm.collectInflight(r1, queue, inflight.Load)
	}()
	if d := clk.waitArmed(t); d != 80*time.Millisecond {
		t.Fatalf("first wait armed %s, want 80ms", d)
	}
	queue <- r2
	got := <-gotCh
	if len(got) != 2 || got[0] != r1 || got[1] != r2 {
		t.Fatalf("got %d rows, want [r1 r2]", len(got))
	}
	if len(clk.armed) != 0 {
		t.Fatalf("armed %d extra timers after inflight target reached, want 0", len(clk.armed))
	}
}

func TestServeInkling2C2AsyncRowSinkZeroBubbleAndCancelSafe(t *testing.T) {
	adm := inkling2Admission{gap: 80 * time.Millisecond, maxWait: 100 * time.Millisecond, max: 2, clock: inkling2RealClock{}}
	blockEmit := make(chan struct{})
	pushed := make(chan struct{})
	e := newInkling2LoopBatchEngineWith(
		func(context.Context, []int, int, map[int]bool, func(int) bool) (agent.Inkling2LoopGeneration, error) {
			t.Error("C=2 must not run scalar")
			return agent.Inkling2LoopGeneration{}, nil
		},
		func(reqs []ggufload.Inkling2LoopBatchRequest) ([]ggufload.Inkling2LoopBatchResult, error) {
			for tok := 1; tok <= 4; tok++ {
				for _, r := range reqs {
					r.Emit(r.Prompt[0]*100 + tok)
				}
			}
			close(pushed)
			out := make([]ggufload.Inkling2LoopBatchResult, len(reqs))
			for i := range reqs {
				out[i] = ggufload.Inkling2LoopBatchResult{Generated: 4}
			}
			return out, nil
		},
		adm, 4096)
	e.asyncEmit = true
	go e.run()
	t.Cleanup(func() { _ = e.Close() })

	var mu [2]sync.Mutex
	var got [2][]int
	var wg sync.WaitGroup
	for i := range 2 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			gen, err := e.Generate(context.Background(), []int{idx + 1}, 4, nil, func(id int) bool {
				<-blockEmit
				mu[idx].Lock()
				got[idx] = append(got[idx], id)
				mu[idx].Unlock()
				return true
			})
			if err != nil || gen.Generated != 4 {
				t.Errorf("row %d: gen=%+v err=%v", idx, gen, err)
			}
		}(i)
	}
	select {
	case <-pushed:
	case <-time.After(5 * time.Second):
		t.Fatal("async emit blocked worker before emit unblocked")
	}
	close(blockEmit)
	wg.Wait()
	want0 := []int{101, 102, 103, 104}
	want1 := []int{201, 202, 203, 204}
	if !reflect.DeepEqual(got[0], want0) || !reflect.DeepEqual(got[1], want1) {
		t.Fatalf("got[0]=%v got[1]=%v, want %v and %v", got[0], got[1], want0, want1)
	}

	release := make(chan struct{})
	cohortDone := make(chan struct{})
	e2 := pairEngine(t, func(reqs []ggufload.Inkling2LoopBatchRequest) ([]ggufload.Inkling2LoopBatchResult, error) {
		defer close(cohortDone)
		<-release
		out := make([]ggufload.Inkling2LoopBatchResult, len(reqs))
		for i, r := range reqs {
			if r.Emit(7) {
				out[i].Generated = 1
			}
		}
		return out, nil
	})
	e2.asyncEmit = true
	ctx, cancel := context.WithCancel(context.Background())
	var cmu sync.Mutex
	returned, lateEmit := false, false
	cancelled := make(chan error, 1)
	go func() {
		_, err := e2.Generate(ctx, []int{1}, 1, nil, func(int) bool {
			cmu.Lock()
			defer cmu.Unlock()
			lateEmit = returned
			return true
		})
		cmu.Lock()
		returned = true
		cmu.Unlock()
		cancelled <- err
	}()
	other := make(chan agent.Inkling2LoopGeneration, 1)
	go func() {
		gen, _ := e2.Generate(context.Background(), []int{2}, 1, nil, func(int) bool { return true })
		other <- gen
	}()
	for e2.batchGroups.Load() == 0 {
		time.Sleep(time.Millisecond)
	}
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled err=%v", err)
	}
	close(release)
	<-cohortDone
	<-other
	cmu.Lock()
	defer cmu.Unlock()
	if lateEmit {
		t.Fatal("async emit invoked after caller returned")
	}
}

func TestServeInkling2CUDAPrefillDefaultsInheritKVAndEnableC2Controls(t *testing.T) {
	dev := testInkling2CUDA{w4a4: true}
	for _, kv := range []string{"nvfp4", "fp8", "f16"} {
		env := inkling2EnvLookup(map[string]string{"FAK_INKLING2_COHORT_PREFILL_KV": kv})
		if !inkling2CUDAPrefillReady(dev, env) {
			t.Fatalf("inkling2CUDAPrefillReady rejected FAK_INKLING2_COHORT_PREFILL_KV=%s", kv)
		}
	}
	nvEnv := inkling2CUDAPrefillDefaults(inkling2EnvLookup(map[string]string{"FAK_INKLING2_KV": "nvfp4"}))
	if got, _ := nvEnv("FAK_INKLING2_BATCH_KV"); got != "nvfp4" {
		t.Fatalf("FAK_INKLING2_BATCH_KV=%q, want nvfp4 inherited from FAK_INKLING2_KV", got)
	}
	if got, _ := nvEnv("FAK_INKLING2_COHORT_PREFILL_KV"); got != "nvfp4" {
		t.Fatalf("FAK_INKLING2_COHORT_PREFILL_KV=%q, want nvfp4 inherited from FAK_INKLING2_KV", got)
	}
	if got, _ := nvEnv("FAK_INKLING2_SPEC_CONTENDED_COHORT"); got != "1" {
		t.Fatalf("FAK_INKLING2_SPEC_CONTENDED_COHORT=%q, want 1", got)
	}
	if got, _ := nvEnv("FAK_INKLING2_COHORT_SHARED_PREFIX"); got != "64" {
		t.Fatalf("FAK_INKLING2_COHORT_SHARED_PREFIX=%q, want 64", got)
	}
	explicit := inkling2CUDAPrefillDefaults(inkling2EnvLookup(map[string]string{
		"FAK_INKLING2_KV":                    "nvfp4",
		"FAK_INKLING2_BATCH_KV":              "f16",
		"FAK_INKLING2_SPEC_CONTENDED_COHORT": "0",
		"FAK_INKLING2_COHORT_SHARED_PREFIX":  "0",
	}))
	if got, _ := explicit("FAK_INKLING2_BATCH_KV"); got != "f16" {
		t.Fatalf("explicit FAK_INKLING2_BATCH_KV=%q, want f16", got)
	}
	if got, _ := explicit("FAK_INKLING2_SPEC_CONTENDED_COHORT"); got != "0" {
		t.Fatalf("explicit FAK_INKLING2_SPEC_CONTENDED_COHORT=%q, want 0", got)
	}
	if got, _ := explicit("FAK_INKLING2_COHORT_SHARED_PREFIX"); got != "0" {
		t.Fatalf("explicit FAK_INKLING2_COHORT_SHARED_PREFIX=%q, want 0", got)
	}
}

func TestServeInkling2BatchSpecWiringAndStats(t *testing.T) {
	e := newInkling2LoopBatchEngineWith(nil, nil, testInkling2Admission(inkling2RealClock{}), 4096)
	var wired *ggufload.Inkling2ServeSpec
	e.cohortsSetServeSpec = func(s *ggufload.Inkling2ServeSpec) { wired = s }
	e.cohortsSpecStats = func() ggufload.Inkling2SpecStats {
		return ggufload.Inkling2SpecStats{Verifies: 10, Drafted: 40, Accepted: 32}
	}
	if e.setServeSpec(nil) {
		t.Fatal("nil spec must not wire")
	}
	if wired != nil || e.batchSpecActive {
		t.Fatal("nil spec mutated state")
	}
	stats := e.BatchSpecStats()
	if stats.Verifies != 10 || stats.Drafted != 40 || stats.Accepted != 32 {
		t.Fatalf("BatchSpecStats=%+v, want verifies=10 drafted=40 accepted=32", stats)
	}
	spec := &ggufload.Inkling2ServeSpec{}
	if e.setServeSpec(spec) {
		t.Fatal("inactive spec must not wire")
	}
}
