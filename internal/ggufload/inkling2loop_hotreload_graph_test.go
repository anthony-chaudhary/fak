package ggufload

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestInkling2ResidentHotReloadGraphInvalidation(t *testing.T) {
	d := newFakeInk2GraphCohort()
	draft := &ink2DeviceDraft{ready: true, graphGen: compute.CUDAHotReloadGraphGeneration()}
	s := &inkling2Resident{
		dev:         d,
		graph:       true,
		graphReady:  true,
		graphGen:    compute.CUDAHotReloadGraphGeneration(),
		verifyReady: true,
		keepReady:   true,
		draft:       draft,
	}
	s.tailReady[2] = true
	s.tailKeepReady[2] = true

	s.syncHotReloadGraphGen()
	if !s.graphReady || !s.verifyReady || !s.keepReady || !s.tailReady[2] || !s.tailKeepReady[2] || !draft.ready {
		t.Fatal("syncHotReloadGraphGen invalidated captures when generation did not change")
	}
	if d.graphResets != 0 {
		t.Fatalf("graphResets = %d, want 0 without generation change", d.graphResets)
	}

	bumped, undo := compute.BumpCUDAHotReloadGraphGenerationForTest()
	defer undo()

	s.syncHotReloadGraphGen()
	if s.graphReady || s.verifyReady || s.keepReady || s.tailReady[2] || s.tailKeepReady[2] || draft.ready {
		t.Fatalf("captures remained ready after hot-reload generation bump: graph=%v verify=%v keep=%v tail=%v tailKeep=%v draft=%v",
			s.graphReady, s.verifyReady, s.keepReady, s.tailReady[2], s.tailKeepReady[2], draft.ready)
	}
	if s.graphGen != bumped {
		t.Fatalf("graphGen = %d, want %d", s.graphGen, bumped)
	}
	if d.graphResets != 1 {
		t.Fatalf("graphResets = %d, want 1 after generation bump", d.graphResets)
	}
}

func TestInkling2BatchHotReloadGraphRecapture(t *testing.T) {
	t.Setenv("FAK_INKLING2_COHORT_PREFILL", "1")
	t.Setenv("FAK_INKLING2_GRAPH", "1")
	t.Setenv("FAK_INKLING2_BATCH_GRAPH", "1")
	t.Setenv("FAK_INKLING2_BATCH_PREFIX_CACHE_MIB", "64")
	d := newFakeInk2GraphCohort()
	bt := NewInkling2LoopCohorts(fakeInk2CohortModel(), d)
	if _, err := bt.UsePrefixStore(func(k string) (string, bool) {
		if k == "FAK_INKLING2_BATCH_PREFIX_CACHE_MIB" {
			return "64", true
		}
		return "", false
	}); err != nil {
		t.Fatal(err)
	}
	defer bt.Close()

	req := []Inkling2LoopBatchRequest{
		{Prompt: make([]int, 8), MaxTokens: 6, Emit: func(int) bool { return true }},
	}
	if _, err := bt.Generate(req); err != nil {
		t.Fatal(err)
	}
	if !bt.b.graphReady {
		t.Fatal("expected graphReady=true after first cohort")
	}
	if d.graphBegins != 1 || d.graphEnds != 1 {
		t.Fatalf("after 1st cohort: begins=%d ends=%d, want (1,1)", d.graphBegins, d.graphEnds)
	}

	bumped, undo := compute.BumpCUDAHotReloadGraphGenerationForTest()
	defer undo()

	if _, err := bt.Generate(req); err != nil {
		t.Fatal(err)
	}
	if !bt.b.graphReady {
		t.Fatal("expected graphReady=true after recapture on bumped generation")
	}
	if bt.b.graphGen != bumped {
		t.Fatalf("bt.b.graphGen = %d, want %d", bt.b.graphGen, bumped)
	}
	if d.graphBegins != 2 || d.graphEnds != 2 {
		t.Fatalf("after hot-reload bump: begins=%d ends=%d, want (2,2)", d.graphBegins, d.graphEnds)
	}
}
