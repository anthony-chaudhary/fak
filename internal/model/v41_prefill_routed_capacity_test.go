package model

// CPU witnesses for the enable-blockers of the fused routed-prefill driver. A capacity refusal from the
// backend (ring full, blob over a slot, window beyond the prepared tokens) is a counted fallback, not a
// forward error. Every staged handle is released on every path, including a refused run and a prefetch
// that never computed. The fake records events in order; no device is used.

import (
	"errors"
	"fmt"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41CapFake adds capacity refusals to the host-only fake: stageErr fails every stage, capErr fails every run.
type v41CapFake struct {
	v41FusedFake
	stageErr error
	capErr   error
}

func (f *v41CapFake) V41PrefillRoutedStage(blob []byte) (any, error) {
	if f.stageErr != nil {
		return nil, f.stageErr
	}
	return f.v41FusedFake.V41PrefillRoutedStage(blob)
}

func (f *v41CapFake) V41PrefillRoutedRun(handle any, dt compute.Dtype, H, I, T, E int, x []float32, groups compute.V41RoutedGroups, limit float32) ([]float32, error) {
	if f.capErr != nil {
		f.events = append(f.events, "run:refused")
		return nil, f.capErr
	}
	return f.v41FusedFake.V41PrefillRoutedRun(handle, dt, H, I, T, E, x, groups, limit)
}

func v41CapPlan(t *testing.T, seq int) v41PrefillRoutedLayerPlan {
	t.Helper()
	groups, err := v41PrefillRoutedGroups(v41HookPicks(), 4)
	if err != nil {
		t.Fatalf("groups: %v", err)
	}
	return v41PrefillRoutedLayerPlan{
		Layer:  1,
		Dtype:  compute.IQ2_XXS,
		H:      8,
		I:      8,
		E:      4,
		Groups: groups,
		Blob:   make([]byte, len(groups.Experts)),
		X:      v41HookRows(seq, 8),
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedStageCapacityIsCountedFallback(t *testing.T) {
	fake := &v41CapFake{
		v41FusedFake: v41FusedFake{qualified: true},
		stageErr:     fmt.Errorf("%w: ring full", compute.ErrV41PrefillCapacity),
	}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 2048)
	out, handled, err := pipe.compute(v41CapPlan(t, 3))
	if err != nil || handled || out != nil {
		t.Fatalf("stage capacity must decline without error: handled=%v err=%v", handled, err)
	}
	if stats.Fallbacks[v41PrefillReasonCapacity] != 1 {
		t.Fatalf("capacity fallback not counted: %v", stats.Fallbacks)
	}
	if len(fake.events) != 0 || len(pipe.inFlight) != 0 {
		t.Fatalf("nothing may be staged or left in flight: events=%v inFlight=%d", fake.events, len(pipe.inFlight))
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedRunCapacityReleasesHandleAndDeclines(t *testing.T) {
	fake := &v41CapFake{
		v41FusedFake: v41FusedFake{qualified: true},
		capErr:       fmt.Errorf("%w: window exceeds prepared tokens", compute.ErrV41PrefillCapacity),
	}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 2048)
	out, handled, err := pipe.compute(v41CapPlan(t, 3))
	if err != nil || handled || out != nil {
		t.Fatalf("run capacity must decline without error: handled=%v err=%v", handled, err)
	}
	if stats.Fallbacks[v41PrefillReasonCapacity] != 1 {
		t.Fatalf("capacity fallback not counted: %v", stats.Fallbacks)
	}
	if len(pipe.inFlight) != 0 {
		t.Fatalf("handle still in flight after capacity decline")
	}
	if last := fake.events[len(fake.events)-1]; last != "release:1" {
		t.Fatalf("staged handle must be released on capacity decline, events=%v", fake.events)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedPrefetchCapacityIsNotAnError(t *testing.T) {
	fake := &v41CapFake{
		v41FusedFake: v41FusedFake{qualified: true},
		stageErr:     fmt.Errorf("%w: both slots held", compute.ErrV41PrefillCapacity),
	}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 2048)
	if err := pipe.prefetch(2, []byte{1, 2, 3}); err != nil {
		t.Fatalf("prefetch capacity must be a counted fallback, got %v", err)
	}
	if stats.Fallbacks[v41PrefillReasonCapacity] != 1 || stats.Prefetches != 0 {
		t.Fatalf("prefetch capacity accounting wrong: fallbacks=%v prefetches=%d", stats.Fallbacks, stats.Prefetches)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedDrainReleasesUncomputedPrefetch(t *testing.T) {
	fake := &v41CapFake{v41FusedFake: v41FusedFake{qualified: true}}
	stats := &v41PrefillRoutedStats{}
	pipe := newV41PrefillRoutedPipeline(fake, stats, 2048)
	if err := pipe.prefetch(5, []byte{1, 2, 3, 4}); err != nil {
		t.Fatalf("prefetch: %v", err)
	}
	if err := pipe.drain(); err != nil {
		t.Fatalf("drain: %v", err)
	}
	if len(pipe.inFlight) != 0 {
		t.Fatalf("drain left %d handles in flight", len(pipe.inFlight))
	}
	if want := []string{"stage:4", "release:1"}; fmt.Sprint(fake.events) != fmt.Sprint(want) {
		t.Fatalf("events=%v want %v", fake.events, want)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedDrainSurfacesReleaseError(t *testing.T) {
	boom := errors.New("release refused")
	rel := &v41ReleaseFailFake{v41CapFake: v41CapFake{v41FusedFake: v41FusedFake{qualified: true}}, relErr: boom}
	pipe := newV41PrefillRoutedPipeline(rel, &v41PrefillRoutedStats{}, 2048)
	if err := pipe.prefetch(7, []byte{9}); err != nil {
		t.Fatalf("prefetch: %v", err)
	}
	if err := pipe.drain(); !errors.Is(err, boom) {
		t.Fatalf("drain must surface the release error, got %v", err)
	}
	if len(pipe.inFlight) != 0 {
		t.Fatalf("drain must clear every handle even after a release error")
	}
}

type v41ReleaseFailFake struct {
	v41CapFake
	relErr error
}

func (f *v41ReleaseFailFake) V41PrefillRoutedRelease(handle any) error {
	f.events = append(f.events, fmt.Sprintf("release-attempt:%v", handle))
	return f.relErr
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFusedBlobSourceErrorIsCountedFallback(t *testing.T) {
	v41FusedSetGate(t, "1", true)
	fake := &v41FusedFake{qualified: true}
	st, _ := v41HookState(fake, compute.IQ2_XXS)
	st.prefillRoutedSource.Blob = func(layer int, experts []int) ([]byte, error) {
		return nil, errors.New("blob read failed")
	}
	m := &Model{Cfg: v41HookConfig()}
	out, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: 3, H: 8, st: st}, st, v41HookRows(3, 8), v41HookPicks())
	if err != nil || handled || out != nil {
		t.Fatalf("blob source error must decline without error: handled=%v err=%v", handled, err)
	}
	if st.prefillRouted.Fallbacks[v41PrefillReasonBlobError] != 1 {
		t.Fatalf("blob error fallback not counted: %v", st.prefillRouted.Fallbacks)
	}
	if len(fake.events) != 0 {
		t.Fatalf("no device work may run after a blob error: %v", fake.events)
	}
}
