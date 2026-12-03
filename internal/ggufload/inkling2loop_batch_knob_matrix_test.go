package ggufload

import (
	"bytes"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// matrixKnob is one value of an env knob in the knob matrix; set false leaves it unset.
type matrixKnob struct {
	set bool
	val string
}

func (k matrixKnob) label() string {
	if !k.set {
		return "unset"
	}
	return k.val
}

// TestInkling2BatchPrefillKnobMatrix checks, for every knob tuple and backend, that the
// cohort prefill decision is visible: it engages, it is refused with an error, or it is
// off with a reason, and an off decision caused by a silent fallback is counted.
func TestInkling2BatchPrefillKnobMatrix(t *testing.T) {
	batchKV := []matrixKnob{{}, {true, "f32"}, {true, "f16"}}
	cohort := []matrixKnob{{}, {true, "0"}, {true, "1"}}
	cohortKV := []matrixKnob{{}, {true, "f16"}, {true, "off"}, {true, "bogus"}}
	backends := []struct {
		name string
		be   any
	}{
		{"half_ready", fakeInk2HalfPrefill{}},
		{"half_not_ready", fakeInk2HalfPrefill{notReady: errors.New("float attend selected")}},
		{"no_half_ops", struct{}{}},
	}
	for _, kv := range batchKV {
		for _, co := range cohort {
			for _, ckv := range cohortKV {
				for _, bk := range backends {
					env := map[string]matrixKnob{
						"FAK_INKLING2_BATCH_KV":          kv,
						"FAK_INKLING2_COHORT_PREFILL":    co,
						"FAK_INKLING2_COHORT_PREFILL_KV": ckv,
					}
					lookup := func(k string) (string, bool) { m := env[k]; return m.val, m.set }
					label := fmt.Sprintf("FAK_INKLING2_BATCH_KV=%s FAK_INKLING2_COHORT_PREFILL=%s FAK_INKLING2_COHORT_PREFILL_KV=%s backend=%s",
						kv.label(), co.label(), ckv.label(), bk.name)
					checkPrefillRow(t, label, bk.be, lookup)
				}
			}
		}
	}
}

// checkPrefillRow asserts the visibility invariant for one knob tuple, through the same
// batch KV parse the shape planner uses.
func checkPrefillRow(t *testing.T, label string, be any, lookup func(string) (string, bool)) {
	t.Helper()
	kvHalf, kvErr := inkling2BatchKVHalf(lookup)
	if kvErr != nil {
		return
	}
	before := hostFallbackStageCount(inkling2LockstepStage)
	route, half, err := inkling2CohortPrefillRoute(be, kvHalf, lookup)
	delta := hostFallbackStageCount(inkling2LockstepStage) - before
	switch {
	case err != nil:
		if route.on || half != nil {
			t.Errorf("%s: refused but also engaged", label)
		}
	case route.on:
		if kvHalf && half == nil {
			t.Errorf("%s: f16 cache engaged without f16 prefill ops", label)
		}
	case route.reason == "":
		t.Errorf("%s: off with no error and no reason (silent lockstep)", label)
	case route.reason == inkling2RouteKVDtype && delta < 1:
		t.Errorf("%s: off for %s without a host-fallback count", label, route.reason)
	case route.reason == inkling2RouteKnobOff && delta != 0:
		t.Errorf("%s: operator knob_off must not be counted, got %d", label, delta)
	}
}

func hostFallbackStageCount(stage string) uint64 {
	for _, c := range compute.HostFallbackCounts() {
		if c.Stage == stage {
			return c.Count
		}
	}
	return 0
}

// resetFastPathLogsForTest lets a test observe the once-per-process log again.
func resetFastPathLogsForTest() {
	fastPathLogged.Range(func(k, _ any) bool { fastPathLogged.Delete(k); return true })
}

// fakeExpertPrefill declines the grouped GEMM for every call, as a device does for a
// dtype with no grouped kernel, and runs the sorted GEMV.
type fakeExpertPrefill struct {
	compute.Inkling2PrefillDevice
	grouped, sorted int
}

func (f *fakeExpertPrefill) Ink2PExpertGrouped(stack compute.Tensor, expertRows, nexp int, ids, x compute.Ink2Ref, xDiv, xStride int, y compute.Ink2Ref, npairs int, scale, scratch compute.Ink2Ref, bucketed bool) (bool, error) {
	f.grouped++
	return false, nil
}

func (f *fakeExpertPrefill) Ink2PExpertSorted(stack compute.Tensor, expertRows, nexp int, ids, x compute.Ink2Ref, xDiv, xStride int, y compute.Ink2Ref, npairs int, scale, scratch, sortIds, sortX, sortY compute.Ink2Ref) (bool, error) {
	f.sorted++
	return true, nil
}

// TestInkling2ExpertGroupedSilentFallback checks that a grouped-GEMM decline is counted
// and logged once, and that the sorted GEMV still runs.
func TestInkling2ExpertGroupedSilentFallback(t *testing.T) {
	var buf bytes.Buffer
	orig := inkling2RAMLog
	inkling2RAMLog = &buf
	t.Cleanup(func() { inkling2RAMLog = orig })
	resetFastPathLogsForTest()

	pd := &fakeExpertPrefill{}
	s := &inkling2Resident{}
	s.hp.ExpertsUsed = 2
	p := &ink2Prefill{s: s, pd: pd, T: 3, grouped: true, scrFloats: 1 << 20}
	e := &ink2Experts{stack: compute.Tensor{Dtype: compute.F32, Shape: []int{4, 8}}, rows: 1}
	npairs := p.T * s.hp.ExpertsUsed
	b := &ink2Bucket{}
	before := hostFallbackStageCount(inkling2ExpertUngroupedStage)
	for i := 0; i < 2; i++ {
		p.experts(e, compute.Ink2Ref{}, compute.Ink2Ref{}, 1, 1, compute.Ink2Ref{}, 1, b)
	}
	if err := s.err; err != nil {
		t.Fatalf("sorted fallback failed: %v", err)
	}
	if got := hostFallbackStageCount(inkling2ExpertUngroupedStage) - before; got != 2 {
		t.Errorf("ungrouped count delta %d, want 2 (one per call)", got)
	}
	if pd.grouped != 2 || pd.sorted != 2 {
		t.Errorf("grouped %d sorted %d calls, want 2 and 2 (npairs %d)", pd.grouped, pd.sorted, npairs)
	}
	if n := strings.Count(buf.String(), "fak: fast-path fallback stage="+inkling2ExpertUngroupedStage+" "); n != 1 {
		t.Errorf("expert fallback logged %d lines, want 1: %q", n, buf.String())
	}
	if want := "expert dtype " + compute.F32.String(); !strings.Contains(buf.String(), want) {
		t.Errorf("expert fallback log does not name the dtype %q: %q", want, buf.String())
	}
}
