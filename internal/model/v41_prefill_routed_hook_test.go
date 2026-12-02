package model

// CPU witnesses for the multi-row prefill call site of the fused routed driver (v41_prefill_routed_hook.go).
// They drive v41PrefillRoutedFused directly with the v41FusedFake device double: the hook must stage once,
// run every ubatch window in order, release once, return the backend rows, and decline with a counted
// reason when the gate, source, backend, or fp16 guard refuses. With the gate unset it must issue no work.

import (
	"errors"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41HookConfig is the smallest geometry that exercises four routed experts over eight hidden lanes.
func v41HookConfig() Config {
	return Config{NumExperts: 4, HiddenSize: 8, MoEIntermediateSize: 4, SwigluLimit: 10}
}

// v41HookPicks gives three tokens two distinct experts each; expert 0 and 1 are shared across tokens.
func v41HookPicks() [][]routePick {
	return [][]routePick{
		{{expert: 0, weight: 0.6}, {expert: 1, weight: 0.4}},
		{{expert: 1, weight: 0.5}, {expert: 2, weight: 0.5}},
		{{expert: 0, weight: 0.7}, {expert: 3, weight: 0.3}},
	}
}

func v41HookRows(seq, H int) [][]float32 {
	rows := make([][]float32, seq)
	for t := range rows {
		rows[t] = make([]float32, H)
		for i := range rows[t] {
			rows[t][i] = float32(t*H+i) + 0.5
		}
	}
	return rows
}

// v41HookState builds a forward state whose session carries the fake backend and the raw blob source.
func v41HookState(backend compute.Backend, dt compute.Dtype) (*v41ForwardState, *int) {
	blobCalls := 0
	st := &v41ForwardState{
		callbackOwner: &Session{Backend: backend},
		prefillRoutedSource: &v41PrefillRoutedSource{
			Dtype: dt,
			Blob: func(layer int, experts []int) ([]byte, error) {
				blobCalls++
				return make([]byte, len(experts)), nil
			},
		},
	}
	return st, &blobCalls
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFusedDefaultOffIssuesNoWork(t *testing.T) {
	v41FusedSetGate(t, "", false)
	fake := &v41FusedFake{qualified: true}
	st, blobCalls := v41HookState(fake, compute.IQ2_XXS)
	m := &Model{Cfg: v41HookConfig()}
	out, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: 0, H: 8, st: st}, st, v41HookRows(3, 8), v41HookPicks())
	if err != nil || handled || out != nil {
		t.Fatalf("default-off must decline: handled=%v err=%v out=%v", handled, err, out)
	}
	if len(fake.events) != 0 || *blobCalls != 0 {
		t.Fatalf("default-off issued work: events=%v blobCalls=%d", fake.events, *blobCalls)
	}
	if st.prefillRouted != nil {
		t.Fatalf("default-off must not count: %+v", st.prefillRouted)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFusedHookRunsMultiRowPrefillInWindows(t *testing.T) {
	v41FusedSetGate(t, "1", true)
	t.Setenv(v41PrefillUbatchEnv, "2")
	fake := &v41FusedFake{qualified: true}
	st, blobCalls := v41HookState(fake, compute.IQ2_XXS)
	m := &Model{Cfg: v41HookConfig()}
	rows := v41HookRows(3, 8)
	out, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: 5, H: 8, st: st}, st, rows, v41HookPicks())
	if err != nil || !handled {
		t.Fatalf("hook must handle a multi-row layer: handled=%v err=%v", handled, err)
	}
	if *blobCalls != 1 {
		t.Fatalf("blob source calls=%d want 1", *blobCalls)
	}
	// Stage once with four used experts, then two windows of [0,2) and [2,3), then release.
	// Window pairs: tokens 0-1 carry 4 pairs, token 2 carries 2 pairs.
	want := []string{"stage:4", "run:T=2:P=4", "run:T=1:P=2", "release:1"}
	if !reflect.DeepEqual(fake.events, want) {
		t.Fatalf("events=%v want %v", fake.events, want)
	}
	// The fake contracts by identity, so each returned row equals its input row in window order.
	if len(out) != 3 {
		t.Fatalf("rows=%d want 3", len(out))
	}
	for tok := range rows {
		if !reflect.DeepEqual(out[tok], rows[tok]) {
			t.Fatalf("row %d=%v want %v", tok, out[tok], rows[tok])
		}
	}
	if st.prefillRouted.Layers != 1 || st.prefillRouted.Stages != 1 || st.prefillRouted.Runs != 2 {
		t.Fatalf("counters=%+v want Layers=1 Stages=1 Runs=2", *st.prefillRouted)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFusedDeclinesCountedReasons(t *testing.T) {
	cases := []struct {
		name   string
		gate   bool
		fake   *v41FusedFake
		source bool
		dt     compute.Dtype
		reason string
	}{
		{name: "unqualified", gate: true, fake: &v41FusedFake{qualified: false}, source: true, dt: compute.IQ2_XXS, reason: v41PrefillReasonUnqualified},
		{name: "no_source", gate: true, fake: &v41FusedFake{qualified: true}, source: false, dt: compute.IQ2_XXS, reason: v41PrefillReasonNoBlobSource},
		{name: "dtype", gate: true, fake: &v41FusedFake{qualified: true}, source: true, dt: compute.F32, reason: v41PrefillReasonDtype},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			v41FusedSetGate(t, "1", tc.gate)
			st, _ := v41HookState(tc.fake, tc.dt)
			if !tc.source {
				st.prefillRoutedSource = nil
			}
			m := &Model{Cfg: v41HookConfig()}
			out, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: 1, H: 8, st: st}, st, v41HookRows(3, 8), v41HookPicks())
			if err != nil || handled || out != nil {
				t.Fatalf("must decline: handled=%v err=%v", handled, err)
			}
			if len(tc.fake.events) != 0 {
				t.Fatalf("declined layer issued device work: %v", tc.fake.events)
			}
			if st.prefillRouted.Fallbacks[tc.reason] != 1 {
				t.Fatalf("fallbacks=%v want %s=1", st.prefillRouted.Fallbacks, tc.reason)
			}
		})
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFusedFP16GuardDeclinesAndReleases(t *testing.T) {
	v41FusedSetGate(t, "1", true)
	fake := &v41FusedFake{qualified: true, fp16Trip: true}
	st, _ := v41HookState(fake, compute.IQ2_XXS)
	m := &Model{Cfg: v41HookConfig()}
	out, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: 2, H: 8, st: st}, st, v41HookRows(3, 8), v41HookPicks())
	if err != nil || handled || out != nil {
		t.Fatalf("fp16 guard must decline without error: handled=%v err=%v", handled, err)
	}
	if st.prefillRouted.Fallbacks[v41PrefillReasonFP16Guard] != 1 {
		t.Fatalf("fallbacks=%v want fp16 guard=1", st.prefillRouted.Fallbacks)
	}
	if last := fake.events[len(fake.events)-1]; last != "release:1" {
		t.Fatalf("fp16 decline must release the staged layer, events=%v", fake.events)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillRoutedFusedSelectedRunErrorSurfaces(t *testing.T) {
	v41FusedSetGate(t, "1", true)
	boom := errors.New("device run failed")
	fake := &v41FusedFake{qualified: true, runErr: boom}
	st, _ := v41HookState(fake, compute.IQ2_XXS)
	m := &Model{Cfg: v41HookConfig()}
	_, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: 3, H: 8, st: st}, st, v41HookRows(3, 8), v41HookPicks())
	if handled || !errors.Is(err, boom) {
		t.Fatalf("selected device failure must surface: handled=%v err=%v", handled, err)
	}
}
