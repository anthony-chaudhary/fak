package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// qwen35SplitTestCfg8 is the 8-layer twin of qwen35HybridQ4KTestCfg (two 3:1 groups), so a
// device boundary of 4 is group-aligned and strictly inside the stack.
func qwen35SplitTestCfg8() Config {
	cfg := qwen35HybridQ4KTestCfg()
	cfg.NumLayers = 8
	cfg.LayerTypes = []string{
		"linear_attention", "linear_attention", "linear_attention", "full_attention",
		"linear_attention", "linear_attention", "linear_attention", "full_attention",
	}
	return cfg
}

// newQwen35SplitTestSession returns a split-placement decision fixture: a host session with
// the first gpuLayers layers marked device-side. The cpu-ref backend cannot run qwen35 GDN
// sessions (NewBackendSession panics), so it is attached to the built session directly. The
// decline ladder reads only session fields and never executes a device op.
func newQwen35SplitTestSession(t *testing.T, m *Model, gpuLayers int, q4k bool) *Session {
	t.Helper()
	be := compute.Pick("cpu-ref")
	if !compute.RequireReference(be) {
		t.Fatal("cpu-ref must be a reference backend")
	}
	s := m.NewSession()
	s.Backend = be
	s.DenseGPULayers = gpuLayers
	s.Q4K = q4k
	// The route status lives on the backend-owned qwen35 HAL state, which a real device
	// session allocates on open; the fixture allocates the same empty holder directly.
	s.qwen35HAL = &qwen35HALState{}
	return s
}

// TestQwen35SplitPrefillFlagOffLeavesRouteUnchanged proves the default (switch off) leaves a
// split qwen35 prefill exactly on the existing token loop: no used result and no route status.
func TestQwen35SplitPrefillFlagOffLeavesRouteUnchanged(t *testing.T) {
	SetQwen35SplitPrefill(false)
	cfg := qwen35HybridQ4KTestCfg()
	s := newQwen35SplitTestSession(t, NewSynthetic(cfg), 2, true)

	if s.splitQwen35PrefillOwnsPrompt([]int{3, 7, 11, 5}) {
		t.Fatal("flag off: the split route claimed the prompt, want the token loop")
	}
	if status, ok := s.Qwen35SequencePrefillRouteStatus(); ok {
		t.Fatalf("flag off: route status recorded %+v, want none", status)
	}
}

// TestQwen35SplitPrefillFlagOnRecordsTypedDeclines proves that with the switch on, each
// precondition miss is recorded with its typed reason rather than falling back silently.
func TestQwen35SplitPrefillFlagOnRecordsTypedDeclines(t *testing.T) {
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })
	prompt := []int{3, 7, 11, 5}

	cases := []struct {
		name   string
		cfg    Config
		layers int
		q4k    bool
		want   string
	}{
		{"unaligned boundary 2 of 4", qwen35HybridQ4KTestCfg(), 2, true, Qwen35SplitPrefillDeclineBoundaryUnaligned},
		{"host kernel not q4k", qwen35HybridQ4KTestCfg(), 2, false, Qwen35SplitPrefillDeclineHostKernel},
		{"aligned boundary, device band unwired", qwen35SplitTestCfg8(), 4, true, Qwen35SplitPrefillDeclineDeviceBandUnwired},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newQwen35SplitTestSession(t, NewSynthetic(tc.cfg), tc.layers, tc.q4k)
			if _, ran := s.prefillQwen35SplitRoute(prompt, true); ran {
				t.Fatal("split decline ran the route; want the token loop")
			}
			status, ok := s.Qwen35SequencePrefillRouteStatus()
			if !ok {
				t.Fatal("no route status recorded for a split decline")
			}
			if status.RequestedPath != Qwen35SplitSequencePrefillPath || status.DeclineReason != tc.want || !status.FallbackActive {
				t.Fatalf("route status = %+v, want requested=%q decline=%q fallback", status, Qwen35SplitSequencePrefillPath, tc.want)
			}
		})
	}
}

// TestQwen35SplitPrefillNonSplitSessionIgnoresSwitch proves the switch never touches a session
// whose placement is not split (no device layers), even when it is on.
func TestQwen35SplitPrefillNonSplitSessionIgnoresSwitch(t *testing.T) {
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })
	s := newQwen35SplitTestSession(t, NewSynthetic(qwen35HybridQ4KTestCfg()), 0, true)
	if s.splitQwen35PrefillOwnsPrompt([]int{3, 7, 11, 5}) {
		t.Fatal("non-split session took the split route")
	}
	if status, ok := s.Qwen35SequencePrefillRouteStatus(); ok {
		t.Fatalf("non-split session recorded route status %+v, want none", status)
	}
}

// TestPrefillQwen35SplitHostBandMatchesTokenLoop proves the handoff the split route relies on:
// a device-band panel (layers [0,2), stood in on the host here) followed by the batched host
// band over layers [2,4) yields the same logits, KV and linear-attention caches as the per-token
// Q4K loop, and the same greedy tokens for several decode steps after the prefill. The
// withBackend case attaches a device backend to the split session, as production does, so the
// host band runs with the layer-level backend flag a real split session sees.
func TestPrefillQwen35SplitHostBandMatchesTokenLoop(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}
	const boundary = 2

	ref := m.NewSession()
	ref.Q4K = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headResident(refHidden)

	for _, withBackend := range []bool{false, true} {
		t.Run(map[bool]string{false: "host_only", true: "backend_attached"}[withBackend], func(t *testing.T) {
			got := m.NewSession()
			got.Q4K = true
			if withBackend {
				got.Backend = compute.Pick("cpu-ref")
			}
			panel := got.prefillQwen35HybridQ4KBandRange(prompt, nil, 0, boundary, got.newQwen35PrefillNormWorkspace(len(prompt)), qwen35GDNHostBuildSelected)
			gotLogits := got.prefillQwen35SplitHostBand(prompt, panel, boundary, true)

			assertQuantLogitsClose(t, "split host band prefill logits", want, gotLogits)
			if argmaxF32(want) != argmaxF32(gotLogits) {
				t.Fatalf("split host band argmax = %d, token loop = %d", argmaxF32(gotLogits), argmaxF32(want))
			}
			kTol := prefillQ4KKTol()
			vTol := prefillQ4KVTol()
			assertKVCacheQuantCloseTol(t, "split host band", ref.Cache, got.Cache, kTol, vTol)
			assertLinearAttnCacheQuantClose(t, "split host band", ref.Cache.linear, got.Cache.linear)

			// Greedy decode from both states: every step must pick the same token and stay close.
			refState := m.NewSession()
			refState.Q4K = true
			for _, id := range prompt {
				refState.tokenHiddenQ(id, refState.Cache.Len())
			}
			next := argmaxF32(want)
			for step := 0; step < 3; step++ {
				refStep := refState.headResident(refState.tokenHiddenQ(next, refState.Cache.Len()))
				gotStep := got.headResident(got.tokenHiddenQ(next, got.Cache.Len()))
				assertQuantLogitsClose(t, "split host band decode step", refStep, gotStep)
				if argmaxF32(refStep) != argmaxF32(gotStep) {
					t.Fatalf("decode step %d argmax = %d, token loop = %d", step, argmaxF32(gotStep), argmaxF32(refStep))
				}
				next = argmaxF32(refStep)
			}
		})
	}
}

// TestQwen35SplitPrefillDeclineCountedOnce proves a split decline reaches the prefill fallback
// counter exactly once, with its typed reason, and that the whole-sequence route is told to stand
// aside for the same prompt.
func TestQwen35SplitPrefillDeclineCountedOnce(t *testing.T) {
	SetQwen35SplitPrefill(true)
	t.Cleanup(func() { SetQwen35SplitPrefill(false) })
	var seen []string
	prev := observePrefillFallback
	observePrefillFallback = func(reason string) { seen = append(seen, reason) }
	t.Cleanup(func() { observePrefillFallback = prev })

	s := newQwen35SplitTestSession(t, NewSynthetic(qwen35HybridQ4KTestCfg()), 2, true)
	if _, ran := s.prefillQwen35SplitRoute([]int{3, 7, 11, 5}, true); ran {
		t.Fatal("split decline: route ran, want the token loop")
	}
	if len(seen) != 1 || seen[0] != Qwen35SplitPrefillDeclineBoundaryUnaligned {
		t.Fatalf("fallback observations = %v, want one %q", seen, Qwen35SplitPrefillDeclineBoundaryUnaligned)
	}
}
