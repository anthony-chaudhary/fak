package model

import (
	"math"
	"reflect"
	"testing"
)

func v41SessionIncrementalCalls(t *testing.T) (read func() int, restore func()) {
	t.Helper()
	prev := v41IncrementalStepProbe
	n := 0
	v41IncrementalStepProbe = func() { n++ }
	return func() int { return n }, func() { v41IncrementalStepProbe = prev }
}

func TestV41IncrementalSessionRoute(t *testing.T) {
	const tol = 1e-6

	for _, prefixLen := range []int{1, 7, 31, 32} {
		m := v41IncrementalPlainModel(t, 2)
		cfg := m.Cfg
		s := m.NewSession()

		prefix, next := v41IncrementalPrefix(cfg, prefixLen)
		warm := s.Prefill(prefix)
		if len(warm) == 0 {
			t.Fatalf("prefix %d: Prefill returned no logits", prefixLen)
		}
		if got := s.v41Forward.history; !reflect.DeepEqual(got, prefix) {
			t.Fatalf("prefix %d: session history = %v, want %v", prefixLen, got, prefix)
		}
		if !s.v41IncrementalEligible() {
			t.Fatalf("prefix %d: seeded plain-layer session is not incrementally eligible", prefixLen)
		}

		read, restore := v41SessionIncrementalCalls(t)
		history := append([]int(nil), prefix...)
		steps := []int{next, (next*3 + 1) % cfg.VocabSize, (next*5 + 2) % cfg.VocabSize}
		for i, tok := range steps {
			history = append(history, tok)

			want, err := m.forwardV41(history, nil)
			if err != nil {
				t.Fatalf("prefix %d step %d: full forward: %v", prefixLen, i, err)
			}
			wantRow := want.Logits[len(want.Logits)-1]

			before := read()
			got := s.Step(tok)
			if after := read(); after != before+1 {
				t.Fatalf("prefix %d step %d: incremental probe calls = %d, want 1 more than %d",
					prefixLen, i, after, before)
			}
			if !reflect.DeepEqual(s.v41Forward.history, history) {
				t.Fatalf("prefix %d step %d: session history = %v, want %v",
					prefixLen, i, s.v41Forward.history, history)
			}
			if len(got) != len(wantRow) {
				t.Fatalf("prefix %d step %d: logits width %d, want %d", prefixLen, i, len(got), len(wantRow))
			}
			for j := range wantRow {
				delta := got[j] - wantRow[j]
				if delta < 0 {
					delta = -delta
				}
				if delta > tol || math.IsNaN(float64(got[j])) {
					t.Fatalf("prefix %d step %d: logits[%d] = %g, want %g (delta %g)",
						prefixLen, i, j, got[j], wantRow[j], delta)
				}
			}
			for l := 0; l < cfg.NumLayers; l++ {
				if pos := s.v41Forward.layerState(l).nextWindowPos; pos != len(history) {
					t.Fatalf("prefix %d step %d layer %d: nextWindowPos = %d, want %d",
						prefixLen, i, l, pos, len(history))
				}
			}
		}
		restore()
	}
}

func TestV41IncrementalSessionConstantWorkPerStep(t *testing.T) {
	var (
		refSeqByPrefix = map[int]int{}
		callsByPrefix  = map[int]int{}
	)
	for _, prefixLen := range []int{32, 120} {
		m := v41IncrementalPlainModel(t, 2)
		cfg := m.Cfg
		s := m.NewSession()

		prefix, next := v41IncrementalPrefix(cfg, prefixLen)
		s.Prefill(prefix)
		if !s.v41IncrementalEligible() {
			t.Fatalf("prefix %d: session is not incrementally eligible", prefixLen)
		}

		var fired int
		prev := v41IncrementalStepProbe
		v41IncrementalStepProbe = func() { fired++ }
		s.Step(next)
		v41IncrementalStepProbe = prev
		if fired != 1 {
			t.Fatalf("prefix %d: production Step fired the incremental probe %d times, want 1", prefixLen, fired)
		}

		m2 := v41IncrementalPlainModel(t, 2)
		s2 := m2.NewSession()
		s2.Prefill(prefix)
		st2 := s2.v41Forward
		tok := (next*3 + 1) % cfg.VocabSize
		_, stats, err := m2.forwardV41Step(tok, st2, &v41ProjScratch{})
		if err != nil {
			t.Fatalf("prefix %d: forwardV41Step: %v", prefixLen, err)
		}
		if stats.LayerCalls != cfg.NumLayers {
			t.Fatalf("prefix %d: LayerCalls = %d, want %d (constant, independent of prefix)",
				prefixLen, stats.LayerCalls, cfg.NumLayers)
		}
		if stats.LayersRolledBack != 0 {
			t.Fatalf("prefix %d: LayersRolledBack = %d, want 0", prefixLen, stats.LayersRolledBack)
		}
		callsByPrefix[prefixLen] = stats.LayerCalls

		ref, err := m2.forwardV41(append(append([]int(nil), prefix...), tok), nil)
		if err != nil {
			t.Fatalf("prefix %d: full reference: %v", prefixLen, err)
		}
		if ref.Seq != prefixLen+1 {
			t.Fatalf("prefix %d: full reference Seq = %d, want %d (grows with prefix)",
				prefixLen, ref.Seq, prefixLen+1)
		}
		refSeqByPrefix[prefixLen] = ref.Seq

		historyOnly := &v41ForwardState{history: append([]int(nil), st2.history...)}
		snap := &Session{M: m2, v41Forward: historyOnly}
		if snap.v41IncrementalEligible() {
			t.Fatalf("prefix %d: history-only state reported eligible, want fallback", prefixLen)
		}
	}

	if callsByPrefix[32] != callsByPrefix[120] {
		t.Fatalf("LayerCalls differ by prefix: 32->%d, 120->%d", callsByPrefix[32], callsByPrefix[120])
	}
	if refSeqByPrefix[120] <= refSeqByPrefix[32] {
		t.Fatalf("full-history reference did not grow with prefix: 32->%d, 120->%d",
			refSeqByPrefix[32], refSeqByPrefix[120])
	}
	t.Logf("incremental Step LayerCalls=%d (constant); full-history reference Seq: prefix32=%d prefix120=%d",
		callsByPrefix[32], refSeqByPrefix[32], refSeqByPrefix[120])
}

// fak-test:justify why=contract when=changed:internal/model/**
// fak-test:runtime medium est=10s lane=default
func TestV41IncrementalSessionFallback(t *testing.T) {
	t.Run("unseeded-state", func(t *testing.T) {
		const tol = 1e-6
		m := v41IncrementalPlainModel(t, 2)
		cfg := m.Cfg
		s := m.NewSession()
		prefix, next := v41IncrementalPrefix(cfg, 8)
		s.Prefill(prefix)

		last := cfg.NumLayers - 1
		s.v41Forward.layers[last] = nil
		if s.v41IncrementalEligible() {
			t.Fatal("session with an unseeded layer reported eligible, want fallback")
		}

		var fired int
		prev := v41IncrementalStepProbe
		v41IncrementalStepProbe = func() { fired++ }
		got := s.Step(next)
		v41IncrementalStepProbe = prev
		if fired != 0 {
			t.Fatalf("fallback Step fired the incremental probe %d times, want 0", fired)
		}
		wantHistory := append(append([]int(nil), prefix...), next)
		if !reflect.DeepEqual(s.v41Forward.history, wantHistory) {
			t.Fatalf("fallback history = %v, want %v", s.v41Forward.history, wantHistory)
		}
		assertV41LogitsParity(t, m, wantHistory, got, tol)
	})

	t.Run("unsupported-plan", func(t *testing.T) {
		seedModel := v41IncrementalPlainModel(t, 2)
		prefix, _ := v41IncrementalPrefix(seedModel.Cfg, 8)
		seed := v41IncrementalState(t, seedModel, prefix)
		m := v41IncrementalPlainModel(t, 2)
		m.Cfg.DeepSeekV41.CompressRatios = []int{3, 0}
		m.Cfg.DeepSeekV41.KVSourceLayerIDs = []int{0}
		s := m.NewSession()
		t.Cleanup(s.Close)
		s.v41Forward = seed
		for layer := 0; layer < m.Cfg.NumLayers; layer++ {
			if s.v41Forward.layerState(layer) == nil {
				t.Fatal("unsupported-plan control lacks seeded state")
			}
		}
		if _, err := v41AttentionPlanFor(m.Cfg, 0, m.v41AttentionRolesCached()); err == nil {
			t.Fatal("unsupported ratio unexpectedly resolved a plan")
		}
		if s.v41IncrementalEligible() {
			t.Fatal("unsupported-plan session reported incrementally eligible")
		}
	})

	t.Run("supported-source-reader", func(t *testing.T) {
		m := v41ReaderWidthFixture(t)
		s := m.NewSession()
		t.Cleanup(s.Close)
		prefix := []int{1, 2, 3}
		if len(s.Prefill(prefix)) == 0 {
			t.Fatal("source-reader prefill produced no logits")
		}
		for layer, want := range []V41AttentionRole{V41AttentionRoleKVSource, V41AttentionRoleReader} {
			plan, err := v41AttentionPlanFor(m.Cfg, layer, m.v41AttentionRolesCached())
			if err != nil || plan.Role != want || plan.Ratio != 2 || plan.KVSourceLayer != 0 {
				t.Fatalf("layer %d did not resolve the supported role: %+v, %v", layer, plan, err)
			}
		}
		if !s.v41IncrementalEligible() {
			t.Fatal("seeded supported source-reader session was refused")
		}
		read, restore := v41SessionIncrementalCalls(t)
		defer restore()
		got := s.Step(4)
		if read() != 1 {
			t.Fatal("supported source-reader Step did not use the incremental route")
		}
		wantHistory := []int{1, 2, 3, 4}
		if !reflect.DeepEqual(s.v41Forward.history, wantHistory) {
			t.Fatal("supported source-reader Step did not commit exactly one token")
		}
		assertV41LogitsParity(t, m, wantHistory, got, 1e-6)
	})
}

func assertV41LogitsParity(t *testing.T, m *Model, history []int, got []float32, tol float32) {
	t.Helper()
	want, err := m.forwardV41(history, nil)
	if err != nil {
		t.Fatalf("full reference: %v", err)
	}
	wantRow := want.Logits[len(want.Logits)-1]
	if len(got) != len(wantRow) {
		t.Fatalf("logits width %d, want %d", len(got), len(wantRow))
	}
	for j := range wantRow {
		delta := got[j] - wantRow[j]
		if delta < 0 {
			delta = -delta
		}
		if delta > tol || math.IsNaN(float64(got[j])) {
			t.Fatalf("logits[%d] = %g, want %g (delta %g)", j, got[j], wantRow[j], delta)
		}
	}
}

func TestV41IncrementalSessionRetryAfterFailure(t *testing.T) {
	m := v41IncrementalPlainModel(t, 2)
	cfg := m.Cfg
	s := m.NewSession()

	prefix, next := v41IncrementalPrefix(cfg, 6)
	s.Prefill(prefix)

	last := cfg.NumLayers - 1
	s.v41Forward.layerState(last).nextWindowPos = len(s.v41Forward.history) + 5

	var fired int
	prev := v41IncrementalStepProbe
	v41IncrementalStepProbe = func() { fired++ }
	gotFallback := s.Step(next)
	v41IncrementalStepProbe = prev
	if fired != 0 {
		t.Fatalf("poisoned-cursor Step fired the incremental probe %d times, want 0 (fallback)", fired)
	}
	if want := append(append([]int(nil), prefix...), next); !reflect.DeepEqual(s.v41Forward.history, want) {
		t.Fatalf("after fallback history = %v, want %v", s.v41Forward.history, want)
	}

	s2 := m.NewSession()
	s2.Prefill(prefix)
	if !s2.v41IncrementalEligible() {
		t.Fatal("freshly prefilled session is not incrementally eligible")
	}
	var fired2 int
	prev2 := v41IncrementalStepProbe
	v41IncrementalStepProbe = func() { fired2++ }
	gotRetry := s2.Step(next)
	v41IncrementalStepProbe = prev2
	if fired2 != 1 {
		t.Fatalf("retry Step fired the incremental probe %d times, want 1", fired2)
	}
	if !reflect.DeepEqual(gotRetry, gotFallback) {
		t.Fatal("incremental retry logits disagree with the fallback logits for the same token")
	}
}
