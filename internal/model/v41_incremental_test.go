package model

import (
	"errors"
	"math"
	"reflect"
	"testing"
)

func v41IncrementalPlainModel(t *testing.T, layers int) *Model {
	t.Helper()
	m := v41DecodeStateModel(t, layers)
	m.Cfg.Window = []int{-1} // global (full-causal) layer
	d41 := m.Cfg.DeepSeekV41
	d41.CompressRatios = make([]int, layers)
	d41.KVSourceLayerIDs = nil
	d41.IndexSourceLayerIDs = nil
	d41.EngramLayerIDs = nil
	return m
}

func v41IncrementalState(t *testing.T, m *Model, prefix []int) *v41ForwardState {
	t.Helper()
	st := &v41ForwardState{}
	if _, err := m.forwardV41(prefix, st); err != nil {
		t.Fatalf("seed full-prefix state (prefix %v): %v", prefix, err)
	}
	if len(st.history) != len(prefix) {
		t.Fatalf("seed history = %v, want %v", st.history, prefix)
	}
	for i := range prefix {
		if st.history[i] != prefix[i] {
			t.Fatalf("seed history = %v, want %v", st.history, prefix)
		}
	}
	return st
}

func v41IncrementalPrefix(cfg Config, prefixLen int) ([]int, int) {
	prefix := make([]int, prefixLen)
	for i := range prefix {
		prefix[i] = (i*7 + 3) % cfg.VocabSize
	}
	return prefix, (prefixLen*7 + 3) % cfg.VocabSize
}

func v41AllNextWindowPos(st *v41ForwardState) []int {
	out := make([]int, len(st.layers))
	for l := range st.layers {
		if st.layers[l] != nil {
			out[l] = st.layers[l].nextWindowPos
		}
	}
	return out
}

func TestV41Incremental(t *testing.T) {
	const tol = 1e-6

	for _, prefixLen := range []int{1, 7, 127} {
		m := v41IncrementalPlainModel(t, 2)
		cfg := m.Cfg
		prefix, next := v41IncrementalPrefix(cfg, prefixLen)
		st := v41IncrementalState(t, m, prefix)
		history := append([]int(nil), prefix...)

		nSteps := 3
		if avail := v41WindowSize - prefixLen; avail < nSteps {
			nSteps = avail
		}
		steps := []int{next, (next*3 + 1) % cfg.VocabSize, (next*5 + 2) % cfg.VocabSize}[:nSteps]
		for i, tok := range steps {
			pos := len(history)
			if len(st.history) != pos {
				t.Fatalf("prefix %d step %d: history len %d, want pos %d", prefixLen, i, len(st.history), pos)
			}
			history = append(history, tok)

			want, err := m.forwardV41(history, nil)
			if err != nil {
				t.Fatalf("prefix %d step %d: full forward: %v", prefixLen, i, err)
			}
			if len(want.Logits) == 0 {
				t.Fatalf("prefix %d step %d: full forward returned no logits", prefixLen, i)
			}
			wantRow := want.Logits[len(want.Logits)-1]

			got, stats, err := m.forwardV41Step(tok, st, &v41ProjScratch{})
			if err != nil {
				t.Fatalf("prefix %d step %d (pos %d): forwardV41Step: %v", prefixLen, i, pos, err)
			}
			if !stats.Committed {
				t.Fatalf("prefix %d step %d: stats.Committed = false, want true", prefixLen, i)
			}
			if stats.LayerCalls != cfg.NumLayers {
				t.Fatalf("prefix %d step %d: LayerCalls = %d, want %d", prefixLen, i, stats.LayerCalls, cfg.NumLayers)
			}
			if stats.LayersRolledBack != 0 {
				t.Fatalf("prefix %d step %d: LayersRolledBack = %d, want 0 on success", prefixLen, i, stats.LayersRolledBack)
			}
			if !reflect.DeepEqual(st.history, history) {
				t.Fatalf("prefix %d step %d: history = %v, want %v", prefixLen, i, st.history, history)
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
					t.Fatalf("prefix %d step %d: logits[%d] = %g, want %g (delta %g)", prefixLen, i, j, got[j], wantRow[j], delta)
				}
			}
			for l := 0; l < cfg.NumLayers; l++ {
				if got := st.layerState(l).nextWindowPos; got != len(history) {
					t.Fatalf("prefix %d step %d layer %d: nextWindowPos = %d, want %d", prefixLen, i, l, got, len(history))
				}
			}
		}
	}
}

func TestV41IncrementalLastLayerRollback(t *testing.T) {
	m := v41IncrementalPlainModel(t, 3)
	cfg := m.Cfg

	prefix, next := v41IncrementalPrefix(cfg, 4)
	st := v41IncrementalState(t, m, prefix)

	if _, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{}); err != nil || !stats.Committed {
		t.Fatalf("priming step: err=%v committed=%t", err, stats.Committed)
	}

	last := cfg.NumLayers - 1
	st.layerState(last).nextWindowPos = len(st.history) + 5 // unsupported: != pos
	before := v41AllNextWindowPos(st)
	beforeHistory := append([]int(nil), st.history...)

	faultTok := (next*7 + 1) % cfg.VocabSize
	logits, stats, err := m.forwardV41Step(faultTok, st, &v41ProjScratch{})
	if err == nil {
		t.Fatalf("last-layer fault returned nil error (logits=%d)", len(logits))
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("last-layer fault error = %v, want errors.Is(ErrV41ForwardStage)", err)
	}
	if stats.Committed {
		t.Fatal("last-layer fault reported Committed = true")
	}
	if stats.LayersRolledBack != cfg.NumLayers {
		t.Fatalf("last-layer fault LayersRolledBack = %d, want %d", stats.LayersRolledBack, cfg.NumLayers)
	}
	if !reflect.DeepEqual(st.history, beforeHistory) {
		t.Fatalf("last-layer fault history = %v, want unchanged %v", st.history, beforeHistory)
	}
	after := v41AllNextWindowPos(st)
	if !reflect.DeepEqual(after, before) {
		t.Fatalf("last-layer fault nextWindowPos = %v, want restored %v", after, before)
	}
}

func TestV41IncrementalRingRollbackPreservesWrappedSlot(t *testing.T) {
	m := v41IncrementalPlainModel(t, 2)
	cfg := m.Cfg
	if cfg.NumLayers < 2 {
		t.Fatalf("fixture has %d layers, want at least 2", cfg.NumLayers)
	}

	prefix, next := v41IncrementalPrefix(cfg, v41WindowSize)
	st := v41IncrementalState(t, m, prefix)
	if len(st.history) != v41WindowSize {
		t.Fatalf("seed history length = %d, want %d", len(st.history), v41WindowSize)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		ls := st.layerState(l)
		if ls.nextWindowPos != v41WindowSize {
			t.Fatalf("layer %d nextWindowPos = %d, want %d (the wrap point)", l, ls.nextWindowPos, v41WindowSize)
		}
		if ls.nextWindowPos%ls.windowSize != 0 {
			t.Fatalf("layer %d nextWindowPos %% windowSize = %d, want 0 (the wrapped slot)", l, ls.nextWindowPos%ls.windowSize)
		}
	}

	layer0 := st.layerState(0)
	if layer0.nextWindowPos%layer0.windowSize != 0 {
		t.Fatalf("layer 0 wrap slot = %d, want 0", layer0.nextWindowPos%layer0.windowSize)
	}
	slot := layer0.nextWindowPos % layer0.windowSize
	capturedRow := append([]float32(nil), layer0.window[slot]...)

	last := cfg.NumLayers - 1
	st.layerState(last).nextWindowPos = len(st.history) + 5

	_, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{})
	if err == nil {
		t.Fatal("wrapped-ring fault returned nil error")
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("wrapped-ring fault error = %v, want errors.Is(ErrV41ForwardStage)", err)
	}
	if stats.Committed {
		t.Fatal("wrapped-ring fault reported Committed = true")
	}
	if stats.LayersRolledBack != cfg.NumLayers {
		t.Fatalf("wrapped-ring fault LayersRolledBack = %d, want %d", stats.LayersRolledBack, cfg.NumLayers)
	}

	if !reflect.DeepEqual(layer0.window[slot], capturedRow) {
		t.Fatalf("layer 0 wrapped ring slot %d was not restored: got %v, want %v", slot, layer0.window[slot], capturedRow)
	}
	if layer0.nextWindowPos != v41WindowSize {
		t.Fatalf("layer 0 nextWindowPos = %d, want restored %d", layer0.nextWindowPos, v41WindowSize)
	}
	if len(st.history) != v41WindowSize {
		t.Fatalf("history length = %d, want unchanged %d", len(st.history), v41WindowSize)
	}
}

func TestV41IncrementalMiddleLayerRollback(t *testing.T) {
	m := v41IncrementalPlainModel(t, 3)
	cfg := m.Cfg

	prefix, next := v41IncrementalPrefix(cfg, 4)
	st := v41IncrementalState(t, m, prefix)
	if _, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{}); err != nil || !stats.Committed {
		t.Fatalf("priming step: err=%v committed=%t", err, stats.Committed)
	}

	const faultLayer = 1
	st.layerState(faultLayer).nextWindowPos = len(st.history) + 5 // unsupported: != pos
	before := v41AllNextWindowPos(st)
	beforeHistory := append([]int(nil), st.history...)

	faultTok := (next*7 + 1) % cfg.VocabSize
	_, stats, err := m.forwardV41Step(faultTok, st, &v41ProjScratch{})
	if err == nil || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("middle-layer fault error = %v, want errors.Is(ErrV41ForwardStage)", err)
	}
	if stats.Committed {
		t.Fatal("middle-layer fault reported Committed = true")
	}
	if stats.LayersRolledBack != faultLayer+1 {
		t.Fatalf("middle-layer fault LayersRolledBack = %d, want %d", stats.LayersRolledBack, faultLayer+1)
	}
	if !reflect.DeepEqual(st.history, beforeHistory) {
		t.Fatalf("middle-layer fault history = %v, want unchanged %v", st.history, beforeHistory)
	}
	after := v41AllNextWindowPos(st)
	if !reflect.DeepEqual(after, before) {
		t.Fatalf("middle-layer fault nextWindowPos = %v, want restored %v", after, before)
	}
}

func TestV41IncrementalAdmissionRefusalCommitsNothing(t *testing.T) {
	m := v41IncrementalPlainModel(t, 3)
	cfg := m.Cfg

	prefix, next := v41IncrementalPrefix(cfg, 4)
	st := v41IncrementalState(t, m, prefix)
	if _, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{}); err != nil || !stats.Committed {
		t.Fatalf("priming step: err=%v committed=%t", err, stats.Committed)
	}

	last := cfg.NumLayers - 1
	delete(m.manifest, layerName(last, "ffn.shared_experts.w2.weight"))
	before := v41AllNextWindowPos(st)
	beforeHistory := append([]int(nil), st.history...)

	faultTok := (next*7 + 1) % cfg.VocabSize
	_, stats, err := m.forwardV41Step(faultTok, st, &v41ProjScratch{})
	if err == nil || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("admission fault error = %v, want errors.Is(ErrV41ForwardStage)", err)
	}
	if stats.Committed {
		t.Fatal("admission fault reported Committed = true")
	}
	if stats.LayerCalls != 0 {
		t.Fatalf("admission fault LayerCalls = %d, want 0 (refused before the layer loop)", stats.LayerCalls)
	}
	if !reflect.DeepEqual(st.history, beforeHistory) {
		t.Fatalf("admission fault history = %v, want unchanged %v", st.history, beforeHistory)
	}
	if after := v41AllNextWindowPos(st); !reflect.DeepEqual(after, before) {
		t.Fatalf("admission fault nextWindowPos = %v, want restored %v", after, before)
	}
}

func TestV41IncrementalCopyFootprintIndependentOfPrefix(t *testing.T) {
	const window = 4
	m := v41IncrementalPlainModel(t, 2)
	m.Cfg.Window = []int{window, window}
	cfg := m.Cfg
	if got := cfg.windowForLayer(0); got != window {
		t.Fatalf("fixture window = %d, want %d", got, window)
	}

	footprint := func(prefixLen int) []int {
		t.Helper()
		prefix, next := v41IncrementalPrefix(cfg, prefixLen)
		st := v41IncrementalState(t, m, prefix)
		beforeHistory := len(st.history)

		got, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{})
		if err != nil {
			t.Fatalf("prefix %d: forwardV41Step: %v", prefixLen, err)
		}
		if !stats.Committed {
			t.Fatalf("prefix %d: step not committed", prefixLen)
		}
		if len(got) == 0 {
			t.Fatalf("prefix %d: step returned no logits", prefixLen)
		}
		if len(st.history) != beforeHistory+1 {
			t.Fatalf("prefix %d: history grew by %d, want exactly 1", prefixLen, len(st.history)-beforeHistory)
		}
		out := make([]int, 0, 2*cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			ls := st.layerState(l)
			tail := ls.retainedTailRows()
			if len(tail) > v41WindowSize {
				t.Fatalf("prefix %d layer %d: retained tail rows = %d, exceeds the %d-row ring", prefixLen, l, len(tail), v41WindowSize)
			}
			if ls.retainedWindowRows > window {
				t.Fatalf("prefix %d layer %d: retainedWindowRows = %d, exceeds configured window %d", prefixLen, l, ls.retainedWindowRows, window)
			}
			if ls.retainedCopies > window {
				t.Fatalf("prefix %d layer %d: retainedCopies = %d, exceeds configured window %d", prefixLen, l, ls.retainedCopies, window)
			}
			out = append(out, ls.retainedWindowRows, ls.retainedCopies)
		}
		return out
	}

	_ = footprint(3)
	if short, long := footprint(7), footprint(12); !reflect.DeepEqual(short, long) {
		t.Fatalf("retained footprint scales with prefix: prefix7=%v prefix12=%v, want identical", short, long)
	}
}

func TestV41IncrementalStepFootprintIndependentOfPrefix(t *testing.T) {
	const window = 8
	m := v41IncrementalPlainModel(t, 2)
	m.Cfg.Window = []int{window, window}
	cfg := m.Cfg
	if got := cfg.windowForLayer(0); got != window {
		t.Fatalf("fixture window = %d, want %d", got, window)
	}

	type shape struct {
		cursorDelta []int
		tailLen     []int
		historyLen  int
	}
	probe := func(prefixLen int) shape {
		t.Helper()
		prefix, next := v41IncrementalPrefix(cfg, prefixLen)
		st := v41IncrementalState(t, m, prefix)
		before := v41AllNextWindowPos(st)
		beforeHistory := len(st.history)

		got, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{})
		if err != nil {
			t.Fatalf("prefix %d: forwardV41Step: %v", prefixLen, err)
		}
		if !stats.Committed {
			t.Fatalf("prefix %d: step not committed", prefixLen)
		}
		if len(got) == 0 {
			t.Fatalf("prefix %d: step returned no logits", prefixLen)
		}
		out := shape{historyLen: len(st.history) - beforeHistory}
		for l := 0; l < cfg.NumLayers; l++ {
			ls := st.layerState(l)
			out.cursorDelta = append(out.cursorDelta, ls.nextWindowPos-before[l])
			out.tailLen = append(out.tailLen, len(ls.retainedTailRows()))
		}
		return out
	}

	wrapped := probe(v41WindowSize)
	for l := range wrapped.cursorDelta {
		if wrapped.cursorDelta[l] != 1 {
			t.Fatalf("layer %d: step cursor delta = %d, want exactly 1", l, wrapped.cursorDelta[l])
		}
		if wrapped.tailLen[l] != v41WindowSize {
			t.Fatalf("layer %d: post-step retained tail = %d, want saturated %d", l, wrapped.tailLen[l], v41WindowSize)
		}
	}
	if wrapped.historyLen != 1 {
		t.Fatalf("history delta = %d, want exactly 1", wrapped.historyLen)
	}

	long := probe(v41WindowSize + 6)
	if !reflect.DeepEqual(long.cursorDelta, wrapped.cursorDelta) {
		t.Fatalf("step cursor delta depends on prefix: %v vs %v", long.cursorDelta, wrapped.cursorDelta)
	}
	if !reflect.DeepEqual(long.tailLen, wrapped.tailLen) {
		t.Fatalf("step retained tail depends on prefix: %v vs %v", long.tailLen, wrapped.tailLen)
	}
	if long.historyLen != 1 {
		t.Fatalf("long-prefix history delta = %d, want exactly 1", long.historyLen)
	}
}

func TestV41IncrementalNestedPrefixUnawareStep(t *testing.T) {
	m := v41IncrementalPlainModel(t, 2)
	cfg := m.Cfg

	prefix, next := v41IncrementalPrefix(cfg, 5)
	st := v41IncrementalState(t, m, prefix)

	if _, stats, err := m.forwardV41Step(next, st, &v41ProjScratch{}); err != nil || !stats.Committed {
		t.Fatalf("first nested step: err=%v committed=%t", err, stats.Committed)
	}
	if len(st.history) != len(prefix)+1 {
		t.Fatalf("after first step history = %d, want %d", len(st.history), len(prefix)+1)
	}
	tok2 := (next*3 + 1) % cfg.VocabSize
	got, stats, err := m.forwardV41Step(tok2, st, &v41ProjScratch{})
	if err != nil {
		t.Fatalf("second nested step: %v", err)
	}
	if !stats.Committed || stats.LayerCalls != cfg.NumLayers {
		t.Fatalf("second nested step: committed=%t LayerCalls=%d, want true/%d", stats.Committed, stats.LayerCalls, cfg.NumLayers)
	}
	if len(got) == 0 {
		t.Fatal("second nested step returned no logits")
	}
	if len(st.history) != len(prefix)+2 {
		t.Fatalf("after second step history = %d, want %d", len(st.history), len(prefix)+2)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		if got := st.layerState(l).nextWindowPos; got != len(st.history) {
			t.Fatalf("layer %d nextWindowPos = %d, want %d", l, got, len(st.history))
		}
	}
}

func TestV41IncrementalFailClosedEdges(t *testing.T) {
	m := v41IncrementalPlainModel(t, 2)
	cfg := m.Cfg

	prefix, _ := v41IncrementalPrefix(cfg, 3)
	for _, id := range []int{-1, cfg.VocabSize} {
		st := v41IncrementalState(t, m, prefix)
		beforeHistory := append([]int(nil), st.history...)
		before := v41AllNextWindowPos(st)
		_, stats, err := m.forwardV41Step(id, st, &v41ProjScratch{})
		if err == nil || !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("token id %d: error = %v, want errors.Is(ErrV41ForwardStage)", id, err)
		}
		if stats.Committed {
			t.Fatalf("token id %d: refused step reported Committed = true", id)
		}
		if !reflect.DeepEqual(st.history, beforeHistory) {
			t.Fatalf("token id %d: history = %v, want unchanged %v", id, st.history, beforeHistory)
		}
		if after := v41AllNextWindowPos(st); !reflect.DeepEqual(after, before) {
			t.Fatalf("token id %d: nextWindowPos = %v, want unchanged %v", id, after, before)
		}
	}

	if _, stats, err := m.forwardV41Step(1, nil, &v41ProjScratch{}); err == nil || !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("nil-state step error = %v, want errors.Is(ErrV41ForwardStage)", err)
	} else if stats.Committed {
		t.Fatal("nil-state step reported Committed = true")
	}

	{
		cold := &v41ForwardState{}
		_, stats, err := m.forwardV41Step(1, cold, &v41ProjScratch{})
		if err == nil || !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("empty-history step error = %v, want errors.Is(ErrV41ForwardStage)", err)
		}
		if stats.Committed {
			t.Fatal("empty-history step reported Committed = true")
		}
		if len(cold.history) != 0 {
			t.Fatalf("empty-history step history = %v, want empty", cold.history)
		}
	}
}
