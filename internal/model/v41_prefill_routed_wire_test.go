package model

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41WireFake struct {
	v41FusedFake
	prepErr   error
	prepCalls int
	prepArgs  [6]int
}

func (f *v41WireFake) V41PrefillRoutedPrepare(maxTokens, E, H, I, maxBlobBytes, slabBytes int) error {
	f.prepCalls++
	f.prepArgs = [6]int{maxTokens, E, H, I, maxBlobBytes, slabBytes}
	return f.prepErr
}

func v41WireModel(L, E, H, I int) *Model {
	m := &Model{
		Cfg: Config{NumLayers: L, NumExperts: E, HiddenSize: H, MoEIntermediateSize: I},
		kqw: map[string]*kQuantTensor{},
	}
	sizes := [3]int{4 * I, 4 * I, 4 * H}
	for l := 0; l < L; l++ {
		for e := 0; e < E; e++ {
			for p, name := range v41PrefillExpertNames(l, e) {
				raw := bytes.Repeat([]byte{byte(40*l + 7*e + p + 1)}, sizes[p])
				m.kqw[name] = &kQuantTensor{kind: kindIQ2XXS, raw: raw}
			}
		}
	}
	return m
}

func v41WireWant(m *Model, layer int, experts []int) []byte {
	var out []byte
	for _, e := range experts {
		for _, name := range v41PrefillExpertNames(layer, e) {
			out = append(out, m.kqw[name].raw...)
		}
	}
	return out
}

func v41WireSession(t *testing.T, m *Model, be *v41WireFake) (*Session, *v41ForwardState) {
	t.Helper()
	t.Setenv(v41PrefillRoutedGateEnv, "1")
	t.Setenv(v41PrefillUbatchEnv, "64")
	s := &Session{M: m, Backend: be}
	st := &v41ForwardState{}
	s.v41InstallPrefillRouted(st)
	return s, st
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillWireInstallPacksWholeLayerAndPreparesOnce(t *testing.T) {
	const L, E, H, I = 2, 3, 6, 5
	m := v41WireModel(L, E, H, I)
	be := &v41WireFake{v41FusedFake: v41FusedFake{qualified: true}}
	_, st := v41WireSession(t, m, be)
	src := st.prefillRoutedSource
	if src == nil {
		t.Fatal("installer did not bind a raw blob source")
	}
	if src.Dtype != compute.IQ2_XXS {
		t.Fatalf("source dtype = %v, want IQ2_XXS", src.Dtype)
	}
	perLayer := 0
	for _, n := range []int{4 * I, 4 * I, 4 * H} {
		perLayer += n * E
	}
	if be.prepCalls != 1 {
		t.Fatalf("prepare calls = %d, want 1", be.prepCalls)
	}
	if want := [6]int{64, E, H, I, perLayer, 0}; be.prepArgs != want {
		t.Fatalf("prepare args = %v, want %v", be.prepArgs, want)
	}
	all := v41PrefillAllExperts(E)
	for l := 0; l < L; l++ {
		got, err := src.Blob(l, all)
		if err != nil {
			t.Fatalf("layer %d blob: %v", l, err)
		}
		if !bytes.Equal(got, v41WireWant(m, l, all)) {
			t.Fatalf("layer %d whole-layer blob bytes differ from gate|up|down per expert", l)
		}
		again, _ := src.Blob(l, all)
		if &again[0] != &got[0] {
			t.Fatalf("layer %d whole-layer blob was rebuilt instead of served from the cache", l)
		}
	}
	sub, err := src.Blob(1, []int{2, 0})
	if err != nil {
		t.Fatalf("subset blob: %v", err)
	}
	if !bytes.Equal(sub, v41WireWant(m, 1, []int{2, 0})) {
		t.Fatal("subset blob is not packed in the given expert order")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillWireInstallFailsClosed(t *testing.T) {
	const L, E, H, I = 2, 2, 4, 3
	cases := map[string]func(t *testing.T) (*Model, *v41WireFake, bool){
		"gate unset": func(t *testing.T) (*Model, *v41WireFake, bool) {
			t.Setenv(v41PrefillRoutedGateEnv, "0")
			return v41WireModel(L, E, H, I), &v41WireFake{v41FusedFake: v41FusedFake{qualified: true}}, false
		},
		"backend unqualified": func(t *testing.T) (*Model, *v41WireFake, bool) {
			return v41WireModel(L, E, H, I), &v41WireFake{}, false
		},
		"prepare refused": func(t *testing.T) (*Model, *v41WireFake, bool) {
			be := &v41WireFake{v41FusedFake: v41FusedFake{qualified: true}, prepErr: fmt.Errorf("vram")}
			return v41WireModel(L, E, H, I), be, true
		},
		"projection not resident": func(t *testing.T) (*Model, *v41WireFake, bool) {
			m := v41WireModel(L, E, H, I)
			for l := 0; l < L; l++ {
				delete(m.kqw, layerName(l, "ffn.experts.1.w2.weight"))
			}
			return m, &v41WireFake{v41FusedFake: v41FusedFake{qualified: true}}, false
		},
	}
	for name, setup := range cases {
		t.Run(name, func(t *testing.T) {
			m, be, wantPrepare := setup(t)
			t.Setenv(v41PrefillUbatchEnv, "64")
			if name != "gate unset" {
				t.Setenv(v41PrefillRoutedGateEnv, "1")
			}
			s := &Session{M: m, Backend: be}
			st := &v41ForwardState{}
			s.v41InstallPrefillRouted(st)
			if st.prefillRoutedSource != nil {
				t.Fatal("refused installer left a blob source bound")
			}
			if wantPrepare != (be.prepCalls == 1) {
				t.Fatalf("prepare calls = %d, want prepared=%v", be.prepCalls, wantPrepare)
			}
		})
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillBlobCacheKeepsTwoLayers(t *testing.T) {
	c := &v41PrefillBlobCache{}
	builds := map[int]int{}
	build := func(l int) func() ([]byte, error) {
		return func() ([]byte, error) {
			builds[l]++
			return []byte{byte(l)}, nil
		}
	}
	for _, l := range []int{0, 1, 0, 1, 2} {
		if _, err := c.get(l, build(l)); err != nil {
			t.Fatal(err)
		}
	}
	if builds[0] != 1 || builds[1] != 1 || builds[2] != 1 {
		t.Fatalf("builds = %v, want each layer once", builds)
	}
	if _, err := c.get(0, build(0)); err != nil {
		t.Fatal(err)
	}
	if builds[0] != 2 {
		t.Fatalf("layer 0 builds = %d after being dropped, want 2", builds[0])
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillExpandGroupsWholeLayer(t *testing.T) {
	picks := [][]routePick{
		{{expert: 2, weight: 0.5}},
		{{expert: 2, weight: 0.25}, {expert: 0, weight: 1}},
	}
	g, err := v41PrefillRoutedGroups(picks, 4)
	if err != nil {
		t.Fatal(err)
	}
	full := v41PrefillExpandGroups(g, 4)
	if fmt.Sprint(full.Experts) != "[0 1 2 3]" {
		t.Fatalf("experts = %v, want every expert in id order", full.Experts)
	}
	if fmt.Sprint(full.GroupOff) != "[0 1 1 3 3]" {
		t.Fatalf("group offsets = %v, want [0 1 1 3 3]", full.GroupOff)
	}
	if fmt.Sprint(full.Rows) != "[1 0 1]" {
		t.Fatalf("rows = %v, want [1 0 1]", full.Rows)
	}
	if fmt.Sprint(full.Weights) != "[1 0.5 0.25]" {
		t.Fatalf("weights = %v, want [1 0.5 0.25]", full.Weights)
	}
}

func v41WireStageEvents(events []string) []string {
	var out []string
	for _, e := range events {
		if strings.HasPrefix(e, "stage:") || strings.HasPrefix(e, "release:") {
			out = append(out, e)
		}
	}
	return out
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillAdvancePrefetchOrdering(t *testing.T) {
	const L, E, H = 3, 4, 8
	blobLen := func(l int) int { return 100 + 10*l }
	run := func(t *testing.T, seq int) *v41FusedFake {
		fake := &v41FusedFake{qualified: true}
		stats := &v41PrefillRoutedStats{}
		p := newV41PrefillRoutedPipeline(fake, stats, 8)
		picks := make([][]routePick, seq)
		for tok := range picks {
			picks[tok] = []routePick{{expert: tok % E, weight: 1}}
		}
		for l := 0; l < L; l++ {
			groups, err := v41PrefillRoutedGroups(picks, E)
			if err != nil {
				t.Fatal(err)
			}
			groups = v41PrefillExpandGroups(groups, E)
			blob := make([]byte, blobLen(l))
			var next func() ([]byte, error)
			if l+1 < L {
				next = func() ([]byte, error) { return make([]byte, blobLen(l+1)), nil }
			}
			if err := p.advance(l, seq, next); err != nil {
				t.Fatalf("layer %d advance: %v", l, err)
			}
			x := v41HookRows(seq, H)
			if _, handled, err := p.compute(v41PrefillRoutedLayerPlan{Layer: l, Dtype: compute.IQ2_XXS, H: H, I: H, E: E, Groups: groups, Blob: blob, X: x}); err != nil || !handled {
				t.Fatalf("layer %d compute handled=%v err=%v", l, handled, err)
			}
		}
		if err := p.drain(); err != nil {
			t.Fatal(err)
		}
		return fake
	}

	t.Run("whole-layer prefetch crosses layers", func(t *testing.T) {
		fake := run(t, 512)
		want := []string{
			"stage:110", // advance(0) prefetches layer 1 before layer 0 computes
			"stage:100", // compute(0) stages layer 0 (not prefetched: it is the first layer)
			"release:2", // layer 0 done
			"stage:120", // advance(1) prefetches layer 2 while layer 1 is still to compute
			"release:1", // layer 1 done; its prefetched handle is consumed, not staged again
			"release:3", // layer 2 done; no prefetch past the last layer
		}
		if got := v41WireStageEvents(fake.events); fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("stage/release events = %v, want %v", got, want)
		}
	})

	t.Run("short window stages per layer", func(t *testing.T) {
		fake := run(t, 511)
		want := []string{"stage:100", "release:1", "stage:110", "release:2", "stage:120", "release:3"}
		if got := v41WireStageEvents(fake.events); fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("stage/release events = %v, want %v", got, want)
		}
	})
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillForwardDrainReleasesPrefetch(t *testing.T) {
	fake := &v41FusedFake{qualified: true}
	st := &v41ForwardState{}
	p := st.prefillRoutedPipeline(fake, &v41PrefillRoutedStats{}, 8)
	if err := p.prefetch(4, make([]byte, 32)); err != nil {
		t.Fatal(err)
	}
	if err := st.drainPrefillRouted(); err != nil {
		t.Fatal(err)
	}
	if st.prefillPipe != nil {
		t.Fatal("drain left the forward's pipeline bound")
	}
	if got := v41WireStageEvents(fake.events); fmt.Sprint(got) != "[stage:32 release:1]" {
		t.Fatalf("events = %v, want the prefetch released at forward end", got)
	}
	if err := (*v41ForwardState)(nil).drainPrefillRouted(); err != nil {
		t.Fatalf("nil state drain: %v", err)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillWireInstallPerLayerMixedDtype(t *testing.T) {
	const L, E, H, I = 4, 3, 8, 4
	m := v41WireModel(L, E, H, I)
	m.kqw[layerName(1, "ffn.experts.0.w2.weight")].kind = kindIQ2XS
	for e := 0; e < E; e++ {
		for _, name := range v41PrefillExpertNames(2, e) {
			m.kqw[name].kind = kindIQ2XS
		}
	}
	be := &v41WireFake{v41FusedFake: v41FusedFake{qualified: true}}
	s, st := v41WireSession(t, m, be)
	st.callbackOwner = s
	src := st.prefillRoutedSource
	if src == nil {
		t.Fatal("mixed dtype on layer 1 disabled batched prefill for all layers")
	}
	if be.prepCalls != 1 {
		t.Fatalf("prepare calls = %d, want 1", be.prepCalls)
	}
	if len(src.LayerDtype) != 3 {
		t.Fatalf("admitted layers = %v, want 3 uniform layers (0, 2, 3)", src.LayerDtype)
	}
	if src.LayerDtype[0] != compute.IQ2_XXS || src.LayerDtype[2] != compute.IQ2_XS || src.LayerDtype[3] != compute.IQ2_XXS {
		t.Fatalf("layer dtypes = %v, want {0:IQ2_XXS, 2:IQ2_XS, 3:IQ2_XXS}", src.LayerDtype)
	}
	if _, ok := src.LayerDtype[1]; ok {
		t.Fatal("mixed-dtype layer 1 was admitted")
	}
	picks := [][]routePick{
		{{expert: 0, weight: 0.6}, {expert: 1, weight: 0.4}},
		{{expert: 1, weight: 0.5}, {expert: 2, weight: 0.5}},
		{{expert: 0, weight: 0.7}, {expert: 2, weight: 0.3}},
	}
	rows := v41HookRows(3, H)
	wantHandled := [L]bool{true, false, true, true}
	for l := 0; l < L; l++ {
		out, handled, err := m.v41PrefillRoutedFused(v41LayerMoEInput{l: l, H: H, st: st}, st, rows, picks)
		if err != nil {
			t.Fatalf("layer %d unexpected err: %v", l, err)
		}
		if handled != wantHandled[l] {
			t.Fatalf("layer %d handled=%v, want %v", l, handled, wantHandled[l])
		}
		if handled && len(out) != len(rows) {
			t.Fatalf("layer %d rows=%d, want %d", l, len(out), len(rows))
		}
	}
	if st.prefillRouted.Layers != 3 {
		t.Fatalf("fused layers = %d, want 3", st.prefillRouted.Layers)
	}
	if st.prefillRouted.Fallbacks[v41PrefillReasonDtype] != 1 {
		t.Fatalf("dtype fallbacks = %d, want 1 (layer 1 only)", st.prefillRouted.Fallbacks[v41PrefillReasonDtype])
	}
	if st.prefillRouted.Fallbacks[v41PrefillReasonBlobError] != 0 {
		t.Fatalf("blob error fallbacks = %d, want 0", st.prefillRouted.Fallbacks[v41PrefillReasonBlobError])
	}
	if err := st.drainPrefillRouted(); err != nil {
		t.Fatalf("drain: %v", err)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestV41PrefillWireInstallGuardsLazyVRAMOverAllocation(t *testing.T) {
	const L, E, H, I = 2, 3, 256, 256
	maxBlob := int64(E * (4*I + 4*I + 4*H))
	need := v41PrefillStagingNeed(maxBlob, int64(H)*int64(I)*2)

	t.Run("refuses when staging exceeds planned device ring budget", func(t *testing.T) {
		m := v41WireModel(L, E, H, I)
		be := &v41CapacityWireFake{
			v41WireFake: v41WireFake{v41FusedFake: v41FusedFake{qualified: true}},
			total:       10 * need,
			free:        10 * need,
		}
		s := &Session{M: m, Backend: be, ExpertRingBytes: need - 1}
		st := &v41ForwardState{}
		t.Setenv(v41PrefillRoutedGateEnv, "1")
		t.Setenv(v41PrefillUbatchEnv, "64")
		s.v41InstallPrefillRouted(st)
		if st.prefillRoutedSource != nil || be.prepCalls != 0 {
			t.Fatalf("installed despite need=%d > ring=%d: source=%v prepCalls=%d", need, s.ExpertRingBytes, st.prefillRoutedSource != nil, be.prepCalls)
		}
		if got := st.prefillRouted.Fallbacks[v41PrefillReasonStagingBudget]; got != 1 {
			t.Fatalf("staging_budget_refused = %d, want 1", got)
		}
	})

	t.Run("refuses when unmaterialized dense and KV leave insufficient VRAM", func(t *testing.T) {
		m := v41WireModel(L, E, H, I)
		m.Cfg.NumKVHeads = 8
		m.Cfg.HeadDim = 128
		m.Cfg.MaxPositionEmbeddings = 1024
		m.q4kw = map[string]*q4kTensor{
			"blk.0.attn_q.weight": {lazy: &LazyQ4KRange{Bytes: int(need)}},
		}
		kvReserve := m.Cfg.KVCacheBytesAtBits(1024, 16)
		if kvReserve <= 0 {
			t.Fatalf("kvReserve = %d, want > 0", kvReserve)
		}
		be := &v41CapacityWireFake{
			v41WireFake: v41WireFake{v41FusedFake: v41FusedFake{qualified: true}},
			total:       4 * need,
			free:        2*need + kvReserve - 1,
		}
		s := &Session{M: m, Backend: be}
		st := &v41ForwardState{}
		t.Setenv(v41PrefillRoutedGateEnv, "1")
		t.Setenv(v41PrefillUbatchEnv, "64")
		s.v41InstallPrefillRouted(st)
		if st.prefillRoutedSource != nil || be.prepCalls != 0 {
			t.Fatalf("installed despite lazy dense+KV reserve: source=%v prepCalls=%d", st.prefillRoutedSource != nil, be.prepCalls)
		}
		if got := st.prefillRouted.Fallbacks[v41PrefillReasonStagingBudget]; got != 1 {
			t.Fatalf("staging_budget_refused = %d, want 1", got)
		}
	})

	t.Run("admits when post-materialization free VRAM and ring budget suffice", func(t *testing.T) {
		m := v41WireModel(L, E, H, I)
		m.Cfg.NumKVHeads = 8
		m.Cfg.HeadDim = 128
		m.Cfg.MaxPositionEmbeddings = 1024
		m.q4kw = map[string]*q4kTensor{
			"blk.0.attn_q.weight": {lazy: &LazyQ4KRange{Bytes: int(need)}},
		}
		kvReserve := m.Cfg.KVCacheBytesAtBits(1024, 16)
		ring := need
		be := &v41CapacityWireFake{
			v41WireFake: v41WireFake{v41FusedFake: v41FusedFake{qualified: true}},
			total:       4*need + kvReserve,
			free:        3*need + kvReserve,
		}
		s := &Session{M: m, Backend: be, ExpertRingBytes: ring}
		st := &v41ForwardState{}
		t.Setenv(v41PrefillRoutedGateEnv, "1")
		t.Setenv(v41PrefillUbatchEnv, "64")
		s.v41InstallPrefillRouted(st)
		if st.prefillRoutedSource == nil || be.prepCalls != 1 {
			t.Fatalf("refused despite sufficient post-materialization VRAM: source=%v prepCalls=%d", st.prefillRoutedSource != nil, be.prepCalls)
		}
	})

	t.Run("ignores host denseResidentBoundBytes ceiling", func(t *testing.T) {
		m := v41WireModel(L, E, H, I)
		m.denseResidentBoundBytes = 100 * need
		be := &v41CapacityWireFake{
			v41WireFake: v41WireFake{v41FusedFake: v41FusedFake{qualified: true}},
			total:       4 * need,
			free:        3 * need,
		}
		s := &Session{M: m, Backend: be, ExpertRingBytes: need}
		st := &v41ForwardState{}
		t.Setenv(v41PrefillRoutedGateEnv, "1")
		t.Setenv(v41PrefillUbatchEnv, "64")
		s.v41InstallPrefillRouted(st)
		if st.prefillRoutedSource == nil || be.prepCalls != 1 {
			t.Fatalf("refused due to host denseResidentBoundBytes=%d: source=%v prepCalls=%d", m.denseResidentBoundBytes, st.prefillRoutedSource != nil, be.prepCalls)
		}
	})
}
