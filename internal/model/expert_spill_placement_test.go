package model

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func expertSpillTestModel(moeLayers []int, denseLayers []int, experts, bytesPerWeight int) *Model {
	m := &Model{q4kw: map[string]*q4kTensor{}}
	put := func(name string) {
		m.q4kw[name] = &q4kTensor{raw: make([]byte, bytesPerWeight)}
	}
	for _, l := range append(append([]int{}, denseLayers...), moeLayers...) {
		put(layerName(l, "self_attn.q_proj.weight"))
	}
	for _, l := range moeLayers {
		put(routerName(l))
		for e := 0; e < experts; e++ {
			for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
				put(expertName(l, e, suffix))
			}
		}
	}
	put("lm_head.weight")
	return m
}

func TestExpertSpillLayersAreMoEOrdinals(t *testing.T) {
	m := expertSpillTestModel([]int{2, 3, 4, 5}, []int{0, 1}, 2, 128)

	got := m.MoEExpertLayers()
	want := []int{2, 3, 4, 5}
	if len(got) != len(want) {
		t.Fatalf("MoEExpertLayers() = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("MoEExpertLayers() = %v, want %v (ascending MoE ordinals, dense prefix excluded)", got, want)
		}
	}

	s := &Session{M: m, CPUOffloadExperts: true, ExpertSpillLayers: 2}
	onHost := s.expertSpillOnHost()
	cases := []struct {
		name string
		want bool
	}{
		{expertName(2, 0, "gate_proj.weight"), true},                  // first spilled MoE layer
		{expertName(3, 1, "down_proj.weight"), true},                  // second spilled MoE layer
		{expertName(4, 0, "up_proj.weight"), false},                   // kept on the device
		{expertName(5, 1, "gate_proj.weight"), false},                 // kept on the device
		{"model.layers.2.mlp.shared_experts.gate_proj.weight", false}, // device-pinned: shared expert regardless of spill grade
		{"model.layers.5.mlp.shared_experts.gate_proj.weight", false}, // ...same on a kept layer
		{routerName(2), false},                                        // the router is dense: never spills
		{layerName(0, "self_attn.q_proj.weight"), false},
		{layerName(2, "self_attn.q_proj.weight"), false},
		{"lm_head.weight", false},
	}
	for _, c := range cases {
		if got := onHost(c.name); got != c.want {
			t.Errorf("graded onHost(%q) = %v, want %v", c.name, got, c.want)
		}
	}
}

// fak-test:runtime fast est=1s lane=default
func TestExpertSpillQ2ResidentLayers(t *testing.T) {
	for _, mixed := range []bool{false, true} {
		name := "q2_only"
		if mixed {
			name = "mixed_stores"
		}
		t.Run(name, func(t *testing.T) {
			shared := "model.layers.1.mlp.shared_experts.gate_proj.weight"
			dense := layerName(0, "self_attn.q_proj.weight")
			m := &Model{q2w: map[string]*q2Tensor{
				expertName(6, 0, "up_proj.weight"):   {raw: make([]byte, 34)},
				expertName(2, 0, "gate_proj.weight"): {q: make([]byte, 8), d: []float32{1}},
				expertName(4, 0, "down_proj.weight"): {raw: make([]byte, 34)},
				shared:                               {raw: make([]byte, 34)},
				dense:                                {raw: make([]byte, 34)},
				"lm_head.weight":                     {raw: make([]byte, 34)},
			}}
			want := []int{2, 4, 6}
			if mixed {
				m.q4kw = map[string]*q4kTensor{
					expertName(4, 1, "up_proj.weight"): {raw: make([]byte, 144)},
					expertName(8, 0, "up_proj.weight"): {raw: make([]byte, 144)},
				}
				want = append(want, 8)
			}
			replicated, expert, resident := m.MoEResidentWeightBytes()
			if !resident || expert <= 0 {
				t.Fatalf("fixture has no routed resident bytes: resident=%v expert=%d", resident, expert)
			}
			p, ok, err := m.ResolveExpertSpillPlacement(replicated+expert, 2)
			if err != nil || !ok {
				t.Fatalf("ResolveExpertSpillPlacement: ok=%v err=%v", ok, err)
			}
			if p.Budget.MoELayers != len(want) || p.Fit.SpillLayers != 2 || !p.Fit.Fits {
				t.Fatalf("placement = %+v, want %d MoE layers and two spilled", p, len(want))
			}
			got := m.MoEExpertLayers()
			if len(got) != len(want) {
				t.Fatalf("MoEExpertLayers() = %v, want %v", got, want)
			}
			for i, layer := range want {
				if got[i] != layer {
					t.Fatalf("MoEExpertLayers() = %v, want sorted unique %v", got, want)
				}
			}
			s := &Session{M: m}
			s.ApplyExpertSpillPlacement(p)
			if !s.CPUOffloadExperts || s.ExpertSpillLayers != 2 || s.ExpertRingBytes != p.RingBytes {
				t.Fatal("resolved placement was not installed")
			}
			onHost := s.expertSpillOnHost()
			for i, layer := range want {
				if got := onHost(expertName(layer, 0, "gate_proj.weight")); got != (i < 2) {
					t.Errorf("layer %d host placement = %v, want %v", layer, got, i < 2)
				}
			}
			for _, name := range []string{shared, dense, "lm_head.weight"} {
				if onHost(name) {
					t.Errorf("non-routed Q2 tensor %q was spilled", name)
				}
			}
		})
	}
}

func TestExpertSpillUngradedMatchesLegacyPredicate(t *testing.T) {
	m := expertSpillTestModel([]int{0, 1, 2}, nil, 2, 64)
	routedNames := []string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(2, 1, "down_proj.weight"),
	}
	sharedName := "model.layers.1.mlp.shared_experts.up_proj.weight"
	deviceNames := []string{
		routerName(0),
		layerName(1, "self_attn.q_proj.weight"),
		"lm_head.weight",
		"model.embed_tokens.weight", // no layer ordinal at all
	}
	for _, n := range []int{0, -1, 3, 99} {
		s := &Session{M: m, CPUOffloadExperts: true, ExpertSpillLayers: n}
		onHost := s.expertSpillOnHost()
		for _, name := range routedNames {
			if got, want := onHost(name), isExpertWeight(name); got != want {
				t.Errorf("ExpertSpillLayers=%d: onHost(%q) = %v, want the ungraded isExpertWeight = %v", n, name, got, want)
			}
		}
		if onHost(sharedName) {
			t.Errorf("ExpertSpillLayers=%d: onHost(%q) = true, want false (shared expert is device-pinned, #1304)", n, sharedName)
		}
		for _, name := range deviceNames {
			if onHost(name) {
				t.Errorf("ExpertSpillLayers=%d: onHost(%q) = true, want false (dense weight stays device)", n, name)
			}
		}
	}
}

func TestGradedSpillRoutesOnlyTheFirstLayersToHost(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if layers := m.MoEExpertLayers(); len(layers) != 2 {
		t.Fatalf("fixture has MoE layers %v, want exactly 2 so a grade of 1 is a real interior split", layers)
	}

	s := m.NewSession()
	s.CPUOffloadExperts = true
	s.ExpertSpillLayers = 1
	host := newRecordingKernel(residentKernel{m})
	device := newRecordingKernel(residentKernel{m})
	k := splitKernel{host: host, device: device, onHost: s.expertSpillOnHost()}

	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32(i)*0.01 - 0.1
	}
	prepped := k.prep(x)
	cases := []struct {
		name       string
		out, in    int
		wantOnHost bool
	}{
		{expertName(0, 0, "gate_proj.weight"), m.Cfg.IntermediateSize, H, true},
		{expertName(0, 1, "up_proj.weight"), m.Cfg.IntermediateSize, H, true},
		{expertName(1, 0, "gate_proj.weight"), m.Cfg.IntermediateSize, H, false},
		{expertName(1, 1, "up_proj.weight"), m.Cfg.IntermediateSize, H, false},
		{routerName(0), m.Cfg.NumExperts, H, false},
		{routerName(1), m.Cfg.NumExperts, H, false},
	}
	for _, c := range cases {
		got := k.mul(c.name, prepped, c.out, c.in)
		want := residentKernel{m}.mul(c.name, prepped, c.out, c.in)
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("%s: graded split changed the arithmetic at %d (%v != %v)", c.name, i, got[i], want[i])
			}
		}
		if c.wantOnHost && (!host.saw(c.name) || device.saw(c.name)) {
			t.Errorf("%s: want HOST (spilled layer), host=%v device=%v", c.name, host.saw(c.name), device.saw(c.name))
		}
		if !c.wantOnHost && (host.saw(c.name) || !device.saw(c.name)) {
			t.Errorf("%s: want DEVICE (kept layer), host=%v device=%v", c.name, host.saw(c.name), device.saw(c.name))
		}
	}

	prompt := []int{3, 17, 5, 23}
	lPlain := m.NewSession().Prefill(prompt)
	sG := m.NewSession()
	sG.CPUOffloadExperts = true
	sG.ExpertSpillLayers = 1
	lGraded := sG.Prefill(prompt)
	if d, at := maxAbsDiff(lPlain, lGraded); d != 0 {
		t.Fatalf("graded-spill forward max|Δ|=%.3e at %d != 0 — the grade is not a pure placement decision", d, at)
	}
}

func TestPlanExpertSpillSizesFromResidentBytes(t *testing.T) {
	const (
		perWeight = 1024
		experts   = 2
		moe       = 4
	)
	m := expertSpillTestModel([]int{0, 1, 2, 3}, nil, experts, perWeight)
	replicated, expert, ok := m.MoEResidentWeightBytes()
	if !ok {
		t.Fatal("MoEResidentWeightBytes reports nothing resident on a model built with expert weights")
	}
	perLayer := int64(experts * 3 * perWeight)
	if expert != perLayer*moe {
		t.Fatalf("expert bytes = %d, want %d (%d layers x %d)", expert, perLayer*moe, moe, perLayer)
	}

	b, ok := m.ExpertSpillBudgetFor(replicated + expert)
	if !ok {
		t.Fatal("ExpertSpillBudgetFor: not sizeable on a loaded MoE model")
	}
	if b.MoELayers != moe || b.ExpertBytesPerLayer != perLayer || b.DeviceBaseBytes != replicated {
		t.Fatalf("budget = %+v, want MoELayers=%d perLayer=%d base=%d", b, moe, perLayer, replicated)
	}

	fits, ok, err := m.ResolveExpertSpillPlacement(replicated+expert, -1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(auto, generous): ok=%v err=%v", ok, err)
	}
	if fits.Fit.SpillLayers != 0 || !fits.Fit.Fits {
		t.Fatalf("generous budget: spill=%d fits=%v, want 0/true", fits.Fit.SpillLayers, fits.Fit.Fits)
	}
	if fits.RingBytes != expert {
		t.Fatalf("generous budget ring = %d, want the full expert bulk %d", fits.RingBytes, expert)
	}

	tight := replicated + 2*perLayer
	p, ok, err := m.ResolveExpertSpillPlacement(tight, -1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(auto, tight): ok=%v err=%v", ok, err)
	}
	if p.Fit.SpillLayers != 2 || !p.Fit.Fits {
		t.Fatalf("tight budget: spill=%d fits=%v, want 2/true", p.Fit.SpillLayers, p.Fit.Fits)
	}
	if p.RingBytes != 2*perLayer {
		t.Fatalf("tight budget ring = %d, want the leftover headroom %d", p.RingBytes, 2*perLayer)
	}
	if p.Fit.DeviceResidentBytes > tight {
		t.Fatalf("planned device residency %d exceeds the budget %d", p.Fit.DeviceResidentBytes, tight)
	}

	s := &Session{M: m}
	s.ApplyExpertSpillPlacement(p)
	if !s.CPUOffloadExperts || s.ExpertSpillLayers != 2 || s.ExpertRingBytes != p.RingBytes {
		t.Fatalf("applied plan: offload=%v spill=%d ring=%d, want true/2/%d", s.CPUOffloadExperts, s.ExpertSpillLayers, s.ExpertRingBytes, p.RingBytes)
	}
	sz := &Session{M: m}
	sz.ApplyExpertSpillPlacement(fits)
	if sz.CPUOffloadExperts {
		t.Fatal("a zero-layer spill turned the CPU-offload split on")
	}
	if sz.ExpertRingBytes != fits.RingBytes {
		t.Fatalf("zero-layer plan ring = %d, want %d", sz.ExpertRingBytes, fits.RingBytes)
	}

	starved, ok, err := m.ResolveExpertSpillPlacement(replicated/2, -1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(auto, starved): ok=%v err=%v", ok, err)
	}
	if starved.Fit.SpillLayers != moe || starved.Fit.Fits {
		t.Fatalf("starved budget: spill=%d fits=%v, want %d/false", starved.Fit.SpillLayers, starved.Fit.Fits, moe)
	}
	if starved.RingBytes != 0 {
		t.Fatalf("starved budget ring = %d, want 0", starved.RingBytes)
	}

	if _, ok, err := (&Model{q4kw: map[string]*q4kTensor{"lm_head.weight": {raw: make([]byte, 32)}}}).ResolveExpertSpillPlacement(1<<30, -1); ok || err != nil {
		t.Fatalf("dense model: ok=%v err=%v, want false/nil", ok, err)
	}
}

func TestPlanExpertSpillRefusesOutOfRangeN(t *testing.T) {
	m := expertSpillTestModel([]int{0, 1, 2}, nil, 2, 256)
	if _, _, err := m.ResolveExpertSpillPlacement(1<<30, 4); err == nil {
		t.Fatal("ResolveExpertSpillPlacement(N=4) on a 3-MoE-layer model returned no error")
	} else {
		var rangeErr *ExpertSpillRangeError
		if !errors.As(err, &rangeErr) {
			t.Fatalf("ResolveExpertSpillPlacement(N=4) error = %v, want *ExpertSpillRangeError", err)
		}
		if rangeErr.N != 4 || rangeErr.Layers != 3 {
			t.Fatalf("range error = %+v, want N=4 Layers=3", rangeErr)
		}
	}
	p, ok, err := m.ResolveExpertSpillPlacement(1<<30, 1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(N=1): ok=%v err=%v", ok, err)
	}
	if p.Fit.SpillLayers != 1 {
		t.Fatalf("explicit N=1 resolved to spill=%d", p.Fit.SpillLayers)
	}
}

// fak-test:runtime fast est=1ms lane=default
func TestApplyExpertSpillPlacementReplacesDispatch(t *testing.T) {
	layers := []int{2, 5, 8, 11}
	m := expertSpillTestModel(layers, []int{0, 1}, 2, 128)
	plans := make([]ExpertSpillPlacement, len(layers)+1)
	for n := range plans {
		p, ok, err := m.ResolveExpertSpillPlacement(1<<30, n)
		if err != nil || !ok {
			t.Fatalf("resolve spill=%d: ok=%v err=%v", n, ok, err)
		}
		plans[n] = p
	}

	for _, tc := range []struct {
		name    string
		backend compute.Backend
	}{
		{name: "resident"},
		{name: "backend", backend: compute.Default()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &Session{M: m, Backend: tc.backend, CPUOffloadExperts: true}
			if _, ok := s.glmDsaMatKernel().(splitKernel); !ok {
				t.Fatal("ungraded legacy offload no longer selects the split")
			}
			for _, n := range []int{0, 1, 2, 0, 4, 0} {
				p := plans[n]
				s.ApplyExpertSpillPlacement(p)
				if s.CPUOffloadExperts != (n > 0) || s.ExpertSpillLayers != n || s.ExpertRingBytes != p.RingBytes {
					t.Errorf("spill=%d: offload=%v layers=%d ring=%d; want %v/%d/%d", n,
						s.CPUOffloadExperts, s.ExpertSpillLayers, s.ExpertRingBytes, n > 0, n, p.RingBytes)
				}
				k := s.glmDsaMatKernel()
				split, isSplit := k.(splitKernel)
				if isSplit != (n > 0) {
					t.Errorf("spill=%d: selected %T, want split=%v", n, k, n > 0)
					continue
				}
				if !isSplit {
					if tc.backend != nil {
						if _, ok := k.(backendKernel); !ok {
							t.Errorf("zero spill selected %T, want all-device backendKernel", k)
						}
					} else if _, ok := k.(sessionResidentKernel); !ok {
						t.Errorf("zero spill selected %T, want sessionResidentKernel", k)
					}
					continue
				}
				for i, layer := range layers {
					name := expertName(layer, 0, "gate_proj.weight")
					if got := split.onHost(name); got != (i < n) {
						t.Errorf("spill=%d: host(%s)=%v, want %v", n, name, got, i < n)
					}
				}
				if split.onHost("model.layers.2.mlp.shared_experts.gate_proj.weight") || split.onHost(routerName(2)) {
					t.Errorf("spill=%d: shared expert or router moved to host", n)
				}
			}
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestExpertSpillUnequalLayerBytes(t *testing.T) {
	cfg := Config{HiddenSize: 256, IntermediateSize: 256, NumExperts: 1, NumLayers: 2}
	b := NewQuantBuilder(cfg, false)

	lmHeadRaw := make([]byte, 256*256/256*144)
	if err := b.AddResidentQ4K("lm_head.weight", []int{256, 256}, lmHeadRaw); err != nil {
		t.Fatalf("AddResidentQ4K lm_head: %v", err)
	}

	for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
		name0 := expertName(0, 0, suffix)
		if err := b.AddResidentQ4K(name0, []int{256, 256}, make([]byte, 256*256/256*144)); err != nil {
			t.Fatalf("AddResidentQ4K layer 0: %v", err)
		}
		name1 := expertName(1, 0, suffix)
		if err := b.AddResidentQ6K(name1, []int{256, 256}, make([]byte, 256*256/256*kindQ6K.blockBytes())); err != nil {
			t.Fatalf("AddResidentQ6K layer 1: %v", err)
		}
	}

	m, err := b.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	replicated, expert, ok := m.MoEResidentWeightBytes()
	if !ok {
		t.Fatal("MoEResidentWeightBytes reports not resident")
	}
	const (
		q4Bytes = int64(110592)
		q6Bytes = int64(161280)
	)
	if expert != q4Bytes+q6Bytes {
		t.Fatalf("total expert bytes = %d, want %d", expert, q4Bytes+q6Bytes)
	}

	p1, ok, err := m.ResolveExpertSpillPlacement(replicated+138240, -1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(budget=replicated+138240): ok=%v err=%v", ok, err)
	}
	if p1.Fit.SpillLayers != 2 {
		t.Errorf("Case 1: AutoFit chose SpillLayers=%d, want 2", p1.Fit.SpillLayers)
	}
	if !p1.Fit.Fits {
		t.Errorf("Case 1: Fits=false, want true with N=2")
	}

	pExplicit1, ok, err := m.ResolveExpertSpillPlacement(replicated+138240, 1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(explicit N=1): ok=%v err=%v", ok, err)
	}
	if pExplicit1.Fit.DeviceResidentBytes != replicated+q6Bytes {
		t.Errorf("Case 1 (explicit N=1): DeviceResidentBytes = %d, want %d", pExplicit1.Fit.DeviceResidentBytes, replicated+q6Bytes)
	}
	if pExplicit1.Fit.HostSpillBytes != q4Bytes {
		t.Errorf("Case 1 (explicit N=1): HostSpillBytes = %d, want %d", pExplicit1.Fit.HostSpillBytes, q4Bytes)
	}
	if pExplicit1.Fit.Fits {
		t.Errorf("Case 1 (explicit N=1): Fits=true, want false because Q6_K (161280) > budget (138240)")
	}

	bRev := NewQuantBuilder(cfg, false)
	if err := bRev.AddResidentQ4K("lm_head.weight", []int{256, 256}, lmHeadRaw); err != nil {
		t.Fatalf("AddResidentQ4K lm_head: %v", err)
	}
	for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
		name0 := expertName(0, 0, suffix)
		if err := bRev.AddResidentQ6K(name0, []int{256, 256}, make([]byte, 256*256/256*kindQ6K.blockBytes())); err != nil {
			t.Fatalf("AddResidentQ6K layer 0: %v", err)
		}
		name1 := expertName(1, 0, suffix)
		if err := bRev.AddResidentQ4K(name1, []int{256, 256}, make([]byte, 256*256/256*144)); err != nil {
			t.Fatalf("AddResidentQ4K layer 1: %v", err)
		}
	}
	mRev, err := bRev.Build()
	if err != nil {
		t.Fatalf("Build rev: %v", err)
	}
	p2, ok, err := mRev.ResolveExpertSpillPlacement(replicated+120000, -1)
	if err != nil || !ok {
		t.Fatalf("ResolveExpertSpillPlacement(rev, budget=replicated+120000): ok=%v err=%v", ok, err)
	}
	if p2.Fit.SpillLayers != 1 {
		t.Errorf("Case 2: AutoFit chose SpillLayers=%d, want 1", p2.Fit.SpillLayers)
	}
	if !p2.Fit.Fits {
		t.Errorf("Case 2: Fits=false, want true with N=1")
	}
	if p2.Fit.DeviceResidentBytes != replicated+q4Bytes {
		t.Errorf("Case 2: DeviceResidentBytes = %d, want %d", p2.Fit.DeviceResidentBytes, replicated+q4Bytes)
	}
	if p2.Fit.HostSpillBytes != q6Bytes {
		t.Errorf("Case 2: HostSpillBytes = %d, want %d", p2.Fit.HostSpillBytes, q6Bytes)
	}
	if p2.RingBytes != q4Bytes {
		t.Errorf("Case 2: RingBytes = %d, want %d", p2.RingBytes, q4Bytes)
	}
}
