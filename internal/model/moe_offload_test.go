package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestIsExpertWeight(t *testing.T) {
	onHost := []string{
		expertName(0, 0, "gate_proj.weight"),                 // model.layers.0.mlp.experts.0.gate_proj.weight
		expertName(3, 7, "up_proj.weight"),                   // a different layer/expert
		expertName(1, 2, "down_proj.weight"),                 //
		expertName(0, 0, "gate_proj.bias"),                   // an expert bias rides with its GEMM
		"model.layers.5.mlp.shared_experts.gate_proj.weight", // shared expert
		"model.layers.5.mlp.shared_experts.down_proj.weight",
	}
	onDevice := []string{
		routerName(0),     // model.layers.0.mlp.gate.weight — the router stays on device
		routerBiasName(0), // mlp.gate.bias
		"model.layers.0.self_attn.q_a_proj.weight", // MLA projections
		"model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
		"model.layers.0.self_attn.kv_b_proj.weight",
		"model.layers.0.self_attn.o_proj.weight",
		"model.layers.0.self_attn.indexer.wk.weight", // learned-index projection
		"model.layers.0.self_attn.indexer.weights_proj.weight",
		"lm_head.weight",
		"model.embed_tokens.weight",
		"model.layers.0.mlp.gate_proj.weight", // a DENSE (non-MoE) MLP weight — not an expert
	}
	for _, n := range onHost {
		if !isExpertWeight(n) {
			t.Errorf("isExpertWeight(%q) = false, want true (expert weight should offload to host)", n)
		}
	}
	for _, n := range onDevice {
		if isExpertWeight(n) {
			t.Errorf("isExpertWeight(%q) = true, want false (dense weight must stay on the device)", n)
		}
	}
}

func TestExpertWeightClassification(t *testing.T) {
	router := routerName(0) // model.layers.0.mlp.gate.weight — the every-token dense router
	cases := []struct {
		desc                   string
		weight                 string
		wantRouted, wantShared bool
	}{
		{"routed gate", expertName(0, 0, "gate_proj.weight"), true, false},
		{"routed up (other layer/expert)", expertName(3, 7, "up_proj.weight"), true, false},
		{"routed down", expertName(1, 2, "down_proj.weight"), true, false},
		{"routed bias rides with its GEMM", expertName(0, 0, "gate_proj.bias"), true, false},
		{"shared gate", "model.layers.5.mlp.shared_experts.gate_proj.weight", false, true},
		{"shared down", "model.layers.5.mlp.shared_experts.down_proj.weight", false, true},
		{"router/gate weight", router, false, false},
		{"router bias", routerBiasName(0), false, false},
		{"dense (non-MoE) mlp weight", "model.layers.0.mlp.gate_proj.weight", false, false},
		{"V4 routed w1", "model.layers.0.ffn.experts.0.w1.weight", true, false},
		{"V4 routed w3 (other layer/expert)", "model.layers.3.ffn.experts.7.w3.weight", true, false},
		{"V4 routed w2", "model.layers.1.ffn.experts.2.w2.weight", true, false},
		{"V4 shared w1", "model.layers.5.ffn.shared_experts.w1.weight", false, true},
		{"V4 shared w3", "model.layers.5.ffn.shared_experts.w3.weight", false, true},
		{"V4 shared w2", "model.layers.5.ffn.shared_experts.w2.weight", false, true},
	}
	for _, c := range cases {
		gotRouted, gotShared := isRoutedExpertWeight(c.weight), isSharedExpertWeight(c.weight)
		if gotRouted != c.wantRouted {
			t.Errorf("%s: isRoutedExpertWeight(%q) = %v, want %v", c.desc, c.weight, gotRouted, c.wantRouted)
		}
		if gotShared != c.wantShared {
			t.Errorf("%s: isSharedExpertWeight(%q) = %v, want %v", c.desc, c.weight, gotShared, c.wantShared)
		}
		if gotRouted && gotShared {
			t.Errorf("%s: %q classified as BOTH routed and shared — the classes must be disjoint", c.desc, c.weight)
		}
		if got, want := isExpertWeight(c.weight), gotRouted || gotShared; got != want {
			t.Errorf("%s: isExpertWeight(%q) = %v, want OR of routed|shared = %v", c.desc, c.weight, got, want)
		}
	}
	if isRoutedExpertWeight(router) || isSharedExpertWeight(router) {
		t.Fatalf("router weight %q must classify as neither routed nor shared (it stays on the device), got routed=%v shared=%v",
			router, isRoutedExpertWeight(router), isSharedExpertWeight(router))
	}
}

type recordingKernel struct {
	inner matKernel
	names map[string]int
}

func newRecordingKernel(inner matKernel) *recordingKernel {
	return &recordingKernel{inner: inner, names: map[string]int{}}
}
func (k *recordingKernel) prep(x []float32) any { return k.inner.prep(x) }
func (k *recordingKernel) mul(name string, x any, out, in int) []float32 {
	k.names[name]++
	return k.inner.mul(name, x, out, in)
}
func (k *recordingKernel) saw(name string) bool { return k.names[name] > 0 }

func TestSplitKernelRoutesByPredicate(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	host := newRecordingKernel(residentKernel{m})
	device := newRecordingKernel(residentKernel{m})
	k := splitKernel{host: host, device: device, onHost: hostOffloadWeight}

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
		{"model.layers.0.mlp.shared_experts.gate_proj.weight", m.Cfg.MoEIntermediateSize * m.Cfg.NSharedExperts, H, false}, // shared expert is device-pinned (#1304)
		{routerName(0), m.Cfg.NumExperts, H, false},
		{"model.layers.0.self_attn.q_a_proj.weight", m.Cfg.QLoraRank, H, false},
	}
	for _, c := range cases {
		got := k.mul(c.name, prepped, c.out, c.in)
		want := residentKernel{m}.mul(c.name, prepped, c.out, c.in)
		if len(got) != len(want) {
			t.Fatalf("%s: split result len %d != reference %d", c.name, len(got), len(want))
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("%s: split routed result differs from direct residentKernel at %d (%v != %v)", c.name, i, got[i], want[i])
			}
		}
		if c.wantOnHost && !host.saw(c.name) {
			t.Errorf("%s: expected on HOST kernel, but host never saw it", c.name)
		}
		if c.wantOnHost && device.saw(c.name) {
			t.Errorf("%s: expert weight reached the DEVICE kernel (should be host-offloaded)", c.name)
		}
		if !c.wantOnHost && !device.saw(c.name) {
			t.Errorf("%s: expected on DEVICE kernel, but device never saw it", c.name)
		}
		if !c.wantOnHost && host.saw(c.name) {
			t.Errorf("%s: dense weight reached the HOST kernel (should stay on device)", c.name)
		}
	}
}

func TestGLMDsaCPUOffloadPlacementInvariance(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if !m.Cfg.isGLMMoeDsa() || !m.Cfg.IsMoE() {
		t.Fatalf("fixture is not a glm_moe_dsa MoE model (isGLMMoeDsa=%v IsMoE=%v)", m.Cfg.isGLMMoeDsa(), m.Cfg.IsMoE())
	}
	prompt := []int{3, 17, 5, 23}

	lPlain := m.NewSession().Prefill(prompt)
	sOff := m.NewSession()
	sOff.CPUOffloadExperts = true
	lOff := sOff.Prefill(prompt)

	if len(lPlain) != cfg.VocabSize || len(lOff) != cfg.VocabSize {
		t.Fatalf("logits shape plain=%d off=%d want vocab=%d", len(lPlain), len(lOff), cfg.VocabSize)
	}
	d, at := maxAbsDiff(lPlain, lOff)
	if d != 0 {
		t.Fatalf("CPU-offload (no backend) forward max|Δ|=%.3e at %d != 0 — the split is NOT a pure placement decision", d, at)
	}
	if a1, a2 := glmDsaArgmax(lPlain), glmDsaArgmax(lOff); a1 != a2 {
		t.Fatalf("CPU-offload argmax %d != plain argmax %d", a2, a1)
	}
	t.Logf("GLM-DSA CPU-offload placement-invariance: bit-exact vs plain host forward (max|Δ|=0, argmax-exact)")
}

func TestGLMDsaCPUOffloadHybridOverBackend(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	prompt := []int{3, 17, 5, 23}

	routedOnBackend := func(rec *recordingBackend) []string {
		var out []string
		for _, name := range rec.namesSeen() {
			if isRoutedExpertWeight(name) {
				out = append(out, name)
			}
		}
		return out
	}
	sharedOnBackend := func(rec *recordingBackend) []string {
		var out []string
		for _, name := range rec.namesSeen() {
			if isSharedExpertWeight(name) {
				out = append(out, name)
			}
		}
		return out
	}
	const sharedGate = "model.layers.0.mlp.shared_experts.gate_proj.weight"

	recAll := newRecordingBackend(compute.Default())
	sAll := m.NewBackendSession(recAll)
	lAll := sAll.Prefill(prompt)
	if len(routedOnBackend(recAll)) == 0 {
		t.Fatalf("all-device baseline ran NO routed expert on the backend — name probe is broken (seen=%v)", recAll.namesSeen())
	}
	if len(sharedOnBackend(recAll)) == 0 {
		t.Fatalf("all-device baseline ran NO shared expert on the backend — name probe is broken (seen=%v)", recAll.namesSeen())
	}

	recOff := newRecordingBackend(compute.Default())
	sOff := m.NewBackendSession(recOff)
	sOff.CPUOffloadExperts = true
	lOff := sOff.Prefill(prompt)

	if routed := routedOnBackend(recOff); len(routed) != 0 {
		t.Errorf("CPU-offload hybrid ran routed experts on the backend (should be host-offloaded): %v", routed)
	}
	if !recOff.sawName(sharedGate) {
		t.Errorf("CPU-offload hybrid did NOT run the shared expert %q on the backend — it must stay DEVICE-resident (#1304); shared seen=%v", sharedGate, sharedOnBackend(recOff))
	}
	if !recOff.saw(cfg.NumExperts, cfg.HiddenSize) {
		t.Errorf("CPU-offload hybrid did not run the router [%d,%d] on the backend — dense path wrongly offloaded", cfg.NumExperts, cfg.HiddenSize)
	}
	if !recOff.saw(cfg.QLoraRank, cfg.HiddenSize) {
		t.Errorf("CPU-offload hybrid did not run q_a_proj [%d,%d] on the backend — attention wrongly offloaded", cfg.QLoraRank, cfg.HiddenSize)
	}

	lCPU := m.NewSession().Prefill(prompt)
	if len(lCPU) != cfg.VocabSize || len(lOff) != cfg.VocabSize || len(lAll) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d off=%d all=%d want vocab=%d", len(lCPU), len(lOff), len(lAll), cfg.VocabSize)
	}
	if a := glmDsaArgmax(lOff); a != glmDsaArgmax(lCPU) {
		t.Fatalf("CPU-offload hybrid argmax %d != all-host argmax %d", a, glmDsaArgmax(lCPU))
	}
	d, at := maxAbsDiff(lCPU, lOff)
	if d > 1e-3 {
		t.Fatalf("CPU-offload hybrid forward max|Δ|=%.3e at %d (> 1e-3 f32-order floor) — routing bug", d, at)
	}
	t.Logf("GLM-DSA --n-cpu-moe hybrid on backend %q: routed experts host-offloaded (off the device), shared expert DEVICE-resident, router+attention on device; argmax-exact, max|Δ|=%.3e vs all-host", recOff.Name(), d)
}

func TestGLMDsaCPUOffloadRoutesIndexSelection(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	prompt := []int{3, 17, 5, 23}
	const next = 11 // the token decoded after the prompt — this is where glmDsaIndexStep runs

	rec := newRecordingBackend(compute.Default())
	if _, ok := compute.Backend(rec).(compute.DSAIndexBackend); !ok {
		t.Fatalf("recordingBackend over %q is not a DSAIndexBackend — the split's device side could not route index selection", rec.Name())
	}
	sOff := m.NewBackendSession(rec)
	sOff.CPUOffloadExperts = true // drives the splitKernel path, not the plain backendKernel
	sOff.Prefill(prompt)
	callsBefore, _ := rec.index()
	lOff := sOff.Step(next)

	calls, keys := rec.index()
	if calls == callsBefore {
		t.Fatalf("GLM-DSA index selection never reached the backend through the --n-cpu-moe split during decode (splitKernel did not forward indexSelect — still host-resident)")
	}
	if keys == 0 {
		t.Fatalf("GLM-DSA index selection reached the split backend but scored 0 keys (empty routing)")
	}

	sCPU := m.NewSession()
	sCPU.Prefill(prompt)
	lCPU := sCPU.Step(next)
	if len(lCPU) != cfg.VocabSize || len(lOff) != cfg.VocabSize {
		t.Fatalf("logits shape cpu=%d off=%d want vocab=%d", len(lCPU), len(lOff), cfg.VocabSize)
	}
	if a, ac := glmDsaArgmax(lOff), glmDsaArgmax(lCPU); a != ac {
		t.Fatalf("GLM-DSA offload decode (incl. index selection through the split) argmax %d != CPU argmax %d (selection flipped a key)", a, ac)
	}
	d, at := maxAbsDiff(lCPU, lOff)
	if d > 1e-3 {
		t.Fatalf("GLM-DSA offload decode max|Δ|=%.3e at %d (> 1e-3 f32-order floor) — split index-selection routing bug", d, at)
	}
	t.Logf("GLM-DSA index selection through --n-cpu-moe split on %q: %d DSAIndexSelect calls over %d scored keys during decode; argmax-exact, max|Δ|=%.3e vs all-host",
		rec.Name(), calls-callsBefore, keys, d)
}
