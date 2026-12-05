package model

import (
	"math"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func epGenMoeModel(experts, topk int) *Model {
	cfg := moeCfgForTest()
	cfg.NumExperts = experts
	cfg.NumExpertsPerTok = topk
	return NewSyntheticMoE(cfg)
}

func epMaxAbs(a, b []float32) float64 {
	var mx float64
	for i := range a {
		if d := math.Abs(float64(a[i] - b[i])); d > mx {
			mx = d
		}
	}
	return mx
}

func epCosine(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestExpertParallelRanks1MatchesMonolith(t *testing.T) {
	const E, K = 8, 4
	m := epGenMoeModel(E, K)
	mat := f32Kernel{m}
	layer := 0

	xn := make([]float32, m.Cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(math.Sin(float64(i)*0.3 + 1))
	}
	picks := route(m, layer, xn, mat)
	if len(picks) != K {
		t.Fatalf("router returned %d picks, want top-k=%d", len(picks), K)
	}

	mono := moeFFN{}.apply(m, layer, xn, mat)

	plan, err := ExpertParallelPlan(E, 1)
	if err != nil {
		t.Fatalf("ExpertParallelPlan: %v", err)
	}
	got, err := m.ExpertParallelDelta(layer, xn, mat, picks, plan, nil)
	if err != nil {
		t.Fatalf("ExpertParallelDelta: %v", err)
	}
	if mx := epMaxAbs(got, mono); mx != 0 {
		t.Fatalf("EP(ranks=1) vs monolith max|Δ|=%g, want 0 (bit-exact)", mx)
	}
	full, err := m.expertParallelGLMMoEDelta(layer, xn, mat, picks, plan, nil)
	if err != nil {
		t.Fatalf("expertParallelGLMMoEDelta: %v", err)
	}
	if mx := epMaxAbs(full, mono); mx != 0 {
		t.Fatalf("expertParallelGLMMoEDelta(ranks=1) vs monolith max|Δ|=%g, want 0", mx)
	}
	t.Logf("EP(ranks=1) == moeFFN monolith, max|Δ|=0 (%d picks over %d experts)", len(picks), E)
}

func TestExpertParallelCollectiveMatchesRankOrderRef(t *testing.T) {
	const E, K = 8, 4
	m := epGenMoeModel(E, K)
	mat := f32Kernel{m}
	layer := 0

	xn := make([]float32, m.Cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(math.Cos(float64(i)*0.21 + 0.4))
	}
	picks := route(m, layer, xn, mat)

	for _, ranks := range []int{1, 2, 4, 8} {
		plan, err := ExpertParallelPlan(E, ranks)
		if err != nil {
			t.Fatalf("ranks=%d: ExpertParallelPlan: %v", ranks, err)
		}
		got, err := m.ExpertParallelDelta(layer, xn, mat, picks, plan, LocalCollective{})
		if err != nil {
			t.Fatalf("ranks=%d: ExpertParallelDelta: %v", ranks, err)
		}
		ref, err := m.expertParallelReference(layer, xn, mat, picks, plan)
		if err != nil {
			t.Fatalf("ranks=%d: expertParallelReference: %v", ranks, err)
		}
		if mx := epMaxAbs(got, ref); mx != 0 {
			t.Fatalf("ranks=%d: collective vs rank-order ref max|Δ|=%g, want 0", ranks, mx)
		}
		t.Logf("ranks=%d: collective == rank-order reference, max|Δ|=0", ranks)
	}
}

func TestExpertParallelShardingInvariant(t *testing.T) {
	const E, K = 8, 4
	m := epGenMoeModel(E, K)
	mat := f32Kernel{m}
	layer := 0

	xn := make([]float32, m.Cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(math.Sin(float64(i)*0.17+0.9)) * 1.5
	}
	picks := route(m, layer, xn, mat)
	mono := moeFFN{}.apply(m, layer, xn, mat)

	for _, ranks := range []int{2, 4, 8} {
		plan, err := ExpertParallelPlan(E, ranks)
		if err != nil {
			t.Fatalf("ranks=%d: ExpertParallelPlan: %v", ranks, err)
		}
		got, err := m.ExpertParallelDelta(layer, xn, mat, picks, plan, nil)
		if err != nil {
			t.Fatalf("ranks=%d: ExpertParallelDelta: %v", ranks, err)
		}
		cos := epCosine(got, mono)
		mx := epMaxAbs(got, mono)
		if cos < 0.99999 {
			t.Fatalf("ranks=%d: EP vs monolith cosine=%.8f, want ≥ 0.99999 (reassociation only)", ranks, cos)
		}
		t.Logf("ranks=%d: EP vs monolith cosine=%.8f max|Δ|=%g (reassociation round-off)", ranks, cos, mx)
	}
}

func TestExpertParallelLoadImbalance(t *testing.T) {
	const E = 8
	m := epGenMoeModel(E, 4)
	mat := f32Kernel{m}
	layer := 0

	xn := make([]float32, m.Cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(i%5) * 0.1
	}
	picks := []routePick{
		{expert: 0, weight: 0.4},
		{expert: 1, weight: 0.3},
		{expert: 2, weight: 0.2},
		{expert: 3, weight: 0.1},
	}
	plan1, _ := ExpertParallelPlan(E, 1)
	plan2, _ := ExpertParallelPlan(E, 2)

	d1, err := m.ExpertParallelDelta(layer, xn, mat, picks, plan1, nil)
	if err != nil {
		t.Fatalf("ranks=1: %v", err)
	}
	d2, err := m.ExpertParallelDelta(layer, xn, mat, picks, plan2, nil)
	if err != nil {
		t.Fatalf("ranks=2: %v", err)
	}
	if mx := epMaxAbs(d1, d2); mx != 0 {
		t.Fatalf("load-imbalanced EP ranks=2 vs ranks=1 max|Δ|=%g, want 0 (zero-partial rank)", mx)
	}
	t.Logf("load-imbalanced EP (all picks on rank 0): ranks=2 == ranks=1, max|Δ|=0")
}

func TestExpertParallelFailsClosed(t *testing.T) {
	const E = 8
	m := epGenMoeModel(E, 4)
	mat := f32Kernel{m}
	xn := make([]float32, m.Cfg.HiddenSize)
	picks := []routePick{{expert: 0, weight: 1}}

	badPlan, err := NewTPPlan(m.Cfg.HiddenSize, 2)
	if err != nil {
		t.Fatalf("NewTPPlan(hidden): %v", err)
	}
	if _, err := m.ExpertParallelDelta(0, xn, mat, picks, badPlan, nil); err == nil {
		t.Fatalf("ExpertParallelDelta with plan.Dim=%d (!= NumExperts=%d) should fail closed", badPlan.Dim, E)
	}
	if _, err := ExpertParallelPlan(E, E+1); err == nil {
		t.Fatalf("ExpertParallelPlan(ranks > experts) should fail closed")
	}
	if _, err := ExpertParallelPlan(0, 1); err == nil {
		t.Fatalf("ExpertParallelPlan(numExperts=0) should fail closed")
	}
}

func TestExpertParallelFailsClosedGPTOSS(t *testing.T) {
	m := epGenMoeModel(8, 4)
	m.Cfg.Architectures = []string{"GptOssForCausalLM"} // -> archFamilyKey contains "gptoss"
	if !m.Cfg.isGPTOSS() {
		t.Fatalf("test setup: cfg should report isGPTOSS()==true")
	}
	mat := f32Kernel{m}
	xn := make([]float32, m.Cfg.HiddenSize)
	picks := []routePick{{expert: 0, weight: 1}}
	plan, _ := ExpertParallelPlan(m.Cfg.NumExperts, 2)
	if _, err := m.ExpertParallelDelta(0, xn, mat, picks, plan, nil); err == nil {
		t.Fatalf("ExpertParallelDelta on a gptoss config should fail closed (experts use expertGPTOSS, not expertSwiGLU)")
	}
}

func TestExpertParallelGLMSharedExpert(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	if cfg.NSharedExperts <= 0 {
		t.Fatalf("fixture NSharedExperts=%d, want a shared expert", cfg.NSharedExperts)
	}
	mat := residentKernel{m}
	layer := -1
	for l := 0; l < cfg.NumLayers; l++ {
		if m.hasWeight(routerName(l)) && m.hasWeight(expertName(l, 0, "gate_proj.weight")) {
			layer = l
			break
		}
	}
	if layer < 0 {
		t.Fatalf("no routed MoE layer in the glm fixture")
	}

	xn := make([]float32, cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(math.Sin(float64(i)*0.11 + 0.3))
	}
	picks := glmRoute(m, layer, xn, mat)
	mono := glmMoeFFN{}.apply(m, layer, xn, mat) // routed sum + shared expert

	plan1, err := ExpertParallelPlan(cfg.NumExperts, 1)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(1): %v", err)
	}
	got1, err := m.expertParallelGLMMoEDelta(layer, xn, mat, picks, plan1, nil)
	if err != nil {
		t.Fatalf("expertParallelGLMMoEDelta(ranks=1): %v", err)
	}
	if mx := epMaxAbs(got1, mono); mx != 0 {
		t.Fatalf("GLM EP(ranks=1, +shared) vs glmMoeFFN max|Δ|=%g, want 0 (bit-exact)", mx)
	}

	plan2, err := ExpertParallelPlan(cfg.NumExperts, cfg.NumExperts)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(%d): %v", cfg.NumExperts, err)
	}
	got2, err := m.expertParallelGLMMoEDelta(layer, xn, mat, picks, plan2, nil)
	if err != nil {
		t.Fatalf("expertParallelGLMMoEDelta(ranks=%d): %v", cfg.NumExperts, err)
	}
	if cos := epCosine(got2, mono); cos < 0.99999 {
		t.Fatalf("GLM EP(ranks=%d, +shared) vs glmMoeFFN cosine=%.8f, want ≥ 0.99999", cfg.NumExperts, cos)
	}
	t.Logf("GLM EP +shared: ranks=1 bit-exact, ranks=%d within round-off vs glmMoeFFN (%d experts)", cfg.NumExperts, cfg.NumExperts)
}

func TestGlmMoeEPFFNMatchesMonolith(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	mat := residentKernel{m}
	layer := -1
	for l := 0; l < cfg.NumLayers; l++ {
		if m.hasWeight(routerName(l)) && m.hasWeight(expertName(l, 0, "gate_proj.weight")) {
			layer = l
			break
		}
	}
	if layer < 0 {
		t.Fatalf("no routed MoE layer in the glm fixture")
	}

	m.SetExpertParallelRanks(0)
	if _, ok := m.ffnForLayer(layer).(glmMoeFFN); !ok {
		t.Fatalf("epRanks=0: ffnForLayer = %T, want glmMoeFFN (no-op default)", m.ffnForLayer(layer))
	}
	m.SetExpertParallelRanks(1)
	if _, ok := m.ffnForLayer(layer).(glmMoeFFN); !ok {
		t.Fatalf("epRanks=1: ffnForLayer = %T, want glmMoeFFN (ranks=1 not yet sharded)", m.ffnForLayer(layer))
	}
	m.SetExpertParallelRanks(2)
	ep, ok := m.ffnForLayer(layer).(glmMoeEPFFN)
	if !ok {
		t.Fatalf("epRanks=2: ffnForLayer = %T, want glmMoeEPFFN (EP dispatched)", m.ffnForLayer(layer))
	}

	xn := make([]float32, cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(math.Sin(float64(i)*0.11 + 0.3))
	}
	mono := glmMoeFFN{}.apply(m, layer, xn, mat)

	plan1, err := ExpertParallelPlan(cfg.NumExperts, 1)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(1): %v", err)
	}
	got := glmMoeEPFFN{plan: plan1, coll: LocalCollective{}}.apply(m, layer, xn, mat)
	if mx := epMaxAbs(got, mono); mx != 0 {
		t.Fatalf("glmMoeEPFFN(ranks=1).apply vs glmMoeFFN.apply max|Δ|=%g, want 0 (bit-exact)", mx)
	}
	got2 := ep.apply(m, layer, xn, mat)
	if cos := epCosine(got2, mono); cos < 0.99999 {
		t.Fatalf("dispatched glmMoeEPFFN(ranks=2).apply vs glmMoeFFN cosine=%.8f, want ≥ 0.99999", cos)
	}
	t.Logf("glmMoeEPFFN wired into ffnForLayer: epRanks≤1 -> monolith, >1 -> EP; ranks=1 bit-exact, ranks=2 within round-off")
}

func TestGlmMoeEPFFNReducesThroughDeviceCollective(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	mat := residentKernel{m}
	layer := -1
	for l := 0; l < cfg.NumLayers; l++ {
		if m.hasWeight(routerName(l)) && m.hasWeight(expertName(l, 0, "gate_proj.weight")) {
			layer = l
			break
		}
	}
	if layer < 0 {
		t.Fatalf("no routed MoE layer in the glm fixture")
	}

	bc, err := NewBackendCollective(compute.Default())
	if err != nil {
		t.Fatalf("NewBackendCollective(cpu-ref): %v", err)
	}
	m.SetExpertParallelRanks(2)
	m.SetExpertParallelCollective(bc)

	ep, ok := m.ffnForLayer(layer).(glmMoeEPFFN)
	if !ok {
		t.Fatalf("epRanks=2: ffnForLayer = %T, want glmMoeEPFFN", m.ffnForLayer(layer))
	}
	if _, isLocal := ep.coll.(LocalCollective); isLocal {
		t.Fatalf("dispatched glmMoeEPFFN still reduces through LocalCollective; want the wired BackendCollective (device communicator would be dead code in decode)")
	}
	if _, isBC := ep.coll.(*BackendCollective); !isBC {
		t.Fatalf("dispatched glmMoeEPFFN coll = %T, want *BackendCollective (the device-collective seam)", ep.coll)
	}

	xn := make([]float32, cfg.HiddenSize)
	for i := range xn {
		xn[i] = float32(math.Sin(float64(i)*0.07 + 0.2))
	}

	plan2, err := ExpertParallelPlan(cfg.NumExperts, 2)
	if err != nil {
		t.Fatalf("ExpertParallelPlan(2): %v", err)
	}
	viaDevice := ep.apply(m, layer, xn, mat)
	viaLocal := glmMoeEPFFN{plan: plan2, coll: LocalCollective{}}.apply(m, layer, xn, mat)
	if mx := epMaxAbs(viaDevice, viaLocal); mx != 0 {
		t.Fatalf("EP via device collective vs via LocalCollective max|Δ|=%g, want 0 (bit-exact on cpu-ref)", mx)
	}

	m.SetExpertParallelCollective(nil)
	if ep2, ok := m.ffnForLayer(layer).(glmMoeEPFFN); !ok {
		t.Fatalf("epRanks=2 after clear: ffnForLayer = %T, want glmMoeEPFFN", m.ffnForLayer(layer))
	} else if _, isLocal := ep2.coll.(LocalCollective); !isLocal {
		t.Fatalf("after SetExpertParallelCollective(nil) coll = %T, want LocalCollective default", ep2.coll)
	}
	t.Logf("EP decode reduction flows through the wired device collective (cpu-ref BackendCollective), bit-exact vs LocalCollective; on NCCL the same apply all-reduces across GPUs")
}

func TestMoEResidentWeightBytesPartition(t *testing.T) {
	path, cfg := writeTinyGLMDsaSafetensorsFixture(t, "F32", true, false, true /*withMoE*/, true /*withSharedExperts*/)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	replicated, expert, ok := m.MoEResidentWeightBytes()
	if !ok {
		t.Fatal("MoEResidentWeightBytes ok=false on a loaded MoE model")
	}
	if expert <= 0 {
		t.Fatal("routed experts contribute 0 bytes; a glm MoE fixture has mlp.experts.* weights")
	}
	if replicated <= 0 {
		t.Fatal("replicated weights contribute 0 bytes; attention/router/embed are not experts")
	}

	rr := m.ResidentReport()
	if got := replicated + expert; got != rr.TotalResidentBytes {
		t.Fatalf("replicated+expert=%d != ResidentReport.TotalResidentBytes=%d", got, rr.TotalResidentBytes)
	}

	var wantExpert int64
	var sawShared bool
	for name, meta := range m.manifest {
		if strings.Contains(name, ".mlp.experts.") {
			wantExpert += int64(meta.Nbytes)
		}
		if strings.Contains(name, ".mlp.shared_experts.") {
			sawShared = true
			if isRoutedExpertTensor(name) {
				t.Fatalf("shared expert %q misclassified as a routed (sharded) expert", name)
			}
		}
	}
	if expert != wantExpert {
		t.Fatalf("expert bytes=%d, manual routed-expert manifest sum=%d", expert, wantExpert)
	}
	if !sawShared {
		t.Fatal("fixture was requested withSharedExperts but no .mlp.shared_experts.* tensor is present")
	}

	per1 := compute.ExpertParallelPerRankWeightBytes(replicated, expert, cfg.NumExperts, 1)
	if per1 != replicated+expert {
		t.Fatalf("ranks=1 per-rank=%d != full model=%d", per1, replicated+expert)
	}
	if cfg.NumExperts >= 2 {
		per2 := compute.ExpertParallelPerRankWeightBytes(replicated, expert, cfg.NumExperts, 2)
		if per2 > per1 || per2 < replicated {
			t.Fatalf("ranks=2 per-rank=%d not in [replicated=%d, full=%d]", per2, replicated, per1)
		}
	}
	t.Logf("MoEResidentWeightBytes: replicated=%d expert=%d (==TotalResidentBytes=%d); feeds the EP per-rank fit gate",
		replicated, expert, rr.TotalResidentBytes)
}
