package model

import (
	"math"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func expertRingTestModel(t *testing.T, hidden, experts int) *Model {
	t.Helper()
	cfg := expertHALTestConfig(hidden)
	cfg.NumExperts = experts
	m := NewSyntheticMoE(cfg)
	m.q4kw = map[string]*q4kTensor{}
	for e := 0; e < experts; e++ {
		for i, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
			name := expertName(0, e, suffix)
			m.q4kw[name] = &q4kTensor{out: hidden, in: hidden, nblk: hidden / qkK, raw: buildRawQ4K(t, hidden, hidden, 101+e*3+i)}
		}
	}
	return m
}

func expertRingSession(m *Model, ringBytes int64) *Session {
	be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	return &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}, ExpertRingBytes: ringBytes}
}

func expertRingTestInput(hidden int) []float32 {
	x := make([]float32, hidden)
	for i := range x {
		x[i] = float32((i%23)-11) / 23
	}
	return x
}

func expertRingWeightBytes(t *testing.T, m *Model) int64 {
	t.Helper()
	n := q4kResidentBytes(m.q4kw[expertName(0, 0, "gate_proj.weight")])
	if n <= 0 {
		t.Fatalf("expert projection reports %d resident bytes; the budget would be meaningless", n)
	}
	return n
}

func TestExpertRingForwardIsBitEqualToResidentHAL(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)

	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 6 // exactly two whole experts
	ringS := expertRingSession(m, budget)
	baseS := expertRingSession(m, 0)

	window := []int{0, 1, 0, 1, 2, 3, 2, 3, 0, 4, 5, 4, 1, 1}
	for step, e := range window {
		want := expertSwiGLU(m, 0, e, x, sessionQ4KKernel{s: baseS})
		got := expertSwiGLU(m, 0, e, x, sessionQ4KKernel{s: ringS})
		if len(got) != len(want) {
			t.Fatalf("step %d expert %d: ring output len=%d, resident len=%d", step, e, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("step %d expert %d: ring output[%d]=%v, resident=%v — a bounded ring must change residency, never the math",
					step, e, i, got[i], want[i])
			}
			if math.IsNaN(float64(got[i])) {
				t.Fatalf("step %d expert %d: output[%d] is NaN", step, e, i)
			}
		}
	}

	st := ringS.ExpertRing()
	if !st.Enabled {
		t.Fatal("ring reports Enabled=false after staging routed experts under a budget")
	}
	if st.BudgetBytes != budget {
		t.Fatalf("ring budget=%d, want %d", st.BudgetBytes, budget)
	}
	if st.PeakBytes > st.BudgetBytes {
		t.Fatalf("peak resident %d exceeds budget %d — the activated set is not bounded", st.PeakBytes, st.BudgetBytes)
	}
	if st.ResidentBytes > st.BudgetBytes {
		t.Fatalf("resident %d exceeds budget %d", st.ResidentBytes, st.BudgetBytes)
	}
	if st.Evictions == 0 {
		t.Fatalf("no evictions over a %d-expert window under a 2-expert budget: the bound was never exercised", E)
	}
	if st.Hits == 0 {
		t.Fatalf("no ring hits: every activation paged in, so the ring is caching nothing")
	}
	for key := range ringS.halW {
		if isRoutedExpertWeight(key) {
			t.Fatalf("routed expert %q landed in the permanent halW memoizer; the ring must own its residency", key)
		}
	}
	permanent := 0
	for key := range baseS.halW {
		if isRoutedExpertWeight(key) {
			permanent++
		}
	}
	if permanent != E*3 {
		t.Fatalf("resident-HAL session holds %d routed expert weights, want all %d — the contrast is unwitnessed", permanent, E*3)
	}
	if baseS.ExpertRing().Enabled {
		t.Fatal("a session with no declared budget reports a ring")
	}
}

func TestExpertRingPagesEvictedExpertBackIn(t *testing.T) {
	const H = 256
	m := expertRingTestModel(t, H, 3)
	x := expertRingTestInput(H)
	perWeight := expertRingWeightBytes(t, m)
	s := expertRingSession(m, perWeight*6) // two whole experts

	gate0 := "q4k:" + expertName(0, 0, "gate_proj.weight")
	expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	expertSwiGLU(m, 0, 1, x, sessionQ4KKernel{s: s})
	if !s.expertRing.isResident(gate0) {
		t.Fatal("expert 0 is not resident after activation under a budget that fits it")
	}
	if st := s.ExpertRing(); st.PageIns != 6 || st.Evictions != 0 {
		t.Fatalf("after two experts under a two-expert budget: pageIns=%d evictions=%d, want 6/0", st.PageIns, st.Evictions)
	}

	expertSwiGLU(m, 0, 2, x, sessionQ4KKernel{s: s})
	if s.expertRing.isResident(gate0) {
		t.Fatal("expert 0 survived admission of a third expert under a two-expert budget")
	}
	st := s.ExpertRing()
	if st.PageIns != 9 || st.Evictions != 3 {
		t.Fatalf("after the third expert: pageIns=%d evictions=%d, want 9/3", st.PageIns, st.Evictions)
	}

	expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	if !s.expertRing.isResident(gate0) {
		t.Fatal("re-activated expert 0 did not page back in")
	}
	st = s.ExpertRing()
	if st.PageIns != 12 || st.Evictions != 6 {
		t.Fatalf("after re-activation: pageIns=%d evictions=%d, want 12/6", st.PageIns, st.Evictions)
	}
	if st.PeakBytes > st.BudgetBytes {
		t.Fatalf("peak resident %d exceeds budget %d", st.PeakBytes, st.BudgetBytes)
	}

	ring := s.expertRing
	s.Close()
	if s.expertRing != nil {
		t.Fatal("Close left the routed-expert ring attached to the session")
	}
	if ring.residentCount() != 0 || ring.used() != 0 {
		t.Fatalf("Close left %d weights / %d bytes resident on the device", ring.residentCount(), ring.used())
	}
}

func TestExpertRingHoldsOneExpertsProjectionsTogether(t *testing.T) {
	const H = 256
	m := expertRingTestModel(t, H, 2)
	x := expertRingTestInput(H)
	perWeight := expertRingWeightBytes(t, m)
	s := expertRingSession(m, perWeight*2) // two weights: one expert does NOT fit
	base := expertRingSession(m, 0)

	want := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: base})
	got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("undersized ring changed the math at [%d]: %v vs %v", i, got[i], want[i])
		}
	}
	if st := s.ExpertRing(); st.Evictions != 0 {
		t.Fatalf("evictions=%d while a single expert's projections were held: a held weight was paged out from under its own GEMM", st.Evictions)
	}
	for _, suffix := range []string{"gate_proj.weight", "up_proj.weight"} {
		if !s.expertRing.isResident("q4k:" + expertName(0, 0, suffix)) {
			t.Fatalf("%s was not held resident for the span of its expert", suffix)
		}
	}
	if _, ok := s.halW["q4k:"+expertName(0, 0, "down_proj.weight")]; !ok {
		t.Fatal("the unadmittable projection did not fall back to permanent residency")
	}
	if st := s.ExpertRing(); st.ResidentBytes > st.BudgetBytes {
		t.Fatalf("resident %d exceeds budget %d", st.ResidentBytes, st.BudgetBytes)
	}
}

func TestExpertRingBoundsOnlyRoutedExperts(t *testing.T) {
	const H = 256
	m := expertRingTestModel(t, H, 1)
	s := expertRingSession(m, expertRingWeightBytes(t, m)*8)

	qt := m.q4kw[expertName(0, 0, "gate_proj.weight")]
	permanent := []string{
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.mlp.gate.weight",
		"model.layers.0.mlp.shared_experts.gate_proj.weight",
		"lm_head.weight",
	}
	for _, name := range permanent {
		s.weightHALQ4K(name, qt)
		if _, ok := s.halW["q4k:"+name]; !ok {
			t.Fatalf("%s did not take permanent residency", name)
		}
	}
	if s.expertRing != nil {
		t.Fatalf("a non-routed weight built a routed-expert ring (resident=%d)", s.expertRing.residentCount())
	}

	routed := expertName(0, 0, "gate_proj.weight")
	s.weightHALQ4K(routed, qt)
	if s.expertRing == nil || !s.expertRing.isResident("q4k:"+routed) {
		t.Fatal("the routed expert weight did not take bounded ring residency")
	}
	if _, ok := s.halW["q4k:"+routed]; ok {
		t.Fatal("the routed expert weight ALSO landed in the permanent memoizer")
	}
}

func TestExpertRingDefaultOffIsUnchanged(t *testing.T) {
	const H, E = 256, 3
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	s := expertRingSession(m, 0)
	be := s.Backend.(*expertHALRecordingBackend)

	for token := 0; token < 2; token++ {
		for e := 0; e < E; e++ {
			expertSwiGLU(m, 0, e, x, sessionQ4KKernel{s: s})
		}
	}
	if be.uploads[compute.Q4_K] != E*3 {
		t.Fatalf("Q4_K uploads=%d over two tokens, want %d (one permanent upload per projection)", be.uploads[compute.Q4_K], E*3)
	}
	if s.expertRing != nil {
		t.Fatal("a session with ExpertRingBytes=0 built a ring")
	}
	if st := s.ExpertRing(); st.Enabled || st.PageIns != 0 || st.Evictions != 0 {
		t.Fatalf("default session reports ring stats %+v, want the zero value", st)
	}
	staged := 0
	for key := range s.halW {
		if strings.HasPrefix(key, "q4k:") && isRoutedExpertWeight(key) {
			staged++
		}
	}
	if staged != E*3 {
		t.Fatalf("halW holds %d routed expert weights, want %d", staged, E*3)
	}
}

func TestPagedExpertWindowAutoK(t *testing.T) {
	cases := []struct {
		name string
		w    PagedExpertWindow
		want int
	}{
		{"zero window", PagedExpertWindow{}, 0},
		{"no experts", PagedExpertWindow{Experts: 0, AvgExpertBytes: 100, Budget: 1000}, 0},
		{"unmeasured cost", PagedExpertWindow{Experts: 8, AvgExpertBytes: 0, Budget: 1000}, 0},
		{"negative budget", PagedExpertWindow{Experts: 8, AvgExpertBytes: 100, Budget: -5}, 0},
		{"below one expert", PagedExpertWindow{Experts: 8, AvgExpertBytes: 1000, Budget: 999}, 0},
		{"exact multiple", PagedExpertWindow{Experts: 8, AvgExpertBytes: 1000, Budget: 5000}, 5},
		{"floor", PagedExpertWindow{Experts: 8, AvgExpertBytes: 1000, Budget: 5999}, 5},
		{"clamped to experts", PagedExpertWindow{Experts: 8, AvgExpertBytes: 1000, Budget: 100000}, 8},
	}
	for _, c := range cases {
		if got := c.w.K(); got != c.want {
			t.Errorf("%s: K=%d, want %d", c.name, got, c.want)
		}
	}
}

func TestPagedExpertWavePlan(t *testing.T) {
	cases := []struct {
		demand, k, want int
	}{
		{0, 0, 0},
		{4, 4, 0},
		{4, 5, 0},
		{10, 10, 0},
		{6, 4, 2},
		{3, 0, 3},
	}
	for _, c := range cases {
		if got := PagedExpertWavePlan(c.demand, c.k); got != c.want {
			t.Errorf("demand=%d k=%d: wave=%d, want %d", c.demand, c.k, got, c.want)
		}
	}
}

func TestPagedExpertHitMissSplitVsLiveRing(t *testing.T) {
	const H, E = 256, 6
	m := expertRingTestModel(t, H, E)
	x := expertRingTestInput(H)
	perWeight := expertRingWeightBytes(t, m)
	s := expertRingSession(m, perWeight*6) // window of two whole experts
	defer s.Close()
	ResetPagedExpertSplits(s)

	triple := func(e int) [3]string {
		return [3]string{
			expertName(0, e, "gate_proj.weight"),
			expertName(0, e, "up_proj.weight"),
			expertName(0, e, "down_proj.weight"),
		}
	}
	expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	if !s.expertRing.isResident("q4k:" + expertName(0, 0, "gate_proj.weight")) {
		t.Fatal("expert 0 did not take ring residency under its budget")
	}

	s.pagedExpertDecide(0, []routePick{{expert: 0, weight: .5}, {expert: 1, weight: .5}}, s.expertRing, [][3]string{triple(0), triple(1)})
	s.pagedExpertDecide(0, []routePick{{expert: 2, weight: .5}, {expert: 3, weight: .5}}, s.expertRing, [][3]string{triple(2), triple(3)})

	got := PagedExpertSplitsFor(s)
	if len(got) != 1 {
		t.Fatalf("ledger holds %d layers, want 1", len(got))
	}
	want := PagedExpertSplit{Layer: 0, K: 2, Steps: 2, Demand: 5, Hits: 1, Misses: 3, WaveEvictions: 1}
	if got[0] != want {
		t.Fatalf("split=%+v, want %+v", got[0], want)
	}
	if other := PagedExpertSplitsFor(expertRingSession(m, 0)); len(other) != 0 {
		t.Fatalf("fresh session reports splits %+v", other)
	}
	if PagedExpertSplitsFor(nil) != nil {
		t.Fatal("nil session reported splits")
	}
}

type dtypeAdmissionBackend struct {
	*expertHALRecordingBackend
	marker bool
	dtypes map[compute.Dtype]bool
	probed []compute.Dtype
}

func (b *dtypeAdmissionBackend) SupportsRoutedExpertKQuant() bool { return b.marker }

func (b *dtypeAdmissionBackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	b.probed = append(b.probed, dt)
	if b.dtypes == nil {
		return false
	}
	return b.dtypes[dt]
}

func q2kExpertModel(t *testing.T) (*Model, [3]string) {
	t.Helper()
	const H, I = 256, 256
	cfg := expertHALTestConfig(H)
	cfg.IntermediateSize = I
	cfg.MoEIntermediateSize = I
	m := NewSyntheticMoE(cfg)
	names := [3]string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 0, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
	}
	m.q4kw = map[string]*q4kTensor{}
	m.kqw = map[string]*kQuantTensor{
		names[0]: q2kFixtureTensor(I, H, 0x13360),
		names[1]: q2kFixtureTensor(I, H, 0x13361),
		names[2]: q2kFixtureTensor(H, I, 0x13362),
	}
	for _, name := range names {
		delete(m.manifest, name)
	}
	return m, names
}

func q2kExpertInput(h int) []float32 {
	x := make([]float32, h)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}
	return x
}

func TestExpertHALDtypeAdmissionWithoutMarker(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m, names := q2kExpertModel(t)
	x := q2kExpertInput(256)
	want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	be := &dtypeAdmissionBackend{
		expertHALRecordingBackend: rec,
		marker:                    false, // Vulkan-like: no SupportsRoutedExpertKQuant
		dtypes:                    map[compute.Dtype]bool{compute.F32: true, compute.Q2_K: true},
	}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

	got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})

	if rec.matmuls != 3 || rec.swiglu != 1 {
		t.Fatalf("marker-less Q2_K expert ran matmul=%d swiglu=%d, want 3/1 on the device route", rec.matmuls, rec.swiglu)
	}
	if rec.uploads[compute.Q2_K] < 3 {
		t.Fatalf("Q2_K uploads=%d, want one per projection", rec.uploads[compute.Q2_K])
	}
	for _, name := range names {
		if _, ok := s.halW["kquant-raw:"+name]; !ok {
			t.Fatalf("Q2_K %s not staged through the routed HAL route; halW holds %d entries", name, len(s.halW))
		}
	}
	routedExpertParity(t, "marker-less device Q2_K expert", got, want)
}

func TestExpertHALMarkerAloneDoesNotAdmit(t *testing.T) {
	m, _ := q2kExpertModel(t)
	x := q2kExpertInput(256)

	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	be := &dtypeAdmissionBackend{
		expertHALRecordingBackend: rec,
		marker:                    true,
		dtypes:                    map[compute.Dtype]bool{compute.F32: true}, // no Q2_K case
	}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

	got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	if len(got) != len(x) {
		t.Fatalf("declined expert produced len=%d, want the host fallback result", len(got))
	}
	if rec.matmuls != 0 {
		t.Fatalf("a marker-only backend ran %d device MatMuls; Q2_K has no device case", rec.matmuls)
	}
	for key := range s.halW {
		t.Fatalf("marker-only backend staged %q despite refusing the Q2_K dtype", key)
	}
}

func TestExpertHALMixedOperandSupportDeclines(t *testing.T) {
	m, names := q2kExpertModel(t)
	x := q2kExpertInput(256)

	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	m.kqw[names[2]] = deviceDownKQuant(t, kindQ6K, 256, 256, 0x13363)
	be := &dtypeAdmissionBackend{
		expertHALRecordingBackend: rec,
		marker:                    false,
		dtypes:                    map[compute.Dtype]bool{compute.F32: true, compute.Q2_K: true}, // Q6_K absent
	}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

	got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	if len(got) != len(x) {
		t.Fatalf("mixed-unsupported expert produced len=%d, want a full expert output", len(got))
	}
	if rec.uploads[compute.Q6_K] != 0 {
		t.Fatalf("the unsupported Q6_K down projection was staged (%d uploads); one unsupported operand must decline the whole HAL route", rec.uploads[compute.Q6_K])
	}
	if _, ok := s.halW["kquant-raw:"+names[2]]; ok {
		t.Fatal("the unsupported Q6_K down projection took the HAL route's shared staging key")
	}
}

func TestExpertHALMalformedMetadataDeclines(t *testing.T) {
	m, names := q2kExpertModel(t)
	x := q2kExpertInput(256)

	m.kqw[names[2]] = q3kFixtureTensor(256, 256)
	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	be := &dtypeAdmissionBackend{
		expertHALRecordingBackend: rec,
		marker:                    true,
		dtypes:                    map[compute.Dtype]bool{compute.F32: true, compute.Q2_K: true},
	}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

	var got []float32
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("unregistered-kind operand PANICKED instead of declining: %v", r)
			}
		}()
		got = expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	}()
	if len(got) != len(x) {
		t.Fatalf("malformed-metadata expert produced len=%d, want a full expert output", len(got))
	}
	if _, ok := s.halW["kquant-raw:"+names[2]]; ok {
		t.Fatal("the unregistered-kind down projection took the HAL route's shared staging key")
	}
}
