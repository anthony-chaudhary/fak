package model

import (
	"math"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type expertOrderRecordingBackend struct {
	compute.Backend
	events []string // "upload" / "matmul", in the order the forward issued them
}

func (b *expertOrderRecordingBackend) Name() string                     { return "cuda-test-ordered" }
func (b *expertOrderRecordingBackend) SupportsRoutedExpertKQuant() bool { return true }
func (b *expertOrderRecordingBackend) Caps() compute.Caps {
	return compute.Caps{DeviceMemory: true, UploadDtype: true}
}

func (b *expertOrderRecordingBackend) Upload(t compute.Tensor, as compute.Dtype) compute.Tensor {
	if as != compute.F32 {
		b.events = append(b.events, "upload")
	}
	return b.Backend.Upload(t, as)
}

func (b *expertOrderRecordingBackend) MatMul(w, x compute.Tensor) compute.Tensor {
	b.events = append(b.events, "matmul")
	return b.Backend.MatMul(w, x)
}

func expertPrefetchModel(t *testing.T, hidden, experts, topK int) *Model {
	t.Helper()
	cfg := expertHALTestConfig(hidden)
	cfg.NumExperts = experts
	cfg.NumExpertsPerTok = topK
	m := &Model{Cfg: cfg, q4kw: map[string]*q4kTensor{}}
	m.q4kw[routerName(0)] = &q4kTensor{out: experts, in: hidden, nblk: hidden / qkK, raw: buildRawQ4K(t, experts, hidden, 7)}
	for e := 0; e < experts; e++ {
		for i, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
			name := expertName(0, e, suffix)
			m.q4kw[name] = &q4kTensor{out: hidden, in: hidden, nblk: hidden / qkK, raw: buildRawQ4K(t, hidden, hidden, 101+e*3+i)}
		}
	}
	return m
}

func expertPrefetchSession(m *Model, ringBytes int64) (*Session, *expertOrderRecordingBackend) {
	be := &expertOrderRecordingBackend{Backend: compute.Default()}
	return &Session{
		M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{},
		ExpertRingBytes: ringBytes,
	}, be
}

func TestExpertRingPrefetchIsIssuedBeforeAnyGEMM(t *testing.T) {
	const H, E, K = 256, 8, 4
	m := expertPrefetchModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)

	s, be := expertPrefetchSession(m, perWeight*3*K) // the whole activated set fits
	defer s.Close()
	moeFFN{}.apply(m, 0, expertRingTestInput(H), sessionQ4KKernel{s: s})

	firstMatMul, uploadsBefore, uploadsAfter := -1, 0, 0
	for i, ev := range be.events {
		switch {
		case ev == "matmul" && firstMatMul < 0:
			firstMatMul = i
		case ev == "upload" && firstMatMul < 0:
			uploadsBefore++
		case ev == "upload":
			uploadsAfter++
		}
	}
	if firstMatMul < 0 {
		t.Fatal("no GEMM ran; the forward never reached the expert path and this witness proves nothing")
	}
	if uploadsBefore != 3*K {
		t.Fatalf("%d weight uploads before the first GEMM, want all %d of the activated set's projections",
			uploadsBefore, 3*K)
	}
	if uploadsAfter != 0 {
		t.Fatalf("%d weight uploads were still issued AFTER a GEMM had started; the set was not fully prefetched", uploadsAfter)
	}

	st := s.ExpertRing()
	if st.ActivatedExperts != K || st.ActivatedCovered != K {
		t.Fatalf("coverage %d/%d, want the whole top-%d covered at a budget sized for it",
			st.ActivatedCovered, st.ActivatedExperts, K)
	}
	if st.Prefetched != 3*K {
		t.Fatalf("Prefetched=%d, want %d weights staged ahead of their GEMM", st.Prefetched, 3*K)
	}
}

func TestExpertRingPrefetchCostsNoExtraPageIns(t *testing.T) {
	const H, E, K = 256, 8, 4
	m := expertPrefetchModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 3 * K
	x := expertRingTestInput(H)

	with, _ := expertPrefetchSession(m, budget)
	defer with.Close()
	deltaWith := moeFFN{}.apply(m, 0, x, sessionQ4KKernel{s: with})

	without, _ := expertPrefetchSession(m, budget)
	defer without.Close()
	without.ExpertPrefetch = ExpertPrefetchOnDemand
	deltaWithout := moeFFN{}.apply(m, 0, x, sessionQ4KKernel{s: without})

	a, b := with.ExpertRing(), without.ExpertRing()
	if a.PageIns != b.PageIns {
		t.Fatalf("prefetch changed page-ins: %d with vs %d without — a prefetch must move uploads earlier, never add them",
			a.PageIns, b.PageIns)
	}
	if a.Evictions != 0 || b.Evictions != 0 {
		t.Fatalf("a budget sized for the whole set evicted (%d with / %d without)", a.Evictions, b.Evictions)
	}
	if a.Hits <= b.Hits {
		t.Fatalf("prefetched weights were not hits on the demand path: %d vs %d hits", a.Hits, b.Hits)
	}
	if len(deltaWith) != len(deltaWithout) {
		t.Fatalf("delta length %d vs %d", len(deltaWith), len(deltaWithout))
	}
	for i := range deltaWith {
		if deltaWith[i] != deltaWithout[i] {
			t.Fatalf("prefetch changed the layer output at %d: %v vs %v", i, deltaWith[i], deltaWithout[i])
		}
	}
}

func TestExpertRingPrefetchStopsAtTheBudget(t *testing.T) {
	const H, E, K = 256, 8, 4
	m := expertPrefetchModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 3 * 2 // room for two of the four activated experts

	s, _ := expertPrefetchSession(m, budget)
	defer s.Close()
	moeFFN{}.apply(m, 0, expertRingTestInput(H), sessionQ4KKernel{s: s})

	st := s.ExpertRing()
	if st.ActivatedExperts != K {
		t.Fatalf("ActivatedExperts=%d, want the whole top-%d the router asked for — the meter must count what was WANTED", st.ActivatedExperts, K)
	}
	if st.ActivatedCovered != 2 {
		t.Fatalf("ActivatedCovered=%d, want the 2 experts the budget can hold", st.ActivatedCovered)
	}
	if st.Prefetched != 3*2 {
		t.Fatalf("Prefetched=%d, want exactly the %d projections of the fitting prefix", st.Prefetched, 3*2)
	}
	if st.PeakBytes > st.BudgetBytes {
		t.Fatalf("peak resident %d exceeds budget %d", st.PeakBytes, st.BudgetBytes)
	}
}

func TestExpertRingPrefetchLeavesTheEvidenceStreamsAlone(t *testing.T) {
	const H, E, K = 256, 8, 4
	m := expertPrefetchModel(t, H, E, K)
	perWeight := expertRingWeightBytes(t, m)
	budget := perWeight * 3 * K
	x := expertRingTestInput(H)

	run := func(prefetch bool) (ExpertAccessTrace, map[int]int, int) {
		s, _ := expertPrefetchSession(m, budget)
		defer s.Close()
		s.ExpertRingEvict = ExpertRingEvictValueAware
		if !prefetch {
			s.ExpertPrefetch = ExpertPrefetchOnDemand
		}
		moeFFN{}.apply(m, 0, x, sessionQ4KKernel{s: s})
		heat := map[int]int{}
		for id, h := range s.expertRing.heat {
			if layer, expert, ok := routedExpertIdentity(ringKeyTensorName(string(id))); ok && layer == 0 {
				heat[expert] += h
			}
		}
		return s.ExpertRingTrace(), heat, s.expertRing.accesses
	}

	withTrace, withHeat, withAccesses := run(true)
	withoutTrace, withoutHeat, withoutAccesses := run(false)

	if len(withTrace.Events) != len(withoutTrace.Events) {
		t.Fatalf("prefetch changed the replay trace length: %d vs %d — R4's gauge would score a stream the workload never produced",
			len(withTrace.Events), len(withoutTrace.Events))
	}
	for i := range withTrace.Events {
		if withTrace.Events[i] != withoutTrace.Events[i] {
			t.Fatalf("trace event %d differs: %+v vs %+v", i, withTrace.Events[i], withoutTrace.Events[i])
		}
	}
	if withoutAccesses == 0 {
		t.Fatal("the on-demand arm recorded no policy accesses at all; this comparison is vacuous")
	}
	if withAccesses != withoutAccesses {
		t.Fatalf("prefetch changed the ring's policy-access count: %d with vs %d without — a hint must not be ranked on, "+
			"or the victim policy protects what was speculated instead of what was read",
			withAccesses, withoutAccesses)
	}
	if len(withHeat) != len(withoutHeat) {
		t.Fatalf("prefetch changed which experts carry heat: %v vs %v", withHeat, withoutHeat)
	}
	for e, h := range withoutHeat {
		if withHeat[e] != h {
			t.Fatalf("expert %d earned heat %d with prefetch vs %d without; a hint must not be ranked on", e, withHeat[e], h)
		}
	}
}

func TestExpertRingPrefetchIsInertWithoutARing(t *testing.T) {
	const H, E, K = 256, 8, 4
	m := expertPrefetchModel(t, H, E, K)
	x := expertRingTestInput(H)

	s, be := expertPrefetchSession(m, 0) // no ring
	defer s.Close()
	got := moeFFN{}.apply(m, 0, x, sessionQ4KKernel{s: s})

	if s.expertRing != nil {
		t.Fatal("a session with no declared budget built a ring; the prefetch must not be what turns the feature on")
	}
	if st := s.ExpertRing(); st.Enabled || st.Prefetched != 0 || st.ActivatedExperts != 0 {
		t.Fatalf("inert session reported ring activity: %+v", st)
	}
	if len(be.events) == 0 || be.events[0] != "upload" {
		t.Fatalf("unexpected event stream head %v", be.events)
	}
	ringed, _ := expertPrefetchSession(m, expertRingWeightBytes(t, m)*3*K)
	defer ringed.Close()
	want := moeFFN{}.apply(m, 0, x, sessionQ4KKernel{s: ringed})
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("the prefetched ring changed the layer output at %d: %v vs %v", i, want[i], got[i])
		}
	}
}

func ringKeyTensorName(key string) string {
	if i := strings.IndexByte(key, ':'); i >= 0 {
		return key[i+1:]
	}
	return key
}

func layerMajorTestConfig() Config {
	return Config{
		HiddenSize: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateSize: 128, VocabSize: 200, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1,
	}
}

func layerMajorPrompts(B, P, V int) [][]int {
	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		p := make([]int, P)
		for t := range p {
			p[t] = (b*41 + t*17 + 5) % V
		}
		prompts[b] = p
	}
	return prompts
}

func assertBitIdenticalLogits(t *testing.T, got, want [][]float32, label string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d logit rows, want %d", label, len(got), len(want))
	}
	for b := range got {
		if len(got[b]) != len(want[b]) {
			t.Fatalf("%s row %d: width %d, want %d", label, b, len(got[b]), len(want[b]))
		}
		for i := range got[b] {
			if math.Float32bits(got[b][i]) != math.Float32bits(want[b][i]) {
				t.Fatalf("%s row %d logit[%d]: %v != %v", label, b, i, got[b][i], want[b][i])
			}
		}
	}
}

func TestLayerMajorPrefillExpertWarm(t *testing.T) {
	cfg := layerMajorTestConfig()
	const B, P = 2, 4
	V := cfg.VocabSize
	prompts := layerMajorPrompts(B, P, V)

	if !batchRectFastPathOK(cfg, false) {
		t.Fatal("premise broken: config no longer routes to prefillEachPackedF32")
	}
	if !batchRectFastPathOK(cfg, true) {
		t.Fatal("premise broken: config no longer routes to prefillEachPackedQ")
	}
	if got, ok := rectangularPrefillLen(prompts); !ok || got != P {
		t.Fatalf("premise broken: prompts not rectangular P=%d ok=%v", got, ok)
	}

	t.Run("f32", func(t *testing.T) {
		m := NewSynthetic(cfg)

		refLogits := make([][]float32, B)
		for b := 0; b < B; b++ {
			refLogits[b] = m.NewSession().Prefill(prompts[b])
		}

		var offFires []int
		offHook := func(l int) { offFires = append(offFires, l) }
		bsOff := m.NewBatchSession(B)
		for _, s := range bsOff.Seqs {
			s.SetPrefillExpertWarm(false, offHook)
		}
		gotOff := bsOff.PrefillEach(prompts)
		if len(offFires) != 0 {
			t.Fatalf("flag off: %d warm hook fires, want 0 (fires=%v)", len(offFires), offFires)
		}
		assertBitIdenticalLogits(t, gotOff, refLogits, "flag-off f32 lane")

		fires := make([][]int, B) // per-session counters: no session may double-warm
		bsOn := m.NewBatchSession(B)
		for b, s := range bsOn.Seqs {
			b := b
			s.SetPrefillExpertWarm(true, func(l int) { fires[b] = append(fires[b], l) })
		}
		gotOn := bsOn.PrefillEach(prompts)

		total := 0
		for b := range fires {
			total += len(fires[b])
		}
		if total != cfg.NumLayers {
			t.Fatalf("flag on: %d total warm hook fires for a %d-prompt panel, want %d (one pass per layer, not per prompt; fires=%v)",
				total, B, cfg.NumLayers, fires)
		}
		seen := map[int]int{}
		for b := range fires {
			for _, l := range fires[b] {
				seen[l]++
			}
		}
		for l := 0; l < cfg.NumLayers; l++ {
			if seen[l] != 1 {
				t.Fatalf("layer %d: %d warm hook fires across the panel, want exactly 1 (fires=%v)", l, seen[l], fires)
			}
		}
		combined := make([]int, 0, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			for b := range fires {
				for _, fl := range fires[b] {
					if fl == l {
						combined = append(combined, fl)
					}
				}
			}
		}
		for i, l := range combined {
			if l != i {
				t.Fatalf("warm hook fire %d is layer %d, want %d (layer order broken; fires=%v)", i, l, i, fires)
			}
		}
		assertBitIdenticalLogits(t, gotOn, gotOff, "flag-on f32 lane")
	})

	t.Run("q8", func(t *testing.T) {
		m := NewSynthetic(cfg)
		m.Quantize()

		bsDefault := m.NewBatchSession(B)
		bsDefault.SetQuant(true)
		gotDefault := bsDefault.PrefillEach(prompts)
		if len(bsDefault.Seqs) != B {
			t.Fatalf("q8 default arm returned %d sessions, want %d", len(bsDefault.Seqs), B)
		}

		var onFires []int
		bsOn := m.NewBatchSession(B)
		bsOn.SetQuant(true)
		for _, s := range bsOn.Seqs {
			s.SetPrefillExpertWarm(true, func(l int) { onFires = append(onFires, l) })
		}
		gotOn := bsOn.PrefillEach(prompts)

		if len(onFires) != cfg.NumLayers {
			t.Fatalf("q8 flag on: %d warm hook fires, want %d (one pass per layer; fires=%v)",
				len(onFires), cfg.NumLayers, onFires)
		}
		for i, l := range onFires {
			if l != i {
				t.Fatalf("q8 warm hook fire %d is layer %d, want %d (layer order broken; fires=%v)", i, l, i, onFires)
			}
		}
		assertBitIdenticalLogits(t, gotOn, gotDefault, "q8 lane")
	})
}
