package model

import (
	"math"
	"math/rand"
	"strings"
	"testing"
)

func TestGLMMoeFFNSplitHostBatchedMatchesLoop(t *testing.T) {
	const H, MI, E, K = 256, 256, 6, 2 // dims in multiples of qkK (256); realistic top-k
	cfg := Config{
		HiddenSize: H, NumLayers: 1, NumHeads: 1, NumKVHeads: 1, HeadDim: 2,
		IntermediateSize: MI, MoEIntermediateSize: MI, VocabSize: 4,
		RMSNormEps: 1e-5, RopeTheta: 10000,
		NumExperts: E, NumExpertsPerTok: K, NormTopKProb: true, EOSTokenID: -1,
	}
	rng := rand.New(rand.NewSource(12972))

	mkQ4K := func(out, in int) *q4kTensor {
		nblk := in / qkK
		raw := make([]byte, out*nblk*q4kBlockBytes)
		blk := make([]byte, q4kBlockBytes)
		for o := 0; o < out; o++ {
			for b := 0; b < nblk; b++ {
				randQ4KBlock(rng, blk)
				copy(raw[(o*nblk+b)*q4kBlockBytes:], blk)
			}
		}
		return quantizeQ4KFromRaw(raw, out, in)
	}
	mkQ6K := func(out, in int) *kQuantTensor {
		nblk := in / qkK
		raw := make([]byte, out*nblk*q6kBlockBytes)
		for i := range raw {
			raw[i] = byte(rng.Intn(256))
		}
		return quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	}

	m := &Model{Cfg: cfg}
	m.q4kw = map[string]*q4kTensor{}
	m.kqw = map[string]*kQuantTensor{}
	m.q4kw[routerName(0)] = mkQ4K(E, H)
	for e := 0; e < E; e++ {
		m.q4kw[expertName(0, e, "gate_proj.weight")] = mkQ4K(MI, H)
		m.q4kw[expertName(0, e, "up_proj.weight")] = mkQ4K(MI, H)
		m.kqw[expertName(0, e, "down_proj.weight")] = mkQ6K(H, MI)
	}

	s := &Session{M: m, CPUOffloadExperts: true}
	mat := s.glmDsaMatKernel()
	sk, ok := mat.(splitKernel)
	if !ok {
		t.Fatalf("glmDsaMatKernel returned %T, want splitKernel for CPUOffloadExperts", mat)
	}
	if _, ok := sk.host.(sessionResidentKernel); !ok {
		t.Fatalf("glmDsaMatKernel split host is %T, want sessionResidentKernel", sk.host)
	}
	if sk.onHost == nil {
		t.Fatalf("glmDsaMatKernel split carries a nil onHost predicate")
	}

	xn := make([]float32, H)
	for i := range xn {
		xn[i] = float32(rng.NormFloat64())
	}
	picks := glmRoute(m, 0, xn, mat)
	if len(picks) != K {
		t.Fatalf("router returned %d picks, want top-k=%d", len(picks), K)
	}

	if !splitHostResidentExperts(mat, 0, picks) {
		t.Fatalf("splitHostResidentExperts declined the all-host-routed --n-cpu-moe split — the batch wiring is not reached")
	}

	wantLoop := make([]float32, H)
	for _, pk := range picks {
		out := expertSwiGLU(m, 0, pk.expert, xn, mat)
		for i := 0; i < H; i++ {
			wantLoop[i] += pk.weight * out[i]
		}
	}

	probe := make([]float32, H)
	if !m.hostBatchedGLMExperts(0, xn, probe, picks) {
		t.Fatalf("hostBatchedGLMExperts declined for a resident q4_k_m split — the lever did not fire")
	}
	resetHostBatchedExpertDispatch()

	got := glmMoeFFN{}.apply(m, 0, xn, mat)

	layers, experts := hostBatchedExpertDispatch()
	if layers != 1 {
		t.Fatalf("glmMoeFFN split apply fired the batched host-experts path %d times, want exactly 1 — the #12972 wiring is not reached", layers)
	}
	if experts != int64(len(picks)) {
		t.Fatalf("glmMoeFFN split batched dispatch counted %d experts, want len(picks)=%d", experts, len(picks))
	}

	var maxAbs float64
	for i := 0; i < H; i++ {
		if d := math.Abs(float64(got[i] - wantLoop[i])); d > maxAbs {
			maxAbs = d
		}
	}
	if maxAbs != 0 {
		t.Fatalf("glmMoeFFN split batched vs per-expert loop max|Δ|=%g, want 0 (bit-identity)", maxAbs)
	}
	var norm float64
	for _, v := range got {
		norm += float64(v) * float64(v)
	}
	if norm == 0 {
		t.Fatalf("delta is all-zero; test is vacuous (experts contributed nothing)")
	}
	t.Logf("glmMoeFFN --n-cpu-moe split batched == per-expert loop, max|Δ|=0 over %d picks", len(picks))
}

func TestMoEFFNSplitHostBatchedMatchesLoop(t *testing.T) {
	const H, MI, E, K = 256, 256, 6, 2
	cfg := Config{
		HiddenSize: H, NumLayers: 1, NumHeads: 1, NumKVHeads: 1, HeadDim: 2,
		IntermediateSize: MI, MoEIntermediateSize: MI, VocabSize: 4,
		RMSNormEps: 1e-5, RopeTheta: 10000,
		NumExperts: E, NumExpertsPerTok: K, NormTopKProb: true, EOSTokenID: -1,
	}
	rng := rand.New(rand.NewSource(12973))

	mkQ4K := func(out, in int) *q4kTensor {
		nblk := in / qkK
		raw := make([]byte, out*nblk*q4kBlockBytes)
		blk := make([]byte, q4kBlockBytes)
		for o := 0; o < out; o++ {
			for b := 0; b < nblk; b++ {
				randQ4KBlock(rng, blk)
				copy(raw[(o*nblk+b)*q4kBlockBytes:], blk)
			}
		}
		return quantizeQ4KFromRaw(raw, out, in)
	}
	mkQ6K := func(out, in int) *kQuantTensor {
		nblk := in / qkK
		raw := make([]byte, out*nblk*q6kBlockBytes)
		for i := range raw {
			raw[i] = byte(rng.Intn(256))
		}
		return quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	}

	m := &Model{Cfg: cfg, q4kw: map[string]*q4kTensor{}, kqw: map[string]*kQuantTensor{}}
	m.q4kw[routerName(0)] = mkQ4K(E, H)
	for e := 0; e < E; e++ {
		m.q4kw[expertName(0, e, "gate_proj.weight")] = mkQ4K(MI, H)
		m.q4kw[expertName(0, e, "up_proj.weight")] = mkQ4K(MI, H)
		m.kqw[expertName(0, e, "down_proj.weight")] = mkQ6K(H, MI)
	}

	mat := splitKernel{host: residentKernel{m}, device: residentKernel{m}, onHost: isExpertWeight}
	xn := make([]float32, H)
	for i := range xn {
		xn[i] = float32(rng.NormFloat64())
	}
	picks := route(m, 0, xn, mat)

	wantLoop := make([]float32, H)
	for _, pk := range picks {
		out := expertSwiGLU(m, 0, pk.expert, xn, mat)
		for i := 0; i < H; i++ {
			wantLoop[i] += pk.weight * out[i]
		}
	}
	resetHostBatchedExpertDispatch()
	got := moeFFN{}.apply(m, 0, xn, mat)

	layers, experts := hostBatchedExpertDispatch()
	if layers != 1 {
		t.Fatalf("moeFFN split apply fired the batched host-experts path %d times, want exactly 1 — the #12972 wiring is not reached", layers)
	}
	if experts != int64(len(picks)) {
		t.Fatalf("moeFFN split batched dispatch counted %d experts, want len(picks)=%d", experts, len(picks))
	}

	var maxAbs float64
	for i := 0; i < H; i++ {
		if d := math.Abs(float64(got[i] - wantLoop[i])); d > maxAbs {
			maxAbs = d
		}
	}
	if maxAbs != 0 {
		t.Fatalf("moeFFN split batched vs per-expert loop max|Δ|=%g, want 0 (bit-identity)", maxAbs)
	}
	var norm float64
	for _, v := range got {
		norm += float64(v) * float64(v)
	}
	if norm == 0 {
		t.Fatalf("delta is all-zero; test is vacuous")
	}
}

func TestSplitHostResidentExpertsDeclinesGradedSpill(t *testing.T) {
	const H = 256
	cfg := Config{HiddenSize: H, NumLayers: 1, NumHeads: 1, NumKVHeads: 1, HeadDim: 2,
		IntermediateSize: H, MoEIntermediateSize: H, VocabSize: 4, NumExperts: 4, NumExpertsPerTok: 2}
	m := &Model{Cfg: cfg}
	allHost := func(string) bool { return true }
	picks := []routePick{{expert: 0, weight: 0.6}, {expert: 1, weight: 0.4}}

	if !splitHostResidentExperts(splitKernel{host: residentKernel{m}, device: residentKernel{m}, onHost: allHost}, 0, picks) {
		t.Fatalf("all-host picks declined; want admitted")
	}

	if !splitHostResidentExperts(splitKernel{host: sessionResidentKernel{&Session{M: m}}, device: residentKernel{m}, onHost: allHost}, 0, picks) {
		t.Fatalf("session-owned resident host declined; want admitted")
	}

	graded := func(name string) bool {
		return isExpertWeight(name) && !strings.Contains(name, ".mlp.experts.1.")
	}
	if splitHostResidentExperts(splitKernel{host: residentKernel{m}, device: residentKernel{m}, onHost: graded}, 0, picks) {
		t.Fatalf("graded split with a device-kept picked expert was ADMITTED — it would steal that expert to the host")
	}

	if splitHostResidentExperts(residentKernel{m}, 0, picks) {
		t.Fatalf("bare residentKernel admitted by splitHostResidentExperts; want decline")
	}
	if splitHostResidentExperts(splitKernel{host: f32Kernel{m}, device: residentKernel{m}, onHost: allHost}, 0, picks) {
		t.Fatalf("non-resident host admitted; want decline")
	}
	if splitHostResidentExperts(splitKernel{host: residentKernel{m}, device: residentKernel{m}}, 0, picks) {
		t.Fatalf("nil onHost admitted; want decline")
	}
}
