package model

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"
)

func qwen35HybridTestCfg() Config {
	return Config{
		HiddenSize:            32,
		NumLayers:             4,
		NumHeads:              4,
		NumKVHeads:            2,
		HeadDim:               8,
		IntermediateSize:      64,
		VocabSize:             97,
		RMSNormEps:            1e-5,
		RopeTheta:             10000,
		TieWordEmbeddings:     true,
		EOSTokenID:            -1,
		LayerTypes:            []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		LinearConvKernelDim:   3,
		LinearKeyHeadDim:      8,
		LinearNumKeyHeads:     2,
		LinearValueHeadDim:    8,
		LinearNumValueHeads:   4,
		AttnOutputGate:        true,
		FullAttentionInterval: 4,
		NormGain1p:            true,
	}
}

func TestQwen35HybridSessionMatchesForwardAndPersistsState(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	m := NewSynthetic(cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23}

	forward := m.Forward(prompt).Logits[len(prompt)-1]
	prefill := m.NewSession().Prefill(prompt)
	if d := maxAbsDelta(forward, prefill); d > 2e-5 {
		t.Fatalf("hybrid Prefill differs from cacheless Forward, max|delta|=%g", d)
	}

	full := m.NewSession().Prefill(prompt)
	split := m.NewSession()
	split.Prefill(prompt[:3])
	var splitLogits []float32
	for _, id := range prompt[3:] {
		splitLogits = split.Step(id)
	}
	assertFloat32BitsEqual(t, "hybrid split prefill/decode", full, splitLogits)

	base := m.NewSession()
	base.Prefill(prompt[:5])
	reuse := m.SessionFromPrefix(base.Cache)
	reuseLogits := reuse.Step(prompt[5])
	recompute := m.NewSession().Prefill(prompt[:6])
	assertFloat32BitsEqual(t, "hybrid cloned recurrent prefix", recompute, reuseLogits)
}

func TestQwen35HybridEvictReturnsTypedUnsupportedVerdictFailClosed(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	prefix := []int{3, 7, 11}
	poison := []int{5, 17}
	query := []int{19, 23}

	s := m.NewSession()
	s.Prefill(prefix)
	s.Prefill(poison)
	s.Prefill(query)

	wantLayers := s.Cache.linear.recurrentLayers()
	if len(wantLayers) == 0 {
		t.Fatal("synthetic hybrid cache has no recurrent layers; test would be vacuous")
	}

	snap := s.Cache.Clone()

	canErr := s.Cache.CanEvict()
	var verdict *RecurrentEvictUnsupportedError
	if !errors.As(canErr, &verdict) {
		t.Fatalf("CanEvict() = %v, want *RecurrentEvictUnsupportedError", canErr)
	}
	if !eq(verdict.Layers, wantLayers) {
		t.Fatalf("verdict.Layers = %v, want %v", verdict.Layers, wantLayers)
	}

	removed, err := s.Cache.TryEvict(len(prefix), len(poison))
	if removed != 0 {
		t.Fatalf("TryEvict removed = %d, want 0 (fail-closed)", removed)
	}
	var tryVerdict *RecurrentEvictUnsupportedError
	if !errors.As(err, &tryVerdict) {
		t.Fatalf("TryEvict err = %v, want *RecurrentEvictUnsupportedError", err)
	}
	assertKVCacheUnchanged(t, "TryEvict fail-closed", snap, s.Cache)

	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatal("Evict on hybrid cache did not panic")
			}
			perr, ok := r.(*RecurrentEvictUnsupportedError)
			if !ok {
				t.Fatalf("Evict panic = %T (%v), want *RecurrentEvictUnsupportedError", r, r)
			}
			if !eq(perr.Layers, wantLayers) {
				t.Fatalf("panic verdict.Layers = %v, want %v", perr.Layers, wantLayers)
			}
		}()
		s.Cache.Evict(len(prefix), len(poison))
	}()
	assertKVCacheUnchanged(t, "Evict panic fail-closed", snap, s.Cache)

	denseCfg := Config{
		HiddenSize: 32, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8,
		IntermediateSize: 64, VocabSize: 97, RMSNormEps: 1e-5, RopeTheta: 10000,
	}
	dense := NewSynthetic(denseCfg).NewSession()
	dense.Prefill([]int{1, 2, 3, 4, 5})
	if err := dense.Cache.CanEvict(); err != nil {
		t.Fatalf("dense CanEvict() = %v, want nil", err)
	}
	if removed, err := dense.Cache.TryEvict(1, 2); err != nil || removed != 2 {
		t.Fatalf("dense TryEvict = (%d, %v), want (2, nil)", removed, err)
	}
}

func assertKVCacheUnchanged(t *testing.T, label string, want, got *KVCache) {
	t.Helper()
	if want.Len() != got.Len() {
		t.Fatalf("%s: Len = %d, want %d", label, got.Len(), want.Len())
	}
	for l := range want.K {
		assertFloat32BitsEqual(t, label+" K layer "+itoa(l), want.K[l], got.K[l])
		assertFloat32BitsEqual(t, label+" Kraw layer "+itoa(l), want.Kraw[l], got.Kraw[l])
		assertFloat32BitsEqual(t, label+" V layer "+itoa(l), want.V[l], got.V[l])
	}
	if (want.linear == nil) != (got.linear == nil) {
		t.Fatalf("%s: linear cache nil mismatch", label)
	}
	if want.linear != nil {
		for l := range want.linear.layers {
			wl, gl := want.linear.layers[l], got.linear.layers[l]
			for h := range wl.recurrent {
				assertFloat32BitsEqual(t, label+" recurrent l"+itoa(l)+" h"+itoa(h), wl.recurrent[h], gl.recurrent[h])
			}
			for i := range wl.conv {
				assertFloat32BitsEqual(t, label+" conv l"+itoa(l)+" r"+itoa(i), wl.conv[i], gl.conv[i])
			}
		}
	}
}

func TestQwen35HybridQuantTokenLoopPersistsState(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	m.Quantize()
	prompt := []int{3, 7, 11, 5, 17, 19, 23}

	full := m.NewSession()
	full.Quant = true
	fullLogits := full.Prefill(prompt)

	split := m.NewSession()
	split.Quant = true
	split.Prefill(prompt[:4])
	var splitLogits []float32
	for _, id := range prompt[4:] {
		splitLogits = split.Step(id)
	}
	assertFloat32BitsEqual(t, "hybrid q8 split prefill/decode", fullLogits, splitLogits)
	for i, v := range splitLogits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("hybrid q8 logit[%d] = %v", i, v)
		}
	}
}

func TestQwen35HybridQuantBatchedPrefillMatchesTokenLoop(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	m.Quantize()
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	ref := m.NewSession()
	ref.Quant = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headQ(refHidden)

	gotSession := m.NewSession()
	gotSession.Quant = true
	got := gotSession.Prefill(prompt)

	assertQuantLogitsClose(t, "hybrid q8 batched prefill logits", want, got)
	assertKVCacheQuantClose(t, "hybrid q8 batched prefill", ref.Cache, gotSession.Cache)
	assertLinearAttnCacheQuantClose(t, "hybrid q8 batched prefill", ref.Cache.linear, gotSession.Cache.linear)
}

func TestQwen35HybridQuantBatchedPrefillNoLogitsMatchesPrefillState(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	m.Quantize()
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	want := m.NewSession()
	want.Quant = true
	if logits := want.Prefill(prompt); len(logits) != m.Cfg.VocabSize {
		t.Fatalf("Prefill logits len = %d, want %d", len(logits), m.Cfg.VocabSize)
	}

	got := m.NewSession()
	got.Quant = true
	got.PrefillNoLogits(prompt)

	assertKVCacheQuantClose(t, "hybrid q8 batched no-logits prefill", want.Cache, got.Cache)
	assertLinearAttnCacheQuantClose(t, "hybrid q8 batched no-logits prefill", want.Cache.linear, got.Cache.linear)
}

func TestQwen35HybridQPhaseProfilerRecordsPrefillAndDecode(t *testing.T) {
	m := NewSynthetic(qwen35HybridTestCfg())
	m.Quantize()
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	s := m.NewSession()
	s.Quant = true
	pp := NewPhaseProfiler()
	s.PhaseProfiler = pp
	t0 := time.Now()
	logits := s.Prefill(prompt)
	prefill := pp.Snapshot("prefill", len(prompt), 0, time.Since(t0).Nanoseconds())
	if len(logits) != m.Cfg.VocabSize {
		t.Fatalf("Prefill logits len = %d, want %d", len(logits), m.Cfg.VocabSize)
	}
	for _, phase := range []string{
		"q8_panel_quantize",
		"qwen35_linear_recurrent",
		"qwen35_full_attn",
		"mlp_gate_up_proj",
		"lm_head_q8",
	} {
		if phaseCalls(prefill, phase) == 0 {
			t.Fatalf("prefill phase %q was not recorded: %#v", phase, prefill.Phases)
		}
	}

	pp = NewPhaseProfiler()
	s.PhaseProfiler = pp
	t0 = time.Now()
	logits = s.Step(67)
	decode := pp.Snapshot("decode", len(prompt), 1, time.Since(t0).Nanoseconds())
	if len(logits) != m.Cfg.VocabSize {
		t.Fatalf("Step logits len = %d, want %d", len(logits), m.Cfg.VocabSize)
	}
	for _, phase := range []string{
		"qwen35_linear_step_recurrent",
		"full_attn_decode",
		"mlp_decode",
		"lm_head_q8",
	} {
		if phaseCalls(decode, phase) == 0 {
			t.Fatalf("decode phase %q was not recorded: %#v", phase, decode.Phases)
		}
	}
}

func TestLinearAttnConvWindowReusesFullBuffer(t *testing.T) {
	var st linearAttnLayerState
	r1 := []float32{1, 2, 3}
	r2 := []float32{4, 5, 6}
	r3 := []float32{7, 8, 9}

	st.pushConvRow(r1, 2)
	st.pushConvRow(r2, 2)
	firstBuf := &st.conv[0][0]
	secondBuf := &st.conv[1][0]

	st.pushConvRow(r3, 2)
	if len(st.conv) != 2 {
		t.Fatalf("conv len=%d, want 2", len(st.conv))
	}
	if &st.conv[0][0] != secondBuf {
		t.Fatal("conv window did not retain the newer history row")
	}
	if &st.conv[1][0] != firstBuf {
		t.Fatal("conv window did not reuse the evicted row buffer")
	}
	want := [][]float32{r2, r3}
	for i := range want {
		for j := range want[i] {
			if st.conv[i][j] != want[i][j] {
				t.Fatalf("conv[%d][%d]=%v, want %v", i, j, st.conv[i][j], want[i][j])
			}
		}
	}
	r3[0] = 99
	if st.conv[1][0] != 7 {
		t.Fatal("conv row aliases caller buffer")
	}
}

func phaseCalls(p *PhaseProfile, phase string) int {
	for _, st := range p.Phases {
		if st.Phase == phase {
			return st.Calls
		}
	}
	return 0
}

func assertLinearAttnCacheQuantClose(t *testing.T, label string, want, got *linearAttnCache) {
	t.Helper()
	if want == nil || got == nil {
		if want != got {
			t.Fatalf("%s linear cache nil mismatch", label)
		}
		return
	}
	if len(want.layers) != len(got.layers) {
		t.Fatalf("%s linear cache layers = %d, want %d", label, len(got.layers), len(want.layers))
	}
	for l := range want.layers {
		wl, gl := want.layers[l], got.layers[l]
		if len(wl.recurrent) != len(gl.recurrent) {
			t.Fatalf("%s layer %d recurrent heads = %d, want %d", label, l, len(gl.recurrent), len(wl.recurrent))
		}
		for h := range wl.recurrent {
			assertMaxAbsAtMost(t, label+" layer "+itoa(l)+" recurrent head "+itoa(h), wl.recurrent[h], gl.recurrent[h], 1e-5)
		}
		if len(wl.conv) != len(gl.conv) {
			t.Fatalf("%s layer %d conv rows = %d, want %d", label, l, len(gl.conv), len(wl.conv))
		}
		for i := range wl.conv {
			assertMaxAbsAtMost(t, label+" layer "+itoa(l)+" conv row "+itoa(i), wl.conv[i], gl.conv[i], 1e-5)
		}
	}
}

func BenchmarkQwen38GatedDeltaNetStep(b *testing.B) {
	const (
		kHd = 128
		vHd = 128
		nK  = 16
		nV  = 48
	)
	state := make([][]float32, nV)
	for h := 0; h < nV; h++ {
		state[h] = make([]float32, kHd*vHd)
		for i := range state[h] {
			state[h][i] = 0.01
		}
	}
	qNorm := make([]float32, nK*kHd)
	kNorm := make([]float32, nK*kHd)
	v := make([]float32, nV*vHd)
	core := make([]float32, nV*vHd)
	for i := range qNorm {
		qNorm[i] = 0.05
		kNorm[i] = 0.05
	}
	for i := range v {
		v[i] = 0.02
	}
	bvec := make([]float32, nV)
	avec := make([]float32, nV)
	aLog := make([]float32, nV)
	dtBias := make([]float32, nV)
	for h := 0; h < nV; h++ {
		bvec[h] = 0.5
		avec[h] = 0.1
		aLog[h] = -0.5
		dtBias[h] = 0.1
	}
	repeat := nV / nK

	kvmem := make([]float32, vHd)
	delta := make([]float32, vHd)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for h := 0; h < nV; h++ {
			kh := h / repeat
			qn := qNorm[kh*kHd : (kh+1)*kHd]
			kn := kNorm[kh*kHd : (kh+1)*kHd]
			vh := v[h*vHd : (h+1)*vHd]
			st := state[h]
			bt := sigmoidf(bvec[h])
			a := float32(math.Exp(float64(aLog[h])))
			dt := softplus(avec[h] + dtBias[h])
			g := float32(math.Exp(float64(-a * dt)))
			od := core[h*vHd : (h+1)*vHd]
			VectorizedHeadStep(st, qn, kn, vh, bt, g, od, kvmem, delta)
		}
	}
}

func TestMTPForwardSpeculativeMTP(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	m := NewSynthetic(cfg)
	ctx := context.Background()

	prompt := []int{3, 7, 11, 5}
	oracle := m.NewSession()
	oracleLogits := oracle.Prefill(prompt)
	if len(oracleLogits) != cfg.VocabSize {
		t.Fatalf("oracle prefill logits = %d, want %d", len(oracleLogits), cfg.VocabSize)
	}
	var drafts [4]int
	for i := range drafts {
		drafts[i] = argmaxF32(oracleLogits)
		oracleLogits = oracle.Step(drafts[i])
	}
	wantNext := append(drafts[:], argmaxF32(oracleLogits))

	s := m.NewSession()
	boundary := s.Prefill(prompt)
	s.SetLastLogits(boundary)

	basePos := s.Cache.Len()
	if basePos != len(prompt) {
		t.Fatalf("base cache len = %d, want %d", basePos, len(prompt))
	}

	accepted, nextTokens, err := ForwardSpeculativeMTP(ctx, s, drafts)
	if err != nil {
		t.Fatalf("ForwardSpeculativeMTP failed: %v", err)
	}
	if accepted != len(drafts) {
		t.Fatalf("accepted = %d, want %d", accepted, len(drafts))
	}
	if len(nextTokens) != len(wantNext) {
		t.Fatalf("len(nextTokens) = %d, want %d", len(nextTokens), len(wantNext))
	}
	for i := range wantNext {
		if nextTokens[i] != wantNext[i] {
			t.Fatalf("nextTokens[%d] = %d, want ordinary token %d", i, nextTokens[i], wantNext[i])
		}
	}
	if s.Cache.Len() != oracle.Cache.Len() {
		t.Fatalf("speculative cache len = %d, want ordinary cache len %d", s.Cache.Len(), oracle.Cache.Len())
	}
	gotContinuation := s.Step(wantNext[len(wantNext)-1])
	wantContinuation := oracle.Step(wantNext[len(wantNext)-1])
	if len(gotContinuation) != len(wantContinuation) {
		t.Fatalf("continuation logits = %d, want %d", len(gotContinuation), len(wantContinuation))
	}
	for i := range wantContinuation {
		if math.Float32bits(gotContinuation[i]) != math.Float32bits(wantContinuation[i]) {
			t.Fatalf("continuation logits[%d] = %08x, want ordinary %08x", i, math.Float32bits(gotContinuation[i]), math.Float32bits(wantContinuation[i]))
		}
	}

	beforeCancelLen := s.Cache.Len()
	cancCtx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, err = ForwardSpeculativeMTP(cancCtx, s, drafts)
	if err == nil {
		t.Errorf("expected error on cancelled context, got nil")
	}
	if s.Cache.Len() != beforeCancelLen {
		t.Fatalf("cancelled verification changed cache len to %d, want %d", s.Cache.Len(), beforeCancelLen)
	}

	s2 := m.NewSession()
	boundary2 := s2.Prefill(prompt)
	s2.SetLastLogits(boundary2)
	acc2, next2, err2 := m.ForwardSpeculativeMTP(ctx, s2, drafts)
	if err2 != nil {
		t.Fatalf("m.ForwardSpeculativeMTP failed: %v", err2)
	}
	if acc2 != accepted || len(next2) != len(nextTokens) {
		t.Fatalf("method vs function mismatch: acc2=%d (want %d), len(next2)=%d (want %d)",
			acc2, accepted, len(next2), len(nextTokens))
	}
	for i := range nextTokens {
		if next2[i] != nextTokens[i] {
			t.Fatalf("method nextTokens[%d] = %d, want function token %d", i, next2[i], nextTokens[i])
		}
	}
	gotMethodContinuation := s2.Step(wantNext[len(wantNext)-1])
	for i := range wantContinuation {
		if math.Float32bits(gotMethodContinuation[i]) != math.Float32bits(wantContinuation[i]) {
			t.Fatalf("method continuation logits[%d] = %08x, want ordinary %08x", i, math.Float32bits(gotMethodContinuation[i]), math.Float32bits(wantContinuation[i]))
		}
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestQwen35DoubleShiftNormProtection(t *testing.T) {
	trunk := map[string]tensorMeta{
		"model.layers.0.input_layernorm.weight":  {},
		"model.norm.weight":                      {},
		"model.layers.0.self_attn.q_proj.weight": {},
	}
	base := Qwen35TrunkShiftNormNames(trunk)
	if len(base) != 2 {
		t.Fatalf("trunk shift names=%v want 2", base)
	}
	with := map[string]tensorMeta{"mtp.norm.weight": {}, "mtp.layers.0.input_layernorm.weight": {}}
	for k, v := range trunk {
		with[k] = v
	}
	got := Qwen35TrunkShiftNormNames(with)
	if len(got) != len(base) || got[0] != base[0] || got[1] != base[1] {
		t.Fatalf("with mtp.* got %v want %v", got, base)
	}
}

func TestValidateQSAPerplexityParity(t *testing.T) {
	tests := []struct {
		name      string
		dense     []float32
		sparse    []float32
		wantErr   bool
		wantRelL2 float64
	}{
		{
			name:    "empty dense",
			dense:   nil,
			sparse:  []float32{1, 2},
			wantErr: true,
		},
		{
			name:    "empty sparse",
			dense:   []float32{1, 2},
			sparse:  nil,
			wantErr: true,
		},
		{
			name:    "dense shorter than sparse",
			dense:   []float32{1, 2},
			sparse:  []float32{1, 2, 3},
			wantErr: true,
		},
		{
			name:    "dense longer than sparse",
			dense:   []float32{1, 2, 3},
			sparse:  []float32{1, 2},
			wantErr: true,
		},
		{
			name:      "zero dense and zero sparse",
			dense:     []float32{0, 0, 0},
			sparse:    []float32{0, 0, 0},
			wantErr:   false,
			wantRelL2: 0,
		},
		{
			name:    "zero dense and nonzero sparse",
			dense:   []float32{0, 0, 0},
			sparse:  []float32{0, 0.25, 0},
			wantErr: true,
		},
		{
			name:      "exact match",
			dense:     []float32{1.5, -2.0, 3.25},
			sparse:    []float32{1.5, -2.0, 3.25},
			wantErr:   false,
			wantRelL2: 0,
		},
		{
			name:    "exceeds tolerance",
			dense:   []float32{1.0, 1.0, 1.0},
			sparse:  []float32{1.1, 1.0, 1.0},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ValidateQSAPerplexityParity(tc.dense, tc.sparse)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("ValidateQSAPerplexityParity(%v, %v) = (%g, nil), want error", tc.dense, tc.sparse, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("ValidateQSAPerplexityParity(%v, %v) unexpected error: %v", tc.dense, tc.sparse, err)
			}
			if got != tc.wantRelL2 {
				t.Fatalf("ValidateQSAPerplexityParity(%v, %v) relL2 = %g, want %g", tc.dense, tc.sparse, got, tc.wantRelL2)
			}
		})
	}
}
