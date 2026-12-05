package model

import (
	"math"
	"testing"

	"fmt"
	"path/filepath"
	"reflect"
)

func mkVec(n int, seed uint64) []float32 {
	v := make([]float32, n)
	s := seed
	for i := range v {
		s = s*6364136223846793005 + 1442695040888963407
		v[i] = float32(int64(s>>40))/float32(1<<23) - 0.5
	}
	return v
}

func TestQ8FastDecodeSessionRejectsResidentQ4(t *testing.T) {
	cfg := Config{
		HiddenSize:       256,
		NumLayers:        2,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          64,
		IntermediateSize: 256,
	}
	if !q8FastDecodeOK(cfg) {
		t.Fatal("fixture must be eligible for the Q8 fast decode path")
	}
	if !q8FastDecodeSessionOK(&Session{}, cfg) {
		t.Fatal("plain Q8 session should keep the fast decode path")
	}
	if q8FastDecodeSessionOK(&Session{Q4: true}, cfg) {
		t.Fatal("resident Q4 session must use the blockStep mat-kernel path")
	}
	if q8FastDecodeSessionOK(&Session{Q4K: true}, cfg) {
		t.Fatal("resident Q4_K session must use the blockStep mat-kernel path")
	}
}

func TestQ8FastDecodeSessionAllowsHybridWhenVectorizedGDNAvailable(t *testing.T) {
	cfg := Config{
		HiddenSize:          256,
		NumLayers:           2,
		NumHeads:            4,
		NumKVHeads:          2,
		HeadDim:             64,
		IntermediateSize:    256,
		LayerTypes:          []string{"linear_attention", "full_attention"},
		LinearKeyHeadDim:    128,
		LinearValueHeadDim:  128,
		LinearNumKeyHeads:   1,
		LinearNumValueHeads: 1,
	}
	if !cfg.IsHybrid() {
		t.Fatal("fixture must be recognized as hybrid")
	}

	t.Setenv("FAK_VECTORIZED_DELTANET", "1")
	available := HasVectorizedDeltaNetFor(128, 128)
	if got := q8FastDecodeSessionOK(&Session{}, cfg); got != available {
		t.Fatalf("hybrid fast-decode eligibility=%v, vectorized kernel availability=%v", got, available)
	}
	if got := q8FastDecodeSessionOK(&Session{Q4K: true}, cfg); got != available {
		t.Fatalf("hybrid Q4_K fast-decode eligibility=%v, vectorized kernel availability=%v", got, available)
	}

	t.Setenv("FAK_VECTORIZED_DELTANET", "0")
	if HasVectorizedDeltaNet() {
		t.Fatal("HasVectorizedDeltaNet must be false when FAK_VECTORIZED_DELTANET=0")
	}
	if q8FastDecodeSessionOK(&Session{}, cfg) {
		t.Fatal("hybrid model must be refused by q8FastDecodeSessionOK when vectorized GDN is unavailable")
	}
}

func TestQ8FastDecodeSessionOK(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	cfg.LinearKeyHeadDim = 128
	cfg.LinearValueHeadDim = 128
	if !cfg.IsHybrid() {
		t.Fatal("fixture must be recognized as hybrid")
	}

	t.Setenv("FAK_VECTORIZED_DELTANET", "1")
	available := HasVectorizedDeltaNetFor(128, 128)
	if got := q8FastDecodeSessionOK(&Session{}, cfg); got != available {
		t.Fatalf("hybrid fast-decode eligibility=%v, vectorized kernel availability=%v", got, available)
	}
	if got := q8FastDecodeSessionOK(&Session{Q4K: true}, cfg); got != available {
		t.Fatalf("hybrid Q4_K fast-decode eligibility=%v, vectorized kernel availability=%v", got, available)
	}

	t.Setenv("FAK_VECTORIZED_DELTANET", "0")
	if HasVectorizedDeltaNet() {
		t.Fatal("HasVectorizedDeltaNet must be false when FAK_VECTORIZED_DELTANET=0")
	}
	if q8FastDecodeSessionOK(&Session{}, cfg) {
		t.Fatal("hybrid model must be refused by q8FastDecodeSessionOK when vectorized GDN is unavailable")
	}
	if q8FastDecodeSessionOK(&Session{Q4K: true}, cfg) {
		t.Fatal("hybrid mixed-quantization session must be refused by q8FastDecodeSessionOK when vectorized GDN is unavailable")
	}
	if !available {
		t.Skip("AVX-512 GDN unavailable; capability fail-closed assertions passed")
	}

	m := NewSynthetic(cfg)
	m.Quantize()

	t.Setenv("FAK_VECTORIZED_DELTANET", "0")
	ResetGDNStepCounters()
	sScalar := m.NewSession()
	sScalar.Quant = true
	scalarHidden := sScalar.tokenHiddenQ(3, 0)

	if calls := ScalarGDNStepCalls(); calls == 0 {
		t.Fatalf("expected ScalarGDNStepCalls > 0 when FAK_VECTORIZED_DELTANET=0, got %d", calls)
	}
	if calls := VectorizedGDNStepCalls(); calls != 0 {
		t.Fatalf("expected VectorizedGDNStepCalls == 0 when FAK_VECTORIZED_DELTANET=0, got %d (vectorized kernel was not bypassed)", calls)
	}

	t.Setenv("FAK_VECTORIZED_DELTANET", "1")
	ResetGDNStepCounters()
	sVec := m.NewSession()
	sVec.Quant = true
	vecHidden := sVec.tokenHiddenQ(3, 0)

	if calls := VectorizedGDNStepCalls(); calls == 0 {
		t.Fatalf("expected VectorizedGDNStepCalls > 0 when FAK_VECTORIZED_DELTANET=1, got %d", calls)
	}
	if calls := ScalarGDNStepCalls(); calls != 0 {
		t.Fatalf("expected ScalarGDNStepCalls == 0 when FAK_VECTORIZED_DELTANET=1, got %d", calls)
	}

	if d := maxAbsDelta(scalarHidden, vecHidden); d > 1e-5 {
		t.Fatalf("scalar and vectorized decode hidden states differ: max|delta|=%g > 1e-5", d)
	}
	if cos := cosineF32(t, scalarHidden, vecHidden); cos < 0.99999 {
		t.Fatalf("scalar and vectorized decode hidden states cosine similarity %g < 0.99999", cos)
	}
}

func TestQ8RoundMatchesMathRound(t *testing.T) {
	ref := func(x float32) int8 {
		r := math.Round(float64(x))
		if r > 127 {
			r = 127
		} else if r < -127 {
			r = -127
		}
		return int8(r)
	}
	pts := []float32{0.49999997, -0.49999997, 0.5, -0.5, 1.5, -1.5, 126.5, -126.5, 127, -127, 0, 2.5, -2.5}
	for k := 0; k < 200000; k++ {
		x := float32(k)/787.0 - 127.0 // sweep ~[-127,127] off-grid
		pts = append(pts, x)
	}
	for _, x := range pts {
		if got, want := q8round(x), ref(x); got != want {
			t.Fatalf("q8round(%v)=%d != math.Round ref %d", x, got, want)
		}
	}
}

func TestQdot8MatchesF32(t *testing.T) {
	dims := []int{32, 64, 576, 1536}
	for _, in := range dims {
		for trial := 0; trial < 8; trial++ {
			w := mkVec(in, uint64(in*1000+trial*7+1))
			x := mkVec(in, uint64(in*31+trial*13+99))
			var ref float64
			for i := 0; i < in; i++ {
				ref += float64(w[i]) * float64(x[i])
			}
			qt := quantizeQ8(w, 1, in)
			qv := quantizeVecQ8(x)
			got := float64(qdot8(qt.q, qt.d, qv, qt.nblk))
			scale := math.Abs(ref) + 1e-6
			rel := math.Abs(got-ref) / scale
			t.Logf("in=%d trial=%d ref=%.5f q8=%.5f rel=%.2e", in, trial, ref, got, rel)
			if rel > 0.05 {
				t.Errorf("in=%d trial=%d qdot8 rel err %.2e > 0.05 (ref=%.5f got=%.5f)", in, trial, rel, ref, got)
			}
		}
	}
}

func TestQdot8AsmMatchesScalar(t *testing.T) {
	dims := []int{32, 64, 192, 576, 1536}
	for _, in := range dims {
		for trial := 0; trial < 16; trial++ {
			w := mkVec(in, uint64(in*7919+trial*131+1))
			x := mkVec(in, uint64(in*104729+trial*977+3))
			qt := quantizeQ8(w, 1, in)
			qv := quantizeVecQ8(x)
			got := qdot8(qt.q, qt.d, qv, qt.nblk)
			want := qdot8scalar(qt.q, qt.d, qv, qt.nblk)
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("in=%d trial=%d qdot8(asm)=%v != qdot8scalar=%v (NOT bit-identical)", in, trial, got, want)
			}
		}
	}
}

func TestQuantMatchesF32Logits(t *testing.T) {
	m, doc := loadFixture(t)
	m.Quantize()
	for _, p := range doc.Prompts {
		f32 := m.NewSession()
		fl := f32.Prefill(p.Ids)
		q := m.NewSession()
		q.Quant = true
		ql := q.Prefill(p.Ids)
		cs := cosine(ql, fl)
		d, _ := maxAbsDiff(ql, fl)
		am32, amq := argmax(fl), argmax(ql)
		t.Logf("prompt %d quant-vs-f32 logits cos=%.6f max|Δ|=%.3e argmax f32=%d q8=%d match=%v",
			p.Index, cs, d, am32, amq, am32 == amq)
		if cs < 0.993 {
			t.Errorf("prompt %d quant-vs-f32 logit cosine %.6f < 0.993", p.Index, cs)
		}
		if am32 != amq {
			t.Errorf("prompt %d quant argmax %d != f32 argmax %d", p.Index, amq, am32)
		}
	}
}

func TestQ8PrefillAppliesAttentionSoftcap(t *testing.T) {
	cfg := llamaArchConfig()
	cfg.NumLayers = 1
	cfg.AttnSoftcap = 0.2
	cfg.QueryPreAttnScalar = 1
	prompt := []int{3, 17, 5, 23, 41, 2, 19, 11}

	oldMode := qgemmMode
	qgemmMode = qgemmModeLegacy
	defer func() { qgemmMode = oldMode }()

	capped := NewSynthetic(cfg)
	capped.Quantize()
	ref := capped.NewSession()
	ref.Quant = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headQ(refHidden)

	gotSession := capped.NewSession()
	gotSession.Quant = true
	got := gotSession.Prefill(prompt)
	if d, _ := maxAbsDiff(got, want); d != 0 {
		t.Fatalf("soft-capped Q8 batched prefill != per-token decode: max abs diff %.3e", d)
	}

	uncappedCfg := cfg
	uncappedCfg.AttnSoftcap = 0
	uncapped := NewSynthetic(uncappedCfg)
	uncapped.Quantize()
	uncappedSession := uncapped.NewSession()
	uncappedSession.Quant = true
	withoutCap := uncappedSession.Prefill(prompt)
	if d, _ := maxAbsDiff(got, withoutCap); d < 1e-4 {
		t.Fatalf("soft-capped Q8 prefill was vacuous: capped vs uncapped max abs diff %.3e", d)
	}
}

func TestQ8PrefillFallsBackForDispatchedAxes(t *testing.T) {
	tests := []struct {
		name string
		edit func(*Config)
	}{
		{
			name: "alibi dense mlp",
			edit: func(cfg *Config) {
				cfg.Alibi = true
				cfg.DenseMLP = true
				cfg.ActGeluErf = true
			},
		},
		{
			name: "parallel residual",
			edit: func(cfg *Config) {
				cfg.BlockTopology = ParallelResidual
			},
		},
	}
	prompt := []int{3, 17, 5, 23, 41, 2, 19, 11}
	for _, tt := range tests {
		tt := tt
		t.Run(tt.name, func(t *testing.T) {
			cfg := llamaArchConfig()
			cfg.NumLayers = 1
			tt.edit(&cfg)
			m := NewSynthetic(cfg)
			m.Quantize()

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
			if d, _ := maxAbsDiff(got, want); d != 0 {
				t.Fatalf("Q8 prefill did not use architecture-aware token loop: max abs diff %.3e", d)
			}
		})
	}
}

// fak-test:runtime fast est=300ms lane=default
func TestQ8MoEQuantizesRouterExperts(t *testing.T) {
	runQ8MoEParityModes(t, func(t *testing.T, exact bool) {
		cfg := moeCfgForTest()
		cfg.NumLayers = 1
		m := NewSyntheticMoE(cfg)
		m.Quantize()

		for _, name := range []string{
			routerName(0),
			expertName(0, 0, "gate_proj.weight"),
			expertName(0, 0, "up_proj.weight"),
			expertName(0, 0, "down_proj.weight"),
			m.headName(),
		} {
			if m.q8w[name] == nil {
				t.Fatalf("Quantize did not build Q8 tensor %s", name)
			}
		}

		prompt := []int{3, 17, 5, 23, 41, 2, 19, 11}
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
		assertQ8MoELogitsParity(t, want, got, exact)
		assertQ8MoECachesParity(t, cfg, ref, gotSession, exact)

		for _, id := range []int{29, 7} {
			assertQ8MoELogitsParity(t, ref.Step(id), gotSession.Step(id), exact)
			assertQ8MoECachesParity(t, cfg, ref, gotSession, exact)
		}
	})
}

func TestQuantTeacherForcedAgreement(t *testing.T) {
	m, doc := loadFixture(t)
	m.Quantize()
	totalAgree, totalSteps := 0, 0
	for _, p := range doc.Prompts {
		want := p.GreedyIds
		s := m.NewSession()
		s.Quant = true
		logits := s.Prefill(p.Ids)
		agree := 0
		for i := 0; i < len(want); i++ {
			if argmax(logits) == want[i] {
				agree++
			}
			logits = s.Step(want[i]) // teacher-force HF's token
		}
		totalAgree += agree
		totalSteps += len(want)
		t.Logf("prompt %d teacher-forced top-1 agreement %d/%d (%.0f%%)",
			p.Index, agree, len(want), 100*float64(agree)/float64(len(want)))
	}
	rate := float64(totalAgree) / float64(totalSteps)
	t.Logf("OVERALL Q8 teacher-forced top-1 agreement with HF: %d/%d = %.1f%%", totalAgree, totalSteps, 100*rate)
	if rate < 0.85 {
		t.Errorf("Q8 teacher-forced agreement %.1f%% < 85%% — quantization not tracking the reference", 100*rate)
	}
}

func TestQ8FastDecodeCarriesBidirectionalHiddenHook(t *testing.T) {
	cfg := llamaArchConfig()
	cfg.NumLayers = 2
	m := NewSynthetic(cfg)
	m.Quantize()
	if !q8FastDecodeSessionOK(&Session{}, cfg) {
		t.Fatal("fixture must run the optimized resident-Q8 loop")
	}

	const pos = 0
	baseline := m.NewSession()
	baseline.Quant = true
	base := baseline.tokenHiddenQ(3, pos)

	dir := make([]float32, cfg.HiddenSize)
	dir[0] = 1
	tapped := m.NewSession()
	tapped.Quant = true
	tapped.tap = &hiddenTap{
		dir:   t.TempDir(),
		pos:   pos,
		steer: DirectionSteer{Layer: 0, Position: pos, Alpha: 1, Direction: dir},
	}
	got := tapped.tokenHiddenQ(3, pos)
	if tapped.tap.err != nil {
		t.Fatalf("tap write: %v", tapped.tap.err)
	}
	for l := 0; l < cfg.NumLayers; l++ {
		v := readTapF32(t, filepath.Join(tapped.tap.dir, fmt.Sprintf("layer_%02d.f32", l)))
		if len(v) != cfg.HiddenSize {
			t.Fatalf("layer %d dump width=%d want=%d", l, len(v), cfg.HiddenSize)
		}
	}
	if reflect.DeepEqual(got, base) {
		t.Fatal("armed optimized-Q8 steer did not change the forward")
	}
}
