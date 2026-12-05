package model

import (
	"errors"
	"math"
	"testing"
)

func v41FullStepModel(t *testing.T) *Model {
	t.Helper()
	m := v41RawFullFlattenedMHC(t)
	m.Cfg.Window = []int{-1}
	return m
}

func v41FullStepPatchedNorms(t *testing.T) *Model {
	t.Helper()
	m := v41RawFullFlattenedMHC(t)
	m.Cfg.Window = []int{-1}
	cfg := m.Cfg
	qGain := make([]float32, cfg.QLoraRank)
	for i := range qGain {
		qGain[i] = float32(0.5 + float64(i)/float64(cfg.QLoraRank))
	}
	kvGain := make([]float32, v41KVLoraRank)
	for i := range kvGain {
		kvGain[i] = float32(0.5 + float64(i)/float64(v41KVLoraRank))
	}
	v41WriteTensorF32(t, m, layerName(0, "attn.wq_a_norm.weight"), qGain)
	v41WriteTensorF32(t, m, layerName(0, "attn.kv_norm.weight"), kvGain)
	if v41AllOnes(qGain) || v41AllOnes(kvGain) {
		t.Fatal("patched latent-norm gains are unit; the non-vacuity assertion would be meaningless")
	}
	return m
}

func v41FullStepSeed(t *testing.T, m *Model, l int, prefix []int) *V41AttentionState {
	t.Helper()
	cfg := m.Cfg
	H, hd := cfg.HiddenSize, cfg.HeadDim
	eps := float32(cfg.RMSNormEps)
	if full, err := v41ForwardGeometry(cfg); err != nil || !full {
		t.Fatalf("v41FullStepSeed requires full geometry, got (%v,%v)", full, err)
	}
	state, err := NewV41AttentionState(hd, 8)
	if err != nil {
		t.Fatal(err)
	}
	if len(prefix) == 0 {
		return state
	}

	embed := m.tensor("model.embed_tokens.weight")
	x := make([][]float32, len(prefix))
	for t, id := range prefix {
		x[t] = append([]float32(nil), embed[id*H:(id+1)*H]...)
		scaleEmbedInPlace(x[t], cfg)
	}
	if l != 0 {
		t.Fatal("full first-layer seed requires layer zero; later layers need carried graph execution")
	}
	kvNorm := m.tensor(layerName(l, "attn.kv_norm.weight"))
	rows := make([][]float32, len(prefix))
	for pos := range prefix {
		collapsed := v41LatentNormOracleBF16(x[pos])
		collapsed = v41AttentionInputNormOracle(collapsed, m.tensor(layerName(l, "attn_norm.weight")), eps)
		kvFull, err := m.v41ProjMatRows(l, "attn.wkv.weight", collapsed, v41KVLoraRank, H)
		if err != nil {
			t.Fatal(err)
		}
		kv := v41AttentionInputNormOracle(kvFull[:hd], kvNorm, eps)
		cos, sin := v41RopeTableForLayer(cfg, l, pos)
		applyRopeTailInterleaved(kv, cos, sin, cfg.QKRopeHeadDim)
		rows[pos] = v41LatentNormOracleBF16(kv)
	}
	if err := state.seedTemporal(rows, 0, cfg.windowForLayer(l)); err != nil {
		t.Fatal(err)
	}
	return state
}

func v41RunFullStep(t *testing.T, m *Model, prefix []int, next int) []float32 {
	t.Helper()
	full, err := v41ForwardGeometry(m.Cfg)
	if err != nil {
		t.Fatal(err)
	}
	state := v41FullStepSeed(t, m, 0, prefix)
	x, streams := v41LayerStepInputs(t, m, next, full)
	scratch := &v41ProjScratch{mhcCarry: newV41MHCCarry(1)}
	if err := m.v41LayerStep(0, x, streams, len(prefix), state, scratch); err != nil {
		t.Fatalf("prefix %d: full-geometry v41LayerStep: %v", len(prefix), err)
	}
	if got := state.nextWindowPos; got != len(prefix)+1 {
		t.Fatalf("prefix %d: step advanced window position to %d, want %d", len(prefix), got, len(prefix)+1)
	}
	return v41GraphOracleCollapse(streams, scratch.mhcCarry.pre[0])
}

func assertV41RowsClose(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: row width %d, want %d", what, len(got), len(want))
	}
	for i := range want {
		delta := math.Abs(float64(got[i] - want[i]))
		if delta > tol || math.IsNaN(float64(got[i])) {
			t.Fatalf("%s: row[%d] = %g, want %g (delta %g, tol %.0e)", what, i, got[i], want[i], delta, tol)
		}
	}
}

func TestV41LayerStepFullGeometry(t *testing.T) {
	const tol = 1e-6

	t.Run("full geometry is selected with the flattened mHC transpose", func(t *testing.T) {
		m := v41FullStepModel(t)
		if full, err := v41ForwardGeometry(m.Cfg); err != nil || !full {
			t.Fatalf("fixture geometry = (%v,%v), want (true,nil)", full, err)
		}
		flat, transposed, ok := m.v41MHCWeightLayout(0)
		if !ok || !flat || !transposed {
			t.Fatalf("mHC layout = (flat=%v, transposed=%v, ok=%v), want the stored [4H,24] transpose that selects v41MHCProjectFull",
				flat, transposed, ok)
		}
		for _, leaf := range []string{"attn.wq_a_norm.weight", "attn.kv_norm.weight"} {
			if !m.has(layerName(0, leaf)) {
				t.Fatalf("full fixture is missing %s", layerName(0, leaf))
			}
		}
	})

	t.Run("step matches forwardV41 at empty and short prefixes and the retained-ring boundary", func(t *testing.T) {
		m := v41FullStepModel(t)
		cfg := m.Cfg
		for _, prefixLen := range []int{0, 1, 7, v41WindowSize - 1, v41WindowSize} {
			prefix := make([]int, prefixLen)
			for i := range prefix {
				prefix[i] = (i*7 + 3) % cfg.VocabSize
			}
			next := (prefixLen*7 + 3) % cfg.VocabSize
			ids := append(append([]int(nil), prefix...), next)

			want, err := m.forwardV41(ids, nil)
			if err != nil {
				t.Fatalf("prefix %d: full forward: %v", prefixLen, err)
			}
			wantX := lastHiddenRow(want)

			got := v41RunFullStep(t, m, prefix, next)
			assertV41RowsClose(t, "prefix "+itoa(prefixLen), got, wantX, tol)
		}
	})

	t.Run("past the retained ring the full step fails closed without mutating state", func(t *testing.T) {
		m := v41FullStepModel(t)
		cfg := m.Cfg
		const prefixLen = v41WindowSize + 1
		prefix := make([]int, prefixLen)
		for i := range prefix {
			prefix[i] = (i*7 + 3) % cfg.VocabSize
		}
		next := (prefixLen*7 + 3) % cfg.VocabSize
		full, err := v41ForwardGeometry(cfg)
		if err != nil {
			t.Fatal(err)
		}
		state := v41FullStepSeed(t, m, 0, prefix)
		if got := state.retainedWindowRows; got != v41WindowSize {
			t.Fatalf("precision: retained rows = %d, want the %d-row ring", got, v41WindowSize)
		}
		beforePos := state.nextWindowPos
		x, streams := v41LayerStepInputs(t, m, next, full)
		err = m.v41LayerStep(0, x, streams, prefixLen, state, &v41ProjScratch{mhcCarry: newV41MHCCarry(1)})
		if err == nil || !errors.Is(err, ErrV41ForwardStage) {
			t.Fatalf("global full step at prefix %d error = %v, want errors.Is(ErrV41ForwardStage)", prefixLen, err)
		}
		if state.nextWindowPos != beforePos {
			t.Fatalf("refused full step mutated position to %d, want %d", state.nextWindowPos, beforePos)
		}
	})

	t.Run("q and kv latent norms are read by the step", func(t *testing.T) {
		base := v41FullStepModel(t)
		patched := v41FullStepPatchedNorms(t)
		prefix := []int{1, 3, 5}
		next := 7
		baseRow := v41RunFullStep(t, base, prefix, next)
		patchedRow := v41RunFullStep(t, patched, prefix, next)
		if v41RowsAgree(baseRow, patchedRow, tol) {
			t.Fatal("step row is identical with unit and non-unit latent-norm gains; the norm path is not read by v41LayerStep")
		}
		ids := append(append([]int(nil), prefix...), next)
		want, err := patched.forwardV41(ids, nil)
		if err != nil {
			t.Fatalf("patched full forward: %v", err)
		}
		assertV41RowsClose(t, "patched-norm parity", patchedRow, lastHiddenRow(want), tol)
	})

	t.Run("flattened mHC projection is load-bearing", func(t *testing.T) {
		m := v41FullStepModel(t)
		prefix := []int{1, 3, 5}
		next := 7
		baseRow := v41RunFullStep(t, m, prefix, next)

		mixName := layerName(0, "mhc.mixes.weight")
		w := append([]float32(nil), m.tensor(mixName)...)
		for i := 0; i < len(w); i += 97 {
			w[i] += 0.5
		}
		v41WriteTensorF32(t, m, mixName, w)

		pertRow := v41RunFullStep(t, m, prefix, next)
		if v41RowsAgree(baseRow, pertRow, tol) {
			t.Fatal("perturbing the flattened mHC weight did not move the step row; v41MHCProjectFull is not load-bearing")
		}
		ids := append(append([]int(nil), prefix...), next)
		want, err := m.forwardV41(ids, nil)
		if err != nil {
			t.Fatalf("perturbed-mHC full forward: %v", err)
		}
		assertV41RowsClose(t, "perturbed-mHC parity", pertRow, lastHiddenRow(want), tol)
	})
}

func v41RowsAgree(a, b []float32, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(float64(a[i]-b[i])) > tol {
			return false
		}
	}
	return true
}
