// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"math"
	"reflect"
	"slices"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func newTestDFly2Fixture(t *testing.T) (*model.DFly2Config, *model.DFly2Reference) {
	t.Helper()
	topK := 2
	kvLayers := &model.DFly2LayerInts{
		IsList: true,
		List:   []*int{intPtr(2), intPtr(4)},
	}
	idxLayers := &model.DFly2LayerInts{
		IsList: true,
		List:   []*int{intPtr(2), intPtr(4)},
	}
	cfg := &model.DFly2Config{
		ModelType:             "dfly2",
		ModelArch:             "dflash",
		LayerArch:             "dflash",
		AttentionType:         "mla",
		HiddenSize:            4,
		IntermediateSize:      4,
		NumHiddenLayers:       2,
		NumAttentionHeads:     2,
		NumKeyValueHeads:      1,
		HeadDim:               2,
		VocabSize:             6,
		RMSNormEps:            1e-5,
		MaxPositionEmbeddings: 64,
		NumTargetLayers:       2,
		TargetHiddenSize:      4,
		TargetNumHiddenLayers: 6,
		TargetLayerIDs:        []int{1, 3},
		MaskTokenID:           5,
		BlockSize:             3,
		TargetIndexLayer:      idxLayers,
		TargetIndexTopK:       &topK,
		TargetKVLayers:        kvLayers,
		MTPFusion:             "slot0",
	}

	eye4 := []float32{1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1}
	ones4 := []float32{1, 1, 1, 1}
	layerW := model.DFly2LayerWeights{
		InputNorm:    ones4,
		QProj:        eye4,
		KProj:        []float32{1, 0, 0, 0, 0, 1, 0, 0},
		OProj:        eye4,
		PostAttnNorm: ones4,
		GateProj:     eye4,
		UpProj:       eye4,
		DownProj:     eye4,
	}
	weights := &model.DFly2Weights{
		EmbedTokens: make([]float32, 6*4),
		LMHead:      make([]float32, 6*4),
		MTPFusion: &model.DFly2MTPFusionWeights{
			Mode:   "slot0",
			ENorm:  ones4,
			HNorm:  ones4,
			EHProj: make([]float32, 4*8),
			Gate:   ones4,
		},
		Layers:         []model.DFly2LayerWeights{layerW, layerW},
		FinalNorm:      ones4,
		ConfidenceHead: &model.DFly2ConfidenceHeadWeights{Weight: ones4, Bias: 0.25},
	}
	for tok := 0; tok < 6; tok++ {
		weights.EmbedTokens[tok*4+(tok%4)] = 0.5
		weights.LMHead[tok*4+(tok%4)] = 1.0
	}

	ref, err := model.NewDFly2Reference(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2Reference: %v", err)
	}
	return cfg, ref
}

func intPtr(v int) *int { return &v }

func newTestDFly2Capture() DFly2TargetCapture {
	return DFly2TargetCapture{
		KVByLayer: map[int]model.DFly2TargetKVView{
			2: {
				Layer:    2,
				SeqLen:   3,
				Width:    2,
				IsLatent: true,
				Latents:  []float32{0.5, 0.2, -0.3, 0.4, 0.1, -0.2},
			},
			4: {
				Layer:    4,
				SeqLen:   3,
				Width:    2,
				IsLatent: true,
				Latents:  []float32{0.2, -0.1, 0.4, 0.3, -0.2, 0.5},
			},
		},
		TopKByLayer: map[int][]int32{
			2: {0, 2},
			4: {1, 2},
		},
		PrevFinalHidden: []float32{0.1, 0.2, 0.3, 0.4},
	}
}

// fak-test:runtime fast est=1s lane=default
func TestDFly2TargetKVAndIndexCaptureWiring(t *testing.T) {
	// Enforce zero standalone draft KV cache fields on the runtime wrapper.
	rtType := reflect.TypeOf(DFly2DrafterRuntime{})
	for i := 0; i < rtType.NumField(); i++ {
		kind := rtType.Field(i).Type.Kind()
		if kind == reflect.Slice || kind == reflect.Array || kind == reflect.Map {
			t.Fatalf("DFly2DrafterRuntime must hold zero standalone draft KV state, found field %s (%s)", rtType.Field(i).Name, kind)
		}
	}

	cfg, ref := newTestDFly2Fixture(t)
	rt, err := NewDFly2DrafterRuntime(cfg, ref, false)
	if err != nil {
		t.Fatalf("NewDFly2DrafterRuntime: %v", err)
	}

	if got := rt.PairedKVLayers(); !slices.Equal(got, []int{2, 4}) {
		t.Fatalf("PairedKVLayers = %v, want [2 4]", got)
	}
	if got := rt.PairedIndexLayers(); !slices.Equal(got, []int{2, 4}) {
		t.Fatalf("PairedIndexLayers = %v, want [2 4]", got)
	}

	cap := newTestDFly2Capture()
	targetCtx, err := rt.BuildTargetContext(3, cap)
	if err != nil {
		t.Fatalf("BuildTargetContext: %v", err)
	}
	if len(targetCtx.TargetKVs) != 2 {
		t.Fatalf("TargetKVs len = %d, want 2", len(targetCtx.TargetKVs))
	}
	if targetCtx.TargetKVs[0].Layer != 2 || targetCtx.TargetKVs[1].Layer != 4 {
		t.Fatalf("paired KV layers = [%d %d], want [2 4]", targetCtx.TargetKVs[0].Layer, targetCtx.TargetKVs[1].Layer)
	}
	if !slices.Equal(targetCtx.TargetTopK[0], []int32{0, 2}) || !slices.Equal(targetCtx.TargetTopK[1], []int32{1, 2}) {
		t.Fatalf("paired TopK = %v, want [[0 2] [1 2]]", targetCtx.TargetTopK)
	}

	// Propose without verify callback to check block size & non-mutation of borrowed KV.
	origL2 := slices.Clone(cap.KVByLayer[2].Latents)
	res, err := rt.Step(context.Background(), false, 1, 3, cap, nil)
	if err != nil {
		t.Fatalf("Step: %v", err)
	}
	if res.Bypassed || res.Fallback {
		t.Fatalf("unexpected bypass=%v fallback=%v (%s)", res.Bypassed, res.Fallback, res.FallbackReason)
	}
	if len(res.DraftTokens) != cfg.EffectiveBlockSize() {
		t.Fatalf("DraftTokens len = %d, want %d", len(res.DraftTokens), cfg.EffectiveBlockSize())
	}
	if !slices.Equal(cap.KVByLayer[2].Latents, origL2) {
		t.Fatalf("borrowed target KV latents mutated during draft proposal")
	}
}

// fak-test:runtime fast est=1s lane=default
func TestDFly2PrefillBypass(t *testing.T) {
	cfg, ref := newTestDFly2Fixture(t)
	rt, err := NewDFly2DrafterRuntime(cfg, ref, false)
	if err != nil {
		t.Fatalf("NewDFly2DrafterRuntime: %v", err)
	}

	verifyCalls := 0
	// Pass an empty capture during prefill: drafter must bypass before touching capture or verify.
	res, err := rt.Step(context.Background(), true, 1, 0, DFly2TargetCapture{}, func(context.Context, []int) ([]int, error) {
		verifyCalls++
		return nil, nil
	})
	if err != nil {
		t.Fatalf("prefill Step error: %v", err)
	}
	if !res.Bypassed || res.Fallback || len(res.DraftTokens) != 0 {
		t.Fatalf("expected clean prefill bypass, got %+v", res)
	}
	if verifyCalls != 0 {
		t.Fatalf("verify called %d times during prefill, want 0", verifyCalls)
	}

	stats := rt.Stats()
	if stats.PrefillBypasses != 1 || stats.Steps != 0 || stats.ProposedTokens != 0 {
		t.Fatalf("unexpected stats after prefill bypass: %+v", stats)
	}
}

// fak-test:runtime fast est=1s lane=default
func TestDFly2ProposalVerifyAcceptanceAndFallback(t *testing.T) {
	cfg, ref := newTestDFly2Fixture(t)
	rt, err := NewDFly2DrafterRuntime(cfg, ref, false)
	if err != nil {
		t.Fatalf("NewDFly2DrafterRuntime: %v", err)
	}
	cap := newTestDFly2Capture()

	// 1. Full accept (3 of 3 draft tokens + bonus token).
	resFull, err := rt.Step(context.Background(), false, 1, 3, cap, func(_ context.Context, draft []int) ([]int, error) {
		return append(slices.Clone(draft), 4), nil
	})
	if err != nil {
		t.Fatalf("full accept Step: %v", err)
	}
	if resFull.AcceptedPrefixLen != 3 || !resFull.HasBonusToken || resFull.BonusToken != 4 {
		t.Fatalf("full accept result = %+v, want accepted=3 bonus=4", resFull)
	}

	// 2. Partial accept (first 1 matches, second mismatches).
	resPartial, err := rt.Step(context.Background(), false, 1, 3, cap, func(_ context.Context, draft []int) ([]int, error) {
		target := slices.Clone(draft)
		target[1] = (target[1] + 1) % cfg.VocabSize
		return target, nil
	})
	if err != nil {
		t.Fatalf("partial accept Step: %v", err)
	}
	if resPartial.AcceptedPrefixLen != 1 || !resPartial.HasBonusToken || resPartial.BonusToken != resPartial.TargetTokens[1] {
		t.Fatalf("partial accept result = %+v, want accepted=1", resPartial)
	}

	// 3. Reject all (first token mismatches).
	resReject, err := rt.Step(context.Background(), false, 1, 3, cap, func(_ context.Context, draft []int) ([]int, error) {
		target := slices.Clone(draft)
		target[0] = (target[0] + 1) % cfg.VocabSize
		return target, nil
	})
	if err != nil {
		t.Fatalf("reject-all Step: %v", err)
	}
	if resReject.AcceptedPrefixLen != 0 || !resReject.HasBonusToken || resReject.BonusToken != resReject.TargetTokens[0] {
		t.Fatalf("reject-all result = %+v, want accepted=0", resReject)
	}

	// Check acceptance stats: 3 steps, 9 proposed, 3+1+0 = 4 accepted.
	stats := rt.Stats()
	if stats.Steps != 3 || stats.ProposedTokens != 9 || stats.AcceptedTokens != 4 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	wantRate := 4.0 / 9.0
	wantTau := 1.0 + 4.0/3.0
	if math.Abs(stats.AcceptanceRate-wantRate) > 1e-9 || math.Abs(stats.Tau-wantTau) > 1e-9 {
		t.Fatalf("rate=%v tau=%v, want rate=%v tau=%v", stats.AcceptanceRate, stats.Tau, wantRate, wantTau)
	}

	// 4. Invalid index fallback (fail closed without calling verify).
	badIdxCap := newTestDFly2Capture()
	badIdxCap.TopKByLayer[4] = []int32{0, 99}
	verifyCalled := false
	resBadIdx, err := rt.Step(context.Background(), false, 1, 3, badIdxCap, func(context.Context, []int) ([]int, error) {
		verifyCalled = true
		return nil, nil
	})
	if err != nil {
		t.Fatalf("invalid index Step returned error: %v", err)
	}
	if !resBadIdx.Fallback || resBadIdx.FallbackReason == "" || verifyCalled {
		t.Fatalf("expected fail-closed fallback on invalid index, got %+v verifyCalled=%v", resBadIdx, verifyCalled)
	}

	// 5. Shape mismatch fallback (missing paired KV layer / mismatched latent length).
	badShapeCap := newTestDFly2Capture()
	kv4 := badShapeCap.KVByLayer[4]
	kv4.Latents = kv4.Latents[:2] // shape mismatch for SeqLen=3, Width=2
	badShapeCap.KVByLayer[4] = kv4
	resBadShape, err := rt.Step(context.Background(), false, 1, 3, badShapeCap, nil)
	if err != nil {
		t.Fatalf("shape mismatch Step returned error: %v", err)
	}
	if !resBadShape.Fallback || resBadShape.FallbackReason == "" {
		t.Fatalf("expected fail-closed fallback on shape mismatch, got %+v", resBadShape)
	}

	finalStats := rt.Stats()
	if finalStats.Fallbacks != 2 || finalStats.Steps != 3 {
		t.Fatalf("unexpected final stats: %+v", finalStats)
	}
}
