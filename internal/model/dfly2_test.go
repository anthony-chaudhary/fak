// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"math"
	"reflect"
	"testing"
)

const testDFly2DSV41ConfigJSON = `{
    "architectures": ["DFly2DraftModel"],
    "model_type": "dfly2",
    "model_arch": "dflash",
    "layer_arch": "dflash",
    "attention_type": "dsv41_mla",
    "hidden_size": 5120,
    "num_hidden_layers": 3,
    "num_attention_heads": 64,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "draft_mlp_type": "moe",
    "num_experts": 128,
    "num_experts_per_tok": 3,
    "num_shared_experts": 1,
    "moe_intermediate_size": 2304,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "vocab_size": 129280,
    "rms_norm_eps": 1e-20,
    "max_position_embeddings": 1048576,
    "rope_theta": 160000.0,
    "rope_factor": 16.0,
    "original_seq_len": 65536,
    "num_target_layers": 4,
    "target_hidden_size": 5120,
    "target_num_hidden_layers": 40,
    "target_layer_ids": [19, 27, 31, 35],
    "mask_token_id": 128799,
    "context_local_window": 128,
    "target_index_layer": [28, 32, 36],
    "target_index_topk": 512,
    "target_kv_layers": [28, 32, 36],
    "mtp_fusion": "slot0",
    "enable_hidden_correction": true,
    "attentive_correction": true,
    "enable_confidence_head": true,
    "confidence_on_prenorm_hidden": true,
    "tie_word_embeddings": false
}`

const testDFly2GLM53ConfigJSON = `{
    "architectures": ["DFly2DraftModel"],
    "model_type": "dfly2",
    "model_arch": "dflash",
    "layer_arch": "dflash",
    "attention_type": "glm53_mla",
    "vocab_size": 154880,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_hidden_layers": 5,
    "num_attention_heads": 64,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "v_head_dim": 256,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 1048576,
    "tie_word_embeddings": false,
    "num_target_layers": 5,
    "target_hidden_size": 4096,
    "target_num_hidden_layers": 45,
    "target_layer_ids": [26, 30, 34, 38, 42],
    "mask_token_id": 154821,
    "context_local_window": null,
    "target_index_layer": [27, 31, 35, 39, 43],
    "target_index_topk": 2048,
    "target_kv_layers": [27, 31, 35, 39, 43],
    "mtp_fusion": "slot0",
    "enable_hidden_correction": true,
    "enable_confidence_head": true
}`

const testDFly2Hy4FlashConfigJSON = `{
    "architectures": ["DFly2DraftModel"],
    "model_type": "dfly2",
    "model_arch": "dflash",
    "layer_arch": "dflash",
    "vocab_size": 120832,
    "hidden_size": 3072,
    "intermediate_size": 9216,
    "num_hidden_layers": 5,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "hidden_act": "silu",
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-05,
    "tie_word_embeddings": false,
    "num_target_layers": 5,
    "target_hidden_size": 3072,
    "target_num_hidden_layers": 42,
    "target_layer_ids": [24, 28, 32, 36, 40],
    "mask_token_id": 120009,
    "context_local_window": null,
    "target_index_layer": [25, 29, 33, 37, 41],
    "target_index_topk": 2048,
    "target_kv_layers": [25, 29, 33, 37, 41],
    "mtp_fusion": "slot0",
    "dsa_backend": "tilelang",
    "enable_hidden_correction": true,
    "enable_confidence_head": true,
    "attention_type": "mla",
    "gated_mla": true,
    "learnable_sink": true,
    "q_lora_rank": 1024,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "qk_head_dim": 256,
    "v_head_dim": 256,
    "rope_parameters": {
        "rope_theta": 10000000,
        "rope_type": "default",
        "mrope_section": [12, 10, 10],
        "mrope_interleaved": true
    }
}`

func TestDFly2ConfigParsing(t *testing.T) {
	cases := []struct {
		name      string
		raw       string
		wantLayer int
		wantKV    int
		wantIdx   int
		wantTopK  int
		wantTheta float64
		wantWin   bool
		wantWinV  int
	}{
		{
			name:      "DS-V4.1-Flash",
			raw:       testDFly2DSV41ConfigJSON,
			wantLayer: 3,
			wantKV:    28,
			wantIdx:   28,
			wantTopK:  512,
			wantTheta: 160000.0,
			wantWin:   true,
			wantWinV:  128,
		},
		{
			name:      "GLM-5.3-Flash",
			raw:       testDFly2GLM53ConfigJSON,
			wantLayer: 5,
			wantKV:    27,
			wantIdx:   27,
			wantTopK:  2048,
			wantTheta: 10000.0,
		},
		{
			name:      "Hy4-flash",
			raw:       testDFly2Hy4FlashConfigJSON,
			wantLayer: 5,
			wantKV:    25,
			wantIdx:   25,
			wantTopK:  2048,
			wantTheta: 10000000.0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := ParseDFly2Config([]byte(tc.raw))
			if err != nil {
				t.Fatalf("ParseDFly2Config failed: %v", err)
			}
			if cfg.NumHiddenLayers != tc.wantLayer {
				t.Fatalf("NumHiddenLayers=%d, want %d", cfg.NumHiddenLayers, tc.wantLayer)
			}
			if !cfg.UsesKVShare() || !cfg.UsesIndexShare() {
				t.Fatalf("expected KVShare=true and IndexShare=true")
			}
			if got, ok := cfg.TargetKVLayerFor(0); !ok || got != tc.wantKV {
				t.Fatalf("TargetKVLayerFor(0)=(%d,%v), want (%d,true)", got, ok, tc.wantKV)
			}
			if got, ok := cfg.TargetIndexLayerFor(0); !ok || got != tc.wantIdx {
				t.Fatalf("TargetIndexLayerFor(0)=(%d,%v), want (%d,true)", got, ok, tc.wantIdx)
			}
			if cfg.TargetIndexTopK == nil || *cfg.TargetIndexTopK != tc.wantTopK {
				t.Fatalf("TargetIndexTopK=%v, want %d", cfg.TargetIndexTopK, tc.wantTopK)
			}
			if cfg.EffectiveRopeTheta() != tc.wantTheta {
				t.Fatalf("EffectiveRopeTheta=%g, want %g", cfg.EffectiveRopeTheta(), tc.wantTheta)
			}
			if cfg.EffectiveBlockSize() != 16 {
				t.Fatalf("EffectiveBlockSize=%d, want 16", cfg.EffectiveBlockSize())
			}
			win, ok := cfg.ContextWindowFor(0)
			if ok != tc.wantWin || (tc.wantWin && win != tc.wantWinV) {
				t.Fatalf("ContextWindowFor(0)=(%d,%v), want (%d,%v)", win, ok, tc.wantWinV, tc.wantWin)
			}
		})
	}

	t.Run("InvalidConfigRefusals", func(t *testing.T) {
		bad := []string{
			`{}`,
			`{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"vocab_size":10,"mask_token_id":10}`,
			`{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"vocab_size":10,"mask_token_id":1,"target_index_layer":[1]}`,
			`{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"vocab_size":10,"mask_token_id":1,"attention_type":"gqa","target_kv_layers":[1],"target_layer_ids":[0],"target_num_hidden_layers":4}`,
		}
		for i, raw := range bad {
			if _, err := ParseDFly2Config([]byte(raw)); err == nil {
				t.Fatalf("case %d: expected validation error, got nil", i)
			}
		}
	})
}

// denseOracleAttention computes brute-force masked softmax attention over
// [context | draft] without sparse index lists, serving as the reference oracle.
func denseOracleAttention(
	q, draftK, draftV []float32,
	targetKV DFly2TargetKVView,
	allowed [][]bool,
	opt DFly2AttentionOptions,
) []float32 {
	out := make([]float32, len(q))
	kvHeads := opt.KVHeads
	if targetKV.IsLatent {
		kvHeads = 1
	}
	group := opt.Heads / kvHeads
	kvStride := kvHeads * opt.HeadDim
	totalKV := targetKV.SeqLen + opt.BlockSize

	getK := func(pos, kh int) []float32 {
		if pos < targetKV.SeqLen {
			if targetKV.IsLatent {
				return targetKV.Latents[pos*opt.HeadDim : (pos+1)*opt.HeadDim]
			}
			return targetKV.Keys[pos*kvStride+kh*opt.HeadDim : pos*kvStride+(kh+1)*opt.HeadDim]
		}
		d := pos - targetKV.SeqLen
		return draftK[d*kvStride+kh*opt.HeadDim : d*kvStride+(kh+1)*opt.HeadDim]
	}
	getV := func(pos, kh int) []float32 {
		if pos < targetKV.SeqLen {
			if targetKV.IsLatent {
				return targetKV.Latents[pos*opt.HeadDim : (pos+1)*opt.HeadDim]
			}
			return targetKV.Values[pos*kvStride+kh*opt.HeadDim : pos*kvStride+(kh+1)*opt.HeadDim]
		}
		d := pos - targetKV.SeqLen
		return draftV[d*kvStride+kh*opt.HeadDim : d*kvStride+(kh+1)*opt.HeadDim]
	}

	for qi := 0; qi < opt.BlockSize; qi++ {
		for h := 0; h < opt.Heads; h++ {
			kh := h / group
			qBase := (qi*opt.Heads + h) * opt.HeadDim
			qVec := q[qBase : qBase+opt.HeadDim]
			scores := make([]float32, totalKV)
			maxScore := float32(math.Inf(-1))
			if opt.Sink != nil {
				maxScore = opt.Sink[h]
			}
			for pos := 0; pos < totalKV; pos++ {
				if !allowed[qi][pos] {
					scores[pos] = float32(math.Inf(-1))
					continue
				}
				kVec := getK(pos, kh)
				var dot float32
				for d := 0; d < opt.HeadDim; d++ {
					dot += float32(qVec[d] * kVec[d])
				}
				scores[pos] = dot * opt.Scale
				if scores[pos] > maxScore {
					maxScore = scores[pos]
				}
			}
			if maxScore == float32(math.Inf(-1)) {
				continue
			}
			var denom float32
			if opt.Sink != nil {
				denom = exp32(opt.Sink[h] - maxScore)
			}
			for pos := 0; pos < totalKV; pos++ {
				if !allowed[qi][pos] {
					scores[pos] = 0
					continue
				}
				scores[pos] = exp32(scores[pos] - maxScore)
				denom += scores[pos]
			}
			for pos := 0; pos < totalKV; pos++ {
				if !allowed[qi][pos] || scores[pos] == 0 {
					continue
				}
				w := scores[pos] / denom
				vVec := getV(pos, kh)
				for d := 0; d < opt.HeadDim; d++ {
					out[qBase+d] += float32(w * vVec[d])
				}
			}
		}
	}
	return out
}

func TestDFly2SparseShareParity(t *testing.T) {
	ctxLen := 8
	anchorPos := 6
	blockSize := 3
	heads := 4
	kvHeads := 2
	headDim := 4
	scale := float32(0.5)

	targetKV := DFly2TargetKVView{
		SeqLen:  ctxLen,
		KVHeads: kvHeads,
		HeadDim: headDim,
		Keys:    make([]float32, ctxLen*kvHeads*headDim),
		Values:  make([]float32, ctxLen*kvHeads*headDim),
	}
	for i := range targetKV.Keys {
		targetKV.Keys[i] = float32((i%7)-3) * 0.125
		targetKV.Values[i] = float32((i%5)-2) * 0.25
	}
	q := make([]float32, blockSize*heads*headDim)
	for i := range q {
		q[i] = float32((i%9)-4) * 0.1
	}
	draftK := make([]float32, blockSize*kvHeads*headDim)
	draftV := make([]float32, blockSize*kvHeads*headDim)
	for i := range draftK {
		draftK[i] = float32((i%6)-2) * 0.15
		draftV[i] = float32((i%4)-1) * 0.2
	}
	// Candidate 4 overlaps local window [4,6); candidate 7 >= anchorPos (excluded); 1 duplicated.
	topK := []int32{1, 4, 1, 7, 2}
	sink := []float32{0.1, -0.2, 0.3, 0.0}

	for _, causal := range []bool{false, true} {
		indices, err := BuildDFly2SparseKVIndices(topK, DFly2IndexShareOptions{
			AnchorPos:   anchorPos,
			CtxLen:      ctxLen,
			BlockSize:   blockSize,
			TopK:        8,
			LocalWindow: 2,
			Causal:      causal,
		})
		if err != nil {
			t.Fatalf("BuildDFly2SparseKVIndices(causal=%v): %v", causal, err)
		}
		got, err := DFly2SharedSparseAttention(q, draftK, draftV, targetKV, indices, DFly2AttentionOptions{
			BlockSize: blockSize,
			Heads:     heads,
			KVHeads:   kvHeads,
			HeadDim:   headDim,
			Scale:     scale,
			Sink:      sink,
		})
		if err != nil {
			t.Fatalf("DFly2SharedSparseAttention(causal=%v): %v", causal, err)
		}

		// Brute-force oracle over exact allowed positions {1, 2, 4, 5} + block positions.
		allowed := make([][]bool, blockSize)
		for qi := 0; qi < blockSize; qi++ {
			row := make([]bool, ctxLen+blockSize)
			for _, c := range []int{1, 2, 4, 5} {
				row[c] = true
			}
			for ki := 0; ki < blockSize; ki++ {
				if !causal || ki <= qi {
					row[ctxLen+ki] = true
				}
			}
			allowed[qi] = row
		}
		want := denseOracleAttention(q, draftK, draftV, targetKV, allowed, DFly2AttentionOptions{
			BlockSize: blockSize,
			Heads:     heads,
			KVHeads:   kvHeads,
			HeadDim:   headDim,
			Scale:     scale,
			Sink:      sink,
		})

		for i := range got {
			if math.Abs(float64(got[i]-want[i])) > 1e-6 {
				t.Fatalf("causal=%v mismatch at %d: got %g, want %g", causal, i, got[i], want[i])
			}
		}
	}
}

func TestDFly2TopKCapAndGuards(t *testing.T) {
	// Top-k cap truncates beyond TopK without error.
	indices, err := BuildDFly2SparseKVIndices([]int32{0, 1, 2, 3, 4}, DFly2IndexShareOptions{
		AnchorPos: 5,
		CtxLen:    6,
		BlockSize: 2,
		TopK:      2,
	})
	if err != nil {
		t.Fatalf("unexpected error with TopK cap: %v", err)
	}
	// Expect 2 context slots (0, 1) + 2 block slots (6, 7).
	if len(indices[0]) != 4 || indices[0][0] != 0 || indices[0][1] != 1 || indices[0][2] != 6 || indices[0][3] != 7 {
		t.Fatalf("unexpected capped indices: %v", indices[0])
	}

	// Out-of-bounds index guard.
	if _, err := BuildDFly2SparseKVIndices([]int32{0, 6}, DFly2IndexShareOptions{
		AnchorPos: 5,
		CtxLen:    6,
		BlockSize: 2,
		TopK:      4,
	}); err == nil {
		t.Fatal("expected out-of-bounds index error, got nil")
	}
	if _, err := BuildDFly2SparseKVIndices([]int32{-2}, DFly2IndexShareOptions{
		AnchorPos: 5,
		CtxLen:    6,
		BlockSize: 2,
		TopK:      4,
	}); err == nil {
		t.Fatal("expected negative (< -1) index error, got nil")
	}

	// Empty index list is valid and attends only to block tokens.
	emptyIdx, err := BuildDFly2SparseKVIndices(nil, DFly2IndexShareOptions{
		AnchorPos: 4,
		CtxLen:    4,
		BlockSize: 2,
		TopK:      4,
	})
	if err != nil {
		t.Fatalf("empty index list failed: %v", err)
	}
	if len(emptyIdx[0]) != 2 || emptyIdx[0][0] != 4 || emptyIdx[0][1] != 5 {
		t.Fatalf("unexpected empty-index rows: %v", emptyIdx)
	}

	// Attention out-of-bounds guard.
	targetKV := DFly2TargetKVView{SeqLen: 2, Width: 2, IsLatent: true, Latents: []float32{1, 0, 0, 1}}
	if _, err := DFly2SharedSparseAttention(
		[]float32{1, 0, 0, 1},
		[]float32{1, 0, 0, 1},
		nil,
		targetKV,
		[][]int32{{0, 4}, {1, 2}},
		DFly2AttentionOptions{BlockSize: 2, Heads: 1, HeadDim: 2, Scale: 1.0},
	); err == nil {
		t.Fatal("expected attention out-of-bounds index error, got nil")
	}
}

func TestDFly2ZeroDraftKVAllocationAndForwardBlock(t *testing.T) {
	// Verify DFly2Reference struct holds zero draft KV cache fields.
	rt := reflect.TypeOf(DFly2Reference{})
	for i := 0; i < rt.NumField(); i++ {
		if rt.Field(i).Type.Kind() == reflect.Slice || rt.Field(i).Type.Kind() == reflect.Array {
			t.Fatalf("DFly2Reference must hold zero persistent draft KV cache fields, found %s", rt.Field(i).Name)
		}
	}

	topK := 2
	kvLayer := 1
	cfg := &DFly2Config{
		ModelType:             "dfly2",
		ModelArch:             "dflash",
		LayerArch:             "dflash",
		AttentionType:         "mla",
		HiddenSize:            4,
		IntermediateSize:      4,
		NumHiddenLayers:       1,
		NumAttentionHeads:     2,
		NumKeyValueHeads:      1,
		HeadDim:               2,
		VocabSize:             6,
		RMSNormEps:            1e-5,
		MaxPositionEmbeddings: 64,
		NumTargetLayers:       1,
		TargetHiddenSize:      4,
		TargetNumHiddenLayers: 4,
		TargetLayerIDs:        []int{0},
		MaskTokenID:           5,
		BlockSize:             2,
		TargetIndexLayer:      &DFly2LayerInts{Single: &kvLayer},
		TargetIndexTopK:       &topK,
		TargetKVLayers:        &DFly2LayerInts{Single: &kvLayer},
		MTPFusion:             "slot0",
	}
	eye4 := []float32{1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1}
	ones4 := []float32{1, 1, 1, 1}
	weights := &DFly2Weights{
		EmbedTokens: make([]float32, 6*4),
		LMHead:      make([]float32, 6*4),
		MTPFusion: &DFly2MTPFusionWeights{
			Mode:   "slot0",
			ENorm:  ones4,
			HNorm:  ones4,
			EHProj: make([]float32, 4*8),
			Gate:   ones4,
		},
		Layers: []DFly2LayerWeights{{
			InputNorm:    ones4,
			QProj:        eye4,
			KProj:        []float32{1, 0, 0, 0, 0, 1, 0, 0},
			OProj:        eye4,
			PostAttnNorm: ones4,
			GateProj:     eye4,
			UpProj:       eye4,
			DownProj:     eye4,
		}},
		FinalNorm:      ones4,
		ConfidenceHead: &DFly2ConfidenceHeadWeights{Weight: ones4, Bias: 0.25},
	}
	for tok := 0; tok < 6; tok++ {
		weights.EmbedTokens[tok*4+(tok%4)] = 0.5
		weights.LMHead[tok*4+(tok%4)] = 1.0
	}

	ref, err := NewDFly2Reference(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2Reference: %v", err)
	}

	targetLatents := []float32{0.5, 0.2, -0.3, 0.4, 0.1, -0.2}
	origLatents := append([]float32(nil), targetLatents...)
	targetCtx := DFly2TargetContext{
		TargetKVs: []DFly2TargetKVView{{
			Layer:    1,
			SeqLen:   3,
			Width:    2,
			IsLatent: true,
			Latents:  targetLatents,
		}},
		TargetTopK:      [][]int32{{0, 2}},
		PrevFinalHidden: []float32{0.1, 0.2, 0.3, 0.4},
	}

	out1, err := ref.ForwardBlock(context.Background(), 2, 3, targetCtx, false)
	if err != nil {
		t.Fatalf("ForwardBlock 1: %v", err)
	}
	out2, err := ref.ForwardBlock(context.Background(), 2, 3, targetCtx, false)
	if err != nil {
		t.Fatalf("ForwardBlock 2: %v", err)
	}

	if len(out1.DraftTokens) != 2 || len(out1.Logits) != 2*6 || len(out1.ConfidenceScores) != 2 {
		t.Fatalf("unexpected output shapes: tokens=%d logits=%d conf=%d", len(out1.DraftTokens), len(out1.Logits), len(out1.ConfidenceScores))
	}
	for i := range out1.Logits {
		if out1.Logits[i] != out2.Logits[i] {
			t.Fatalf("ForwardBlock not stateless/deterministic at %d: %g vs %g", i, out1.Logits[i], out2.Logits[i])
		}
	}
	for i := range targetLatents {
		if targetLatents[i] != origLatents[i] {
			t.Fatalf("target latent mutated at %d: %g vs %g", i, targetLatents[i], origLatents[i])
		}
	}
}
