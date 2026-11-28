// SPDX-License-Identifier: Apache-2.0
// End-to-end DFly2 forward tests for DS-V4.1-Flash, GLM-5.3-Flash, and Hy4-flash.

package model

import (
	"context"
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func fillDeterministic(n int, scale float32, mod int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32((i%mod)-(mod/2)) * scale
	}
	return out
}

func onesF32(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1
	}
	return out
}

func TestDFly2E2EDSV41Flash(t *testing.T) {
	const (
		vocab      = 32
		hidden     = 8
		inter      = 16
		heads      = 2
		dsvHeadDim = 6 // 4 nope + 2 rope
		ropeDim    = 2
		qRank      = 4
		oGroups    = 2
		oRank      = 4
		blockSize  = 4
		ctxLen     = 12
		topK       = 4
		idxHeads   = 2
		idxDim     = 4
		hcMult     = 4
	)

	// 1. Run target lightning indexer -> top-k selection.
	idxQ := fillDeterministic(blockSize*idxHeads*idxDim, 0.1, 5)
	idxK := fillDeterministic(ctxLen*idxDim, 0.1, 7)
	idxW := onesF32(blockSize * idxHeads)
	keyStarts := make([]int32, blockSize)
	keyEnds := make([]int32, blockSize)
	for q := 0; q < blockSize; q++ {
		keyStarts[q] = 0
		keyEnds[q] = int32(ctxLen - 1)
	}
	logitsIdx, err := compute.DFly2LightningIndexerLogits(idxQ, idxK, idxW, keyStarts, keyEnds, compute.DFly2LightningIndexerConfig{
		QueryLen: blockSize,
		KeyLen:   ctxLen,
		Heads:    idxHeads,
		IndexDim: idxDim,
	})
	if err != nil {
		t.Fatalf("DFly2LightningIndexerLogits failed: %v", err)
	}
	topKFlat, err := compute.DFly2TopKFromIndexerLogits(logitsIdx, ctxLen, topK)
	if err != nil {
		t.Fatalf("DFly2TopKFromIndexerLogits failed: %v", err)
	}
	// Use anchor row's top-k indices for Index Share.
	anchorTopK := topKFlat[:topK]

	// 2. Configure DS-V4.1-Flash with dsv41_mla, mHC, and AttentiveCorrection.
	kvLayer := 1
	idxLayer := 1
	topKVal := topK
	cfg := &DFly2Config{
		ModelType:             "dfly2",
		AttentionType:         "dsv41_mla",
		HiddenSize:            hidden,
		IntermediateSize:      inter,
		NumHiddenLayers:       1,
		NumAttentionHeads:     heads,
		HeadDim:               dsvHeadDim,
		QLoraRank:             qRank,
		KVLoraRank:            dsvHeadDim - ropeDim,
		QKNopeHeadDim:         dsvHeadDim - ropeDim,
		QKRopeHeadDim:         ropeDim,
		VHeadDim:              dsvHeadDim - ropeDim,
		OGroups:               oGroups,
		OLoraRank:             oRank,
		VocabSize:             vocab,
		RMSNormEps:            1e-6,
		MaxPositionEmbeddings: 128,
		NumTargetLayers:       1,
		TargetHiddenSize:      hidden,
		TargetNumHiddenLayers: 4,
		TargetLayerIDs:        []int{0},
		MaskTokenID:           vocab - 1,
		BlockSize:             blockSize,
		TargetKVLayers:        &DFly2LayerInts{Single: &kvLayer},
		TargetIndexLayer:      &DFly2LayerInts{Single: &idxLayer},
		TargetIndexTopK:       &topKVal,
		HCMult:                hcMult,
		HCSinkhornIters:       10,
		HCEps:                 1e-6,
		AttentiveCorrection:   true,
		EnableConfidenceHead:  true,
	}

	groupIn := (heads * dsvHeadDim) / oGroups
	mixDim := (2 + hcMult) * hcMult
	mhcWeights := func() *DFly2MHCWeights {
		return &DFly2MHCWeights{
			HCMult:        hcMult,
			SinkhornIters: 10,
			HCEps:         1e-6,
			NormEps:       1e-6,
			Fn:            fillDeterministic(mixDim*hcMult*hidden, 0.02, 5),
			Scale:         []float32{0.1, 0.1, 0.1},
			Base:          make([]float32, mixDim),
		}
	}

	acWeights := makeTestAttentiveCorrectionWeights(hidden, heads, qRank, dsvHeadDim-ropeDim, dsvHeadDim-ropeDim, ropeDim, dsvHeadDim-ropeDim, true, true)
	for i := range acWeights.OProj {
		acWeights.OProj[i] = 0.05
	}
	for i := range acWeights.BlockGateBias {
		acWeights.BlockGateBias[i] = 0.5
	}

	weights := &DFly2Weights{
		EmbedTokens: fillDeterministic(vocab*hidden, 0.05, 9),
		LMHead:      fillDeterministic(vocab*hidden, 0.05, 11),
		FinalNorm:   onesF32(hidden),
		Layers: []DFly2LayerWeights{
			{
				InputNorm:    onesF32(hidden),
				PostAttnNorm: onesF32(hidden),
				GateProj:     fillDeterministic(inter*hidden, 0.05, 7),
				UpProj:       fillDeterministic(inter*hidden, 0.05, 5),
				DownProj:     fillDeterministic(hidden*inter, 0.05, 7),
				DSV41: &DFly2DSV41AttentionWeights{
					WqA:      fillDeterministic(qRank*hidden, 0.05, 5),
					QNorm:    onesF32(qRank),
					WqB:      fillDeterministic(heads*dsvHeadDim*qRank, 0.05, 7),
					Wkv:      fillDeterministic(dsvHeadDim*hidden, 0.05, 5),
					KVNorm:   onesF32(dsvHeadDim),
					AttnSink: make([]float32, heads),
					WoA:      fillDeterministic(oGroups*oRank*groupIn, 0.05, 5),
					WoB:      fillDeterministic(hidden*oGroups*oRank, 0.05, 7),
				},
				MHCAttn: mhcWeights(),
				MHCMLP:  mhcWeights(),
			},
		},
		AttentiveCorrection: acWeights,
		ConfidenceHead: &DFly2ConfidenceHeadWeights{
			Weight: fillDeterministic(hidden, 0.1, 5),
			Bias:   0.2,
		},
	}

	ref, err := NewDFly2Reference(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2Reference failed: %v", err)
	}

	targetCtx := DFly2TargetContext{
		TargetKVs: []DFly2TargetKVView{
			{
				Layer:    0,
				SeqLen:   ctxLen,
				Width:    dsvHeadDim,
				IsLatent: true,
				Latents:  fillDeterministic(ctxLen*dsvHeadDim, 0.05, 9),
			},
		},
		TargetTopK:   [][]int32{anchorTopK},
		PrevTokenIDs: []int{1, 2, 3, 4},
	}

	out, err := ref.ForwardBlock(context.Background(), 2, ctxLen-1, targetCtx, true)
	if err != nil {
		t.Fatalf("ForwardBlock DS-V4.1-Flash failed: %v", err)
	}
	if len(out.HiddenStates) != blockSize*hidden || len(out.Logits) != blockSize*vocab {
		t.Fatalf("unexpected output shapes hidden=%d logits=%d", len(out.HiddenStates), len(out.Logits))
	}
	if len(out.ConfidenceScores) != blockSize {
		t.Fatalf("confidence scores len = %d, want %d", len(out.ConfidenceScores), blockSize)
	}
	for s, tok := range out.DraftTokens {
		if tok < 0 || tok >= vocab {
			t.Fatalf("slot %d draft token %d out of range", s, tok)
		}
	}
	for i, v := range out.HiddenStates {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite hidden state at %d: %g", i, v)
		}
	}
}

func TestDFly2E2EGLM53Flash(t *testing.T) {
	const (
		vocab     = 24
		hidden    = 8
		inter     = 16
		heads     = 2
		qRank     = 4
		kvRank    = 4
		qkNopeDim = 4
		vHeadDim  = 4
		blockSize = 4
		ctxLen    = 8
		topK      = 4
	)

	kvLayer := 1
	idxLayer := 1
	topKVal := topK
	cfg := &DFly2Config{
		ModelType:             "dfly2",
		AttentionType:         "glm53_mla",
		HiddenSize:            hidden,
		IntermediateSize:      inter,
		NumHiddenLayers:       1,
		NumAttentionHeads:     heads,
		QLoraRank:             qRank,
		KVLoraRank:            kvRank,
		QKNopeHeadDim:         qkNopeDim,
		VHeadDim:              vHeadDim,
		VocabSize:             vocab,
		RMSNormEps:            1e-6,
		MaxPositionEmbeddings: 64,
		NumTargetLayers:       1,
		TargetHiddenSize:      hidden,
		TargetNumHiddenLayers: 4,
		TargetLayerIDs:        []int{0},
		MaskTokenID:           vocab - 1,
		BlockSize:             blockSize,
		TargetKVLayers:        &DFly2LayerInts{Single: &kvLayer},
		TargetIndexLayer:      &DFly2LayerInts{Single: &idxLayer},
		TargetIndexTopK:       &topKVal,
	}

	weights := &DFly2Weights{
		EmbedTokens: fillDeterministic(vocab*hidden, 0.05, 7),
		LMHead:      fillDeterministic(vocab*hidden, 0.05, 9),
		FinalNorm:   onesF32(hidden),
		MTPFusion: &DFly2MTPFusionWeights{
			Mode:   "slot0",
			ENorm:  onesF32(hidden),
			HNorm:  onesF32(hidden),
			EHProj: fillDeterministic(hidden*2*hidden, 0.04, 5),
			Gate:   onesF32(hidden),
		},
		Layers: []DFly2LayerWeights{
			{
				InputNorm:    onesF32(hidden),
				PostAttnNorm: onesF32(hidden),
				GateProj:     fillDeterministic(inter*hidden, 0.05, 5),
				UpProj:       fillDeterministic(inter*hidden, 0.05, 7),
				DownProj:     fillDeterministic(hidden*inter, 0.05, 5),
				GLM53: &DFly2GLM53AttentionWeights{
					QAProj:         fillDeterministic(qRank*hidden, 0.05, 5),
					QALayerNorm:    onesF32(qRank),
					QBProj:         fillDeterministic(heads*qkNopeDim*qRank, 0.05, 5),
					KVAProjWithMQA: fillDeterministic(kvRank*hidden, 0.05, 7),
					KVALayerNorm:   onesF32(kvRank),
					KVBProj:        fillDeterministic(heads*(qkNopeDim+vHeadDim)*kvRank, 0.05, 5),
					OProj:          fillDeterministic(hidden*heads*vHeadDim, 0.05, 7),
				},
			},
		},
	}

	ref, err := NewDFly2Reference(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2Reference GLM-5.3-Flash failed: %v", err)
	}

	out, err := ref.ForwardBlock(context.Background(), 3, ctxLen-1, DFly2TargetContext{
		TargetKVs: []DFly2TargetKVView{
			{
				Layer:    0,
				SeqLen:   ctxLen,
				Width:    kvRank,
				IsLatent: true,
				Latents:  fillDeterministic(ctxLen*kvRank, 0.05, 7),
			},
		},
		TargetTopK:      [][]int32{{0, 2, 4, 6}},
		PrevFinalHidden: fillDeterministic(hidden, 0.05, 5),
	}, false)
	if err != nil {
		t.Fatalf("ForwardBlock GLM-5.3-Flash failed: %v", err)
	}
	for s, tok := range out.DraftTokens {
		if tok < 0 || tok >= vocab {
			t.Fatalf("slot %d draft token %d out of range", s, tok)
		}
	}
}

func TestDFly2E2EHy4Flash(t *testing.T) {
	const (
		vocab     = 24
		hidden    = 8
		inter     = 16
		heads     = 2
		qRank     = 4
		kvRank    = 4
		qkNopeDim = 2
		qkRopeDim = 2
		vHeadDim  = 2
		blockSize = 4
		ctxLen    = 8
		topK      = 4
	)

	kvLayer := 1
	idxLayer := 1
	topKVal := topK
	cfg := &DFly2Config{
		ModelType:              "dfly2",
		AttentionType:          "mla",
		HiddenSize:             hidden,
		IntermediateSize:       inter,
		NumHiddenLayers:        1,
		NumAttentionHeads:      heads,
		QLoraRank:              qRank,
		KVLoraRank:             kvRank,
		QKNopeHeadDim:          qkNopeDim,
		QKRopeHeadDim:          qkRopeDim,
		VHeadDim:               vHeadDim,
		GatedMLA:               true,
		GatingType:             "headwise",
		LearnableSink:          true,
		AttnPostProjNorm:       true,
		VocabSize:              vocab,
		RMSNormEps:             1e-6,
		MaxPositionEmbeddings:  64,
		NumTargetLayers:        1,
		TargetHiddenSize:       hidden,
		TargetNumHiddenLayers:  4,
		TargetLayerIDs:         []int{0},
		MaskTokenID:            vocab - 1,
		BlockSize:              blockSize,
		TargetKVLayers:         &DFly2LayerInts{Single: &kvLayer},
		TargetIndexLayer:       &DFly2LayerInts{Single: &idxLayer},
		TargetIndexTopK:        &topKVal,
		EnableHiddenCorrection: true,
		AttentiveCorrection:    true,
	}

	acWeights := makeTestAttentiveCorrectionWeights(hidden, heads, qRank, kvRank, qkNopeDim, qkRopeDim, vHeadDim, false, false)
	for i := range acWeights.OProj {
		acWeights.OProj[i] = 0.05
	}

	weights := &DFly2Weights{
		EmbedTokens: fillDeterministic(vocab*hidden, 0.05, 7),
		LMHead:      fillDeterministic(vocab*hidden, 0.05, 9),
		FinalNorm:   onesF32(hidden),
		Layers: []DFly2LayerWeights{
			{
				InputNorm:    onesF32(hidden),
				PostAttnNorm: onesF32(hidden),
				GateProj:     fillDeterministic(inter*hidden, 0.05, 5),
				UpProj:       fillDeterministic(inter*hidden, 0.05, 7),
				DownProj:     fillDeterministic(hidden*inter, 0.05, 5),
				Hy4: &DFly2Hy4AttentionWeights{
					QAProj:             fillDeterministic(qRank*hidden, 0.05, 5),
					QALayerNorm:        onesF32(qRank),
					QBProj:             fillDeterministic(heads*(qkNopeDim+qkRopeDim)*qRank, 0.05, 5),
					KVAProjWithMQA:     fillDeterministic((kvRank+qkRopeDim)*hidden, 0.05, 7),
					KVALayerNorm:       onesF32(kvRank),
					KVBProj:            fillDeterministic(heads*(qkNopeDim+vHeadDim)*kvRank, 0.05, 5),
					OProj:              fillDeterministic(hidden*heads*vHeadDim, 0.05, 7),
					LinearGate:         fillDeterministic(heads*hidden, 0.05, 5),
					LearnableSinkParam: make([]float32, heads),
					PostProjNorm:       onesF32(hidden),
				},
			},
		},
		HiddenCorrection: &DFly2HiddenCorrectionWeights{
			IntermediateSize: inter,
			HiddenNorm:       onesF32(hidden),
			EmbedNorm:        onesF32(hidden),
			GateProj:         fillDeterministic(inter*2*hidden, 0.04, 5),
			UpProj:           fillDeterministic(inter*2*hidden, 0.04, 7),
			DownProj:         fillDeterministic(hidden*inter, 0.04, 5),
		},
		AttentiveCorrection: acWeights,
	}

	ref, err := NewDFly2Reference(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2Reference Hy4-flash failed: %v", err)
	}

	out, err := ref.ForwardBlock(context.Background(), 1, ctxLen-1, DFly2TargetContext{
		TargetKVs: []DFly2TargetKVView{
			{
				Layer:    0,
				SeqLen:   ctxLen,
				Width:    kvRank + qkRopeDim,
				IsLatent: true,
				Latents:  fillDeterministic(ctxLen*(kvRank+qkRopeDim), 0.05, 7),
			},
		},
		TargetTopK:   [][]int32{{0, 1, 3, 5}},
		PrevTokenIDs: []int{1, 2, 3, 4},
	}, true)
	if err != nil {
		t.Fatalf("ForwardBlock Hy4-flash failed: %v", err)
	}
	for s, tok := range out.DraftTokens {
		if tok < 0 || tok >= vocab {
			t.Fatalf("slot %d draft token %d out of range", s, tok)
		}
	}
}
