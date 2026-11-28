// SPDX-License-Identifier: Apache-2.0

package model

import (
	"math"
	"testing"
)

func makeTestTensor(n int, scale float32, offset int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(math.Sin(float64(i+offset)*0.37)) * scale
	}
	return out
}

func assertSliceClose(t *testing.T, name string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len(got)=%d != len(want)=%d", name, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range got {
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
		if d > tol || math.IsNaN(d) {
			t.Fatalf("%s[%d]: got=%g want=%g diff=%g > tol=%g", name, i, got[i], want[i], d, tol)
		}
	}
}

func TestDFly2DSV41YaRNRoPE(t *testing.T) {
	yarn := DFly2YaRNRoPEConfig{
		RopeTheta:      160000,
		RopeFactor:     16,
		OriginalSeqLen: 65536,
		BetaFast:       32,
		BetaSlow:       1,
	}
	invFreq, err := DFly2YaRNInvFreq(64, yarn)
	if err != nil {
		t.Fatalf("DFly2YaRNInvFreq: %v", err)
	}
	if len(invFreq) != 32 {
		t.Fatalf("invFreq len=%d, want 32", len(invFreq))
	}
	plain, err := DFly2YaRNInvFreq(64, DFly2YaRNRoPEConfig{RopeTheta: 160000, OriginalSeqLen: 0})
	if err != nil {
		t.Fatalf("plain DFly2YaRNInvFreq: %v", err)
	}
	// High-frequency pair 0 uses pure extrapolation (matches plain RoPE).
	if math.Abs(float64(invFreq[0]-plain[0])) > 1e-7 {
		t.Fatalf("high-freq invFreq[0]=%g != plain[0]=%g", invFreq[0], plain[0])
	}
	// Low-frequency pair 31 is interpolated by factor 16.
	if math.Abs(float64(invFreq[31]-plain[31]/16)) > 1e-9 {
		t.Fatalf("low-freq invFreq[31]=%g != plain[31]/16=%g", invFreq[31], plain[31]/16)
	}

	positions := []int{0, 17, 1025}
	cos, sin, err := DFly2YaRNCosSin(positions, 64, yarn)
	if err != nil {
		t.Fatalf("DFly2YaRNCosSin: %v", err)
	}

	const heads = 2
	const headDim = 512
	orig := makeTestTensor(len(positions)*heads*headDim, 0.5, 3)
	rot := append([]float32(nil), orig...)
	if err := DFly2ApplyTrailingRoPE(rot, len(positions), heads, headDim, 64, cos, sin, false); err != nil {
		t.Fatalf("forward RoPE: %v", err)
	}
	// Leading 448 channels must be untouched.
	for r := range positions {
		for h := 0; h < heads; h++ {
			base := (r*heads + h) * headDim
			assertSliceClose(t, "leading_nope", rot[base:base+448], orig[base:base+448], 0)
		}
	}
	// Inverse RoPE must recover original trailing channels.
	if err := DFly2ApplyTrailingRoPE(rot, len(positions), heads, headDim, 64, cos, sin, true); err != nil {
		t.Fatalf("inverse RoPE: %v", err)
	}
	assertSliceClose(t, "rope_roundtrip", rot, orig, 1e-5)
}

func TestDFly2DSV41Attention(t *testing.T) {
	cfg := DFly2DSV41AttentionConfig{
		HiddenSize:    32,
		NumHeads:      4,
		HeadDim:       512,
		QKRopeHeadDim: 64,
		QLoraRank:     16,
		OGroups:       2,
		OLoraRank:     8,
		RMSNormEps:    1e-6,
		YaRN: DFly2YaRNRoPEConfig{
			RopeTheta:      160000,
			RopeFactor:     16,
			OriginalSeqLen: 65536,
		},
	}
	groupIn := (cfg.NumHeads * cfg.HeadDim) / cfg.OGroups
	weights := DFly2DSV41AttentionWeights{
		WqA:      makeTestTensor(cfg.QLoraRank*cfg.HiddenSize, 0.1, 1),
		QNorm:    makeTestTensor(cfg.QLoraRank, 0.2, 2),
		WqB:      makeTestTensor(cfg.NumHeads*cfg.HeadDim*cfg.QLoraRank, 0.05, 3),
		Wkv:      makeTestTensor(cfg.HeadDim*cfg.HiddenSize, 0.08, 4),
		KVNorm:   makeTestTensor(cfg.HeadDim, 0.2, 5),
		AttnSink: []float32{0.5, -0.2, 1.0, 0.0},
		WoA:      makeTestTensor(cfg.OGroups*cfg.OLoraRank*groupIn, 0.04, 6),
		WoB:      makeTestTensor(cfg.HiddenSize*cfg.OGroups*cfg.OLoraRank, 0.1, 7),
	}
	attn, err := NewDFly2DSV41Attention(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2DSV41Attention: %v", err)
	}

	ctxHidden := makeTestTensor(3*cfg.HiddenSize, 0.3, 10)
	draftHidden := makeTestTensor(2*cfg.HiddenSize, 0.3, 20)
	ctxPos := []int{0, 1, 2}
	draftPos := []int{3, 4}

	outFromHidden, err := attn.Forward(draftHidden, ctxHidden, draftPos, ctxPos, nil, nil)
	if err != nil {
		t.Fatalf("Forward(contextHidden): %v", err)
	}
	if len(outFromHidden) != 2*cfg.HiddenSize {
		t.Fatalf("output len=%d, want %d", len(outFromHidden), 2*cfg.HiddenSize)
	}

	// KV Share: pre-projected contextLatent must match contextHidden bit-for-bit.
	ctxLatent, err := attn.ProjectLatent(ctxHidden, ctxPos)
	if err != nil {
		t.Fatalf("ProjectLatent: %v", err)
	}
	outFromLatent, err := attn.Forward(draftHidden, nil, draftPos, nil, nil, ctxLatent)
	if err != nil {
		t.Fatalf("Forward(contextLatent): %v", err)
	}
	assertSliceClose(t, "kv_share_parity", outFromLatent, outFromHidden, 0)

	// Sparse indices with -1 padding must produce finite output.
	sparseIdx := [][]int32{{0, 2, -1, 3, 4}, {1, -1, -1, 3, 4}}
	outSparse, err := attn.Forward(draftHidden, nil, draftPos, nil, sparseIdx, ctxLatent)
	if err != nil {
		t.Fatalf("Forward(sparse): %v", err)
	}
	for i, v := range outSparse {
		if !finite32(v) {
			t.Fatalf("non-finite sparse output at %d", i)
		}
	}
}

func TestDFly2GLM53Attention(t *testing.T) {
	cfg := DFly2GLM53AttentionConfig{
		HiddenSize:    16,
		NumHeads:      2,
		QLoraRank:     8,
		KVLoraRank:    12,
		QKNopeHeadDim: 6,
		VHeadDim:      4,
		RMSNormEps:    1e-6,
	}
	weights := DFly2GLM53AttentionWeights{
		QAProj:         makeTestTensor(cfg.QLoraRank*cfg.HiddenSize, 0.2, 1),
		QALayerNorm:    makeTestTensor(cfg.QLoraRank, 0.5, 2),
		QBProj:         makeTestTensor(cfg.NumHeads*cfg.QKNopeHeadDim*cfg.QLoraRank, 0.2, 3),
		KVAProjWithMQA: makeTestTensor(cfg.KVLoraRank*cfg.HiddenSize, 0.2, 4),
		KVALayerNorm:   makeTestTensor(cfg.KVLoraRank, 0.5, 5),
		KVBProj:        makeTestTensor(cfg.NumHeads*(cfg.QKNopeHeadDim+cfg.VHeadDim)*cfg.KVLoraRank, 0.15, 6),
		OProj:          makeTestTensor(cfg.HiddenSize*cfg.NumHeads*cfg.VHeadDim, 0.2, 7),
	}
	attn, err := NewDFly2GLM53Attention(cfg, weights)
	if err != nil {
		t.Fatalf("NewDFly2GLM53Attention: %v", err)
	}

	ctxLen, draftLen := 3, 2
	ctxHidden := makeTestTensor(ctxLen*cfg.HiddenSize, 0.3, 11)
	draftHidden := makeTestTensor(draftLen*cfg.HiddenSize, 0.3, 22)

	got, err := attn.Forward(draftHidden, ctxHidden, draftLen, ctxLen, nil, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}

	// Verify KV Share parity with pre-projected contextLatent.
	ctxLatent, err := attn.ProjectLatent(ctxHidden, ctxLen)
	if err != nil {
		t.Fatalf("ProjectLatent: %v", err)
	}
	gotShare, err := attn.Forward(draftHidden, nil, draftLen, ctxLen, nil, ctxLatent)
	if err != nil {
		t.Fatalf("Forward(contextLatent): %v", err)
	}
	assertSliceClose(t, "glm53_kv_share", gotShare, got, 0)

	// Verify absorbed MLA matches expanded-KV attention oracle.
	draftLatent, err := attn.ProjectLatent(draftHidden, draftLen)
	if err != nil {
		t.Fatalf("ProjectLatent(draft): %v", err)
	}
	allLatent := append(append([]float32(nil), ctxLatent...), draftLatent...)
	qa, _ := dfly2Linear(draftHidden, weights.QAProj, draftLen, cfg.HiddenSize, cfg.QLoraRank)
	qaN, _ := dfly2RMSNorm(qa, weights.QALayerNorm, draftLen, cfg.QLoraRank, cfg.RMSNormEps)
	q, _ := dfly2Linear(qaN, weights.QBProj, draftLen, cfg.QLoraRank, cfg.NumHeads*cfg.QKNopeHeadDim)

	totalKV := ctxLen + draftLen
	kvStride := (cfg.QKNopeHeadDim + cfg.VHeadDim) * cfg.KVLoraRank
	scale := float32(1.0 / math.Sqrt(float64(cfg.QKNopeHeadDim)))
	attnOut := make([]float32, draftLen*cfg.NumHeads*cfg.VHeadDim)
	for s := 0; s < draftLen; s++ {
		for h := 0; h < cfg.NumHeads; h++ {
			qVec := q[(s*cfg.NumHeads+h)*cfg.QKNopeHeadDim : (s*cfg.NumHeads+h+1)*cfg.QKNopeHeadDim]
			wUK := weights.KVBProj[h*kvStride : h*kvStride+cfg.QKNopeHeadDim*cfg.KVLoraRank]
			wUV := weights.KVBProj[h*kvStride+cfg.QKNopeHeadDim*cfg.KVLoraRank : (h+1)*kvStride]

			scores := make([]float32, totalKV)
			maxS := float32(math.Inf(-1))
			for k := 0; k < totalKV; k++ {
				lat := allLatent[k*cfg.KVLoraRank : (k+1)*cfg.KVLoraRank]
				var dot float32
				for d := 0; d < cfg.QKNopeHeadDim; d++ {
					var kd float32
					for c := 0; c < cfg.KVLoraRank; c++ {
						kd += wUK[d*cfg.KVLoraRank+c] * lat[c]
					}
					dot += qVec[d] * kd
				}
				scores[k] = dot * scale
				if scores[k] > maxS {
					maxS = scores[k]
				}
			}
			var denom float32
			for k := range scores {
				scores[k] = float32(math.Exp(float64(scores[k] - maxS)))
				denom += scores[k]
			}
			dst := attnOut[(s*cfg.NumHeads+h)*cfg.VHeadDim : (s*cfg.NumHeads+h+1)*cfg.VHeadDim]
			for k := 0; k < totalKV; k++ {
				w := scores[k] / denom
				lat := allLatent[k*cfg.KVLoraRank : (k+1)*cfg.KVLoraRank]
				for v := 0; v < cfg.VHeadDim; v++ {
					var val float32
					for c := 0; c < cfg.KVLoraRank; c++ {
						val += wUV[v*cfg.KVLoraRank+c] * lat[c]
					}
					dst[v] += w * val
				}
			}
		}
	}
	want, _ := dfly2Linear(attnOut, weights.OProj, draftLen, cfg.NumHeads*cfg.VHeadDim, cfg.HiddenSize)
	assertSliceClose(t, "glm53_expanded_oracle", got, want, 1e-5)
}

func TestDFly2Hy4Attention(t *testing.T) {
	runCase := func(name string, mrope []int, interleaved bool, qLora int, gatingType string) {
		t.Run(name, func(t *testing.T) {
			cfg := DFly2Hy4AttentionConfig{
				HiddenSize:       16,
				NumHeads:         2,
				QLoraRank:        qLora,
				KVLoraRank:       12,
				QKNopeHeadDim:    4,
				QKRopeHeadDim:    8,
				VHeadDim:         6,
				RMSNormEps:       1e-6,
				GatedMLA:         true,
				GatingType:       gatingType,
				LearnableSink:    true,
				AttnPostProjNorm: true,
				RopeTheta:        10000.0,
				MRopeSection:     mrope,
				MRopeInterleaved: interleaved,
			}
			qkDim := cfg.QKNopeHeadDim + cfg.QKRopeHeadDim
			gateSize := cfg.VHeadDim
			if gatingType == "headwise" {
				gateSize = 1
			}
			w := DFly2Hy4AttentionWeights{
				KVAProjWithMQA:     makeTestTensor((cfg.KVLoraRank+cfg.QKRopeHeadDim)*cfg.HiddenSize, 0.15, 4),
				KVALayerNorm:       makeTestTensor(cfg.KVLoraRank, 0.5, 5),
				KVBProj:            makeTestTensor(cfg.NumHeads*(cfg.QKNopeHeadDim+cfg.VHeadDim)*cfg.KVLoraRank, 0.15, 6),
				OProj:              makeTestTensor(cfg.HiddenSize*cfg.NumHeads*cfg.VHeadDim, 0.15, 7),
				LinearGate:         makeTestTensor(cfg.NumHeads*gateSize*cfg.HiddenSize, 0.2, 8),
				LearnableSinkParam: []float32{0.3, -0.4},
				PostProjNorm:       makeTestTensor(cfg.HiddenSize, 0.5, 9),
			}
			if qLora > 0 {
				w.QAProj = makeTestTensor(qLora*cfg.HiddenSize, 0.2, 1)
				w.QALayerNorm = makeTestTensor(qLora, 0.5, 2)
				w.QBProj = makeTestTensor(cfg.NumHeads*qkDim*qLora, 0.2, 3)
			} else {
				w.QProj = makeTestTensor(cfg.NumHeads*qkDim*cfg.HiddenSize, 0.2, 1)
			}

			attn, err := NewDFly2Hy4Attention(cfg, w)
			if err != nil {
				t.Fatalf("NewDFly2Hy4Attention: %v", err)
			}

			ctxLen, draftLen := 3, 2
			ctxHidden := makeTestTensor(ctxLen*cfg.HiddenSize, 0.3, 12)
			draftHidden := makeTestTensor(draftLen*cfg.HiddenSize, 0.3, 23)
			var ctx1D, draft1D []int
			var ctx3D, draft3D [3][]int
			if len(mrope) == 3 {
				ctx3D = [3][]int{{0, 1, 2}, {0, 0, 1}, {0, 1, 1}}
				draft3D = [3][]int{{3, 4}, {1, 2}, {1, 2}}
			} else {
				ctx1D = []int{0, 1, 2}
				draft1D = []int{3, 4}
			}

			out, err := attn.Forward(draftHidden, ctxHidden, draft1D, ctx1D, draft3D, ctx3D, draftLen, ctxLen, nil, nil)
			if err != nil {
				t.Fatalf("Forward: %v", err)
			}
			if len(out) != draftLen*cfg.HiddenSize {
				t.Fatalf("out len=%d, want %d", len(out), draftLen*cfg.HiddenSize)
			}
			for i, v := range out {
				if !finite32(v) {
					t.Fatalf("non-finite output at %d", i)
				}
			}

			ctxLatent, err := attn.ProjectLatent(ctxHidden, ctx1D, ctx3D, ctxLen)
			if err != nil {
				t.Fatalf("ProjectLatent: %v", err)
			}
			outShare, err := attn.Forward(draftHidden, nil, draft1D, ctx1D, draft3D, ctx3D, draftLen, ctxLen, nil, ctxLatent)
			if err != nil {
				t.Fatalf("Forward(contextLatent): %v", err)
			}
			assertSliceClose(t, "hy4_kv_share", outShare, out, 0)
		})
	}

	runCase("1d_elementwise_qlora", nil, false, 8, "elementwise")
	runCase("mrope_contiguous_headwise", []int{2, 1, 1}, false, 0, "headwise")
	runCase("mrope_interleaved_qlora", []int{2, 1, 1}, true, 8, "elementwise")
}
