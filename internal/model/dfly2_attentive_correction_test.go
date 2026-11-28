// SPDX-License-Identifier: Apache-2.0
// Unit tests for DFly2 attentive hidden-states correction.

package model

import (
	"math"
	"testing"
)

func makeTestAttentiveCorrectionWeights(hidden, heads, qRank, kvRank, nopeDim, ropeDim, vDim int, blockKeys, blockGated bool) *DFly2AttentiveCorrectionWeights {
	qkDim := nopeDim + ropeDim
	w := &DFly2AttentiveCorrectionWeights{
		HiddenSize:     hidden,
		NumHeads:       heads,
		QLoraRank:      qRank,
		KVLoraRank:     kvRank,
		QKNopeHeadDim:  nopeDim,
		QKRopeHeadDim:  ropeDim,
		VHeadDim:       vDim,
		RMSNormEps:     1e-6,
		RopeTheta:      10000.0,
		QIn:            make([]float32, qRank*2*hidden),
		QALayerNorm:    make([]float32, qRank),
		QBProj:         make([]float32, heads*qkDim*qRank),
		KVBProj:        make([]float32, heads*(nopeDim+vDim)*kvRank),
		OProj:          make([]float32, hidden*heads*vDim), // zero-init by default
		BlockKeys:      blockKeys,
		BlockGated:     blockGated,
		BlockKVInEmbed: true,
	}
	for i := range w.QALayerNorm {
		w.QALayerNorm[i] = 1
	}
	for i := range w.QIn {
		w.QIn[i] = float32(((i % 7) - 3)) * 0.1
	}
	for i := range w.QBProj {
		w.QBProj[i] = float32(((i % 5) - 2)) * 0.1
	}
	for i := range w.KVBProj {
		w.KVBProj[i] = float32(((i % 9) - 4)) * 0.1
	}
	if blockKeys {
		w.KVIn = make([]float32, (kvRank+ropeDim)*2*hidden)
		w.KVALayerNorm = make([]float32, kvRank)
		for i := range w.KVALayerNorm {
			w.KVALayerNorm[i] = 1
		}
		for i := range w.KVIn {
			w.KVIn[i] = float32(((i % 5) - 2)) * 0.1
		}
		if blockGated {
			w.BlockSink = make([]float32, heads)
			w.BlockRelBias = make([]float32, heads*dfly2AttentiveMaxBlockSlots)
			w.BlockGate = make([]float32, heads*2*hidden) // zero-init by default
			w.BlockGateBias = make([]float32, heads*dfly2AttentiveMaxBlockSlots)
		}
	}
	return w
}

func TestDFly2AttentiveCorrectionZeroInit(t *testing.T) {
	w := makeTestAttentiveCorrectionWeights(4, 2, 3, 4, 2, 2, 2, true, true)
	hidden := []float32{0.5, -0.3, 0.2, 0.8, 0.1, 0.4, -0.6, 0.2}
	embed := []float32{0.2, 0.7, -0.1, 0.3, -0.4, 0.5, 0.9, -0.2}
	ctxLatent := make([]float32, 3*(4+2))
	for i := range ctxLatent {
		ctxLatent[i] = float32(i+1) * 0.05
	}
	indices := [][]int32{{0, 1}, {1, 2}}

	out, alive, err := ApplyDFly2AttentiveCorrection(hidden, embed, []int{3, 4}, ctxLatent, 3, indices, 2, w)
	if err != nil {
		t.Fatalf("ApplyDFly2AttentiveCorrection failed: %v", err)
	}
	if len(out) != len(hidden) {
		t.Fatalf("out len = %d, want %d", len(out), len(hidden))
	}
	for s, a := range alive {
		if !a {
			t.Fatalf("slot %d expected alive=true", s)
		}
	}
	for i, v := range out {
		if v != 0 {
			t.Fatalf("zero-init OProj must produce zero delta at %d, got %g", i, v)
		}
	}
}

func TestDFly2AttentiveCorrectionContextAndBlockKeys(t *testing.T) {
	w := makeTestAttentiveCorrectionWeights(4, 2, 3, 4, 2, 2, 2, true, false)
	for i := range w.OProj {
		w.OProj[i] = float32(((i % 5) - 2)) * 0.15
	}

	hidden := []float32{0.5, -0.3, 0.2, 0.8, 0.1, 0.4, -0.6, 0.2}
	embed := []float32{0.2, 0.7, -0.1, 0.3, -0.4, 0.5, 0.9, -0.2}
	ctxLatent := make([]float32, 3*(4+2))
	for i := range ctxLatent {
		ctxLatent[i] = float32((i%7)-3) * 0.1
	}

	// Slot 0 has no context keys (-1) but still reads block key 0; slot 1 reads context key 1 + block keys 0..1.
	indices := [][]int32{{-1, -1}, {1, -1}}
	out, alive, err := ApplyDFly2AttentiveCorrection(hidden, embed, []int{3, 4}, ctxLatent, 3, indices, 2, w)
	if err != nil {
		t.Fatalf("shared block keys failed: %v", err)
	}
	if !alive[0] || !alive[1] {
		t.Fatalf("expected both slots alive with block keys, got %v", alive)
	}
	nonZero := false
	for _, v := range out {
		if math.Abs(float64(v)) > 1e-6 {
			nonZero = true
		}
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite output %g", v)
		}
	}
	if !nonZero {
		t.Fatal("expected non-zero correction output with non-zero OProj")
	}

	// Without block keys, slot 0 with all -1 indices must be inactive and zero.
	wNoBlock := makeTestAttentiveCorrectionWeights(4, 2, 3, 4, 2, 2, 2, false, false)
	copy(wNoBlock.OProj, w.OProj)
	outNoBlock, aliveNoBlock, err := ApplyDFly2AttentiveCorrection(hidden, embed, []int{3, 4}, ctxLatent, 3, indices, 2, wNoBlock)
	if err != nil {
		t.Fatalf("no-block failed: %v", err)
	}
	if aliveNoBlock[0] || !aliveNoBlock[1] {
		t.Fatalf("expected alive=[false, true], got %v", aliveNoBlock)
	}
	for d := 0; d < 4; d++ {
		if outNoBlock[d] != 0 {
			t.Fatalf("inactive slot 0 output[%d] = %g, want 0", d, outNoBlock[d])
		}
	}
}

func TestDFly2AttentiveCorrectionGatedBlockGate(t *testing.T) {
	w := makeTestAttentiveCorrectionWeights(4, 2, 3, 4, 2, 2, 2, true, true)
	for i := range w.OProj {
		w.OProj[i] = 0.25
	}
	hidden := []float32{0.5, -0.3, 0.2, 0.8, 0.1, 0.4, -0.6, 0.2}
	embed := []float32{0.2, 0.7, -0.1, 0.3, -0.4, 0.5, 0.9, -0.2}
	ctxLatent := make([]float32, 3*(4+2))
	for i := range ctxLatent {
		ctxLatent[i] = float32((i%5)-2) * 0.1
	}
	indices := [][]int32{{-1, -1}, {-1, -1}}

	// With zero-initialized BlockGate and BlockGateBias, gated block read contributes 0.
	outClosed, _, err := ApplyDFly2AttentiveCorrection(hidden, embed, []int{3, 4}, ctxLatent, 3, indices, 2, w)
	if err != nil {
		t.Fatalf("gated closed failed: %v", err)
	}
	for i, v := range outClosed {
		if math.Abs(float64(v)) > 1e-7 {
			t.Fatalf("closed gate expected 0 at %d, got %g", i, v)
		}
	}

	// Open the gate via BlockGateBias; output must become non-zero.
	for i := range w.BlockGateBias {
		w.BlockGateBias[i] = 1.0
	}
	outOpen, _, err := ApplyDFly2AttentiveCorrection(hidden, embed, []int{3, 4}, ctxLatent, 3, indices, 2, w)
	if err != nil {
		t.Fatalf("gated open failed: %v", err)
	}
	nonZero := false
	for _, v := range outOpen {
		if math.Abs(float64(v)) > 1e-6 {
			nonZero = true
		}
	}
	if !nonZero {
		t.Fatal("expected non-zero output when gated block read is opened")
	}
}
