// SPDX-License-Identifier: Apache-2.0

package compute

import (
	"math"
	"reflect"
	"testing"
)

func TestDFly2DSASparseMLAFwd_AbsorbedLatentAndSink(t *testing.T) {
	const (
		batch    = 1
		seqLen   = 2
		seqLenKV = 3
		heads    = 2
		dim      = DFly2DSALatentDim
		tailDim  = DFly2DSARoPEDim
		topK     = 4
	)
	totalDim := dim + tailDim
	q := make([]float32, batch*seqLen*heads*totalDim)
	kv := make([]float32, batch*seqLenKV*totalDim)

	// Query 0, Head 0: prefers key 1 via latent + RoPE channels.
	q[0] = 1.0
	q[dim] = 0.5
	// Query 0, Head 1: prefers key 0.
	q[totalDim+1] = 2.0
	// Query 1, both heads: all indices -1 (no valid keys).
	q[heads*totalDim] = 1.0

	kv[0*totalDim+1] = 2.0   // key 0: dim 1 = 2
	kv[1*totalDim+0] = 3.0   // key 1: dim 0 = 3
	kv[1*totalDim+dim] = 4.0 // key 1: tail 0 = 4
	kv[2*totalDim+2] = 1.0   // key 2: dim 2 = 1

	indices := []int32{
		1, 0, -1, -1, // query 0
		-1, -1, -1, -1, // query 1 (empty)
	}
	sink := []float32{0.0, 1.0}
	smScale := float32(0.25)

	out, lse, err := DFly2SparseMLAFwd(q, kv, indices, sink, DFly2SparseMLAConfig{
		Batch:    batch,
		SeqLen:   seqLen,
		SeqLenKV: seqLenKV,
		Heads:    heads,
		Dim:      dim,
		TailDim:  tailDim,
		TopK:     topK,
		SMScale:  smScale,
	})
	if err != nil {
		t.Fatalf("DFly2SparseMLAFwd: %v", err)
	}
	if len(out) != batch*seqLen*heads*dim || len(lse) != batch*seqLen*heads {
		t.Fatalf("unexpected output shapes: out=%d lse=%d", len(out), len(lse))
	}

	// Verify Query 0, Head 0 against exact softmax with sink.
	// key 1 score: (1*3 + 0.5*4) * 0.25 = 1.25
	// key 0 score: 0 * 0.25 = 0
	// sink: 0
	w1 := math.Exp(1.25)
	w0 := math.Exp(0.0)
	ws := math.Exp(0.0)
	denom := w1 + w0 + ws
	wantD0 := float32((w1 * 3.0) / denom)
	wantD1 := float32((w0 * 2.0) / denom)
	wantLSE := float32(math.Log2(denom))

	if math.Abs(float64(out[0]-wantD0)) > 1e-5 || math.Abs(float64(out[1]-wantD1)) > 1e-5 {
		t.Fatalf("q0 h0 out[:2] = (%v, %v), want (%v, %v)", out[0], out[1], wantD0, wantD1)
	}
	if math.Abs(float64(lse[0]-wantLSE)) > 1e-5 {
		t.Fatalf("q0 h0 lse = %v, want %v", lse[0], wantLSE)
	}

	// Query 1 has all -1 indices: output must be zero, lse must equal sink * log2(e).
	q1OutBase := 1 * heads * dim
	for i := 0; i < heads*dim; i++ {
		if out[q1OutBase+i] != 0 {
			t.Fatalf("expected zero output for all-masked query, got out[%d]=%v", q1OutBase+i, out[q1OutBase+i])
		}
	}
	wantQ1LSE1 := float32(1.0 * math.Log2E)
	if math.Abs(float64(lse[3]-wantQ1LSE1)) > 1e-5 {
		t.Fatalf("q1 h1 lse = %v, want %v", lse[3], wantQ1LSE1)
	}
}

func TestDFly2DSALightningIndexerAndTopK(t *testing.T) {
	const (
		qLen = 2
		kLen = 5
		h    = 2
		dim  = 3
	)
	q := []float32{
		// q0: h0=[1,0,0], h1=[0,1,0]
		1, 0, 0, 0, 1, 0,
		// q1: h0=[0,0,1], h1=[1,1,0]
		0, 0, 1, 1, 1, 0,
	}
	k := []float32{
		1, 0, 0, // k0
		0, 2, 0, // k1
		-1, -1, 3, // k2
		2, 2, 1, // k3
		0, 0, 0, // k4
	}
	weights := []float32{
		1.0, 0.5, // q0
		2.0, 1.0, // q1
	}
	keyStarts := []int32{1, 0}
	keyEnds := []int32{4, 3} // q0 valid: [1,2,3]; q1 valid: [0,1,2]

	logits, err := DFly2LightningIndexerLogits(q, k, weights, keyStarts, keyEnds, DFly2LightningIndexerConfig{
		QueryLen: qLen,
		KeyLen:   kLen,
		Heads:    h,
		IndexDim: dim,
	})
	if err != nil {
		t.Fatalf("DFly2LightningIndexerLogits: %v", err)
	}

	// q0: k0=-Inf, k1=0.5*2=1.0, k2=0, k3=1.0*2 + 0.5*2=3.0, k4=-Inf
	if !math.IsInf(float64(logits[0]), -1) || !math.IsInf(float64(logits[4]), -1) {
		t.Fatalf("expected -Inf outside bounds for q0, got %v", logits[:kLen])
	}
	if math.Abs(float64(logits[1]-1.0)) > 1e-6 || math.Abs(float64(logits[2]-0.0)) > 1e-6 || math.Abs(float64(logits[3]-3.0)) > 1e-6 {
		t.Fatalf("unexpected q0 logits: %v", logits[:kLen])
	}

	// q1: k0=1.0, k1=2.0, k2=2.0*3=6.0, k3=-Inf, k4=-Inf
	if math.Abs(float64(logits[kLen+0]-1.0)) > 1e-6 || math.Abs(float64(logits[kLen+1]-2.0)) > 1e-6 || math.Abs(float64(logits[kLen+2]-6.0)) > 1e-6 {
		t.Fatalf("unexpected q1 logits: %v", logits[kLen:])
	}

	// TopK=4 should pad the 4th slot with -1 since each row only has 3 valid keys.
	topK, err := DFly2TopKFromIndexerLogits(logits, kLen, 4)
	if err != nil {
		t.Fatalf("DFly2TopKFromIndexerLogits: %v", err)
	}
	want := []int32{
		3, 1, 2, -1,
		2, 1, 0, -1,
	}
	if !reflect.DeepEqual(topK, want) {
		t.Fatalf("topK = %v, want %v", topK, want)
	}
}
