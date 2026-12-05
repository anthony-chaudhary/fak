package model

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

func TestQ4KNativeMatchesGGUFToQ8Reference(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)

	type proj struct {
		name string
		out  int
	}
	var projs []proj
	nKVhd := cfg.NumKVHeads * cfg.HeadDim
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		projs = append(projs,
			proj{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			proj{p + "mlp.up_proj.weight", cfg.IntermediateSize},
			proj{p + "mlp.down_proj.weight", cfg.HiddenSize},
		)
		if !cfg.isLinearAttnLayer(l) {
			projs = append(projs,
				proj{p + "self_attn.v_proj.weight", nKVhd},
				proj{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			)
		}
	}

	rng := rand.New(rand.NewSource(20260625))
	m.q4kw = make(map[string]*q4kTensor, len(projs))
	blk := make([]byte, q4kBlockBytes)
	for _, pr := range projs {
		meta, ok := m.manifest[pr.name]
		if !ok {
			t.Fatalf("manifest missing %s", pr.name)
		}
		in := meta.Shape[len(meta.Shape)-1]
		if in%qkK != 0 {
			t.Fatalf("%s reduction dim %d not a multiple of %d", pr.name, in, qkK)
		}
		nblk := in / qkK
		raw := make([]byte, pr.out*nblk*q4kBlockBytes)
		for i := 0; i < pr.out*nblk; i++ {
			randQ4KBlockBounded(rng, blk, 2, 6)
			copy(raw[i*q4kBlockBytes:(i+1)*q4kBlockBytes], blk)
		}
		f32 := make([]float32, pr.out*in)
		dequantQ4KRef(f32, raw)
		for i, v := range f32 {
			binary.LittleEndian.PutUint32(m.raw[meta.Offset+i*4:], math.Float32bits(v))
		}
		m.q4kw[pr.name] = quantizeQ4KFromRaw(raw, pr.out, in)
	}

	m.Quantize()

	prompt := []int{5, 11, 23, 7, 41, 3, 59, 17, 31, 47, 13, 29, 53, 19, 61, 37}
	for _, id := range prompt {
		if id >= cfg.VocabSize {
			t.Fatalf("prompt id %d >= vocab %d", id, cfg.VocabSize)
		}
	}

	sRef := m.NewSession()
	sRef.Quant = true
	var wantLogits []float32
	for pos, id := range prompt {
		wantLogits = sRef.token(id, pos)
	}

	sNat := m.NewSession()
	sNat.Q4K = true
	var gotLogits []float32
	for pos, id := range prompt {
		gotLogits = sNat.token(id, pos)
	}

	if len(wantLogits) != cfg.VocabSize || len(gotLogits) != cfg.VocabSize {
		t.Fatalf("logit lengths ref=%d native=%d, want %d", len(wantLogits), len(gotLogits), cfg.VocabSize)
	}

	cos := cosine(wantLogits, gotLogits)
	amRef, amNat := argmax(wantLogits), argmax(gotLogits)
	t.Logf("native-q4 vs GGUF->Q8: cosine=%.6f argmax ref=%d native=%d", cos, amRef, amNat)

	if cos < 0.999 {
		t.Fatalf("native-q4 vs GGUF->Q8 cosine %.6f < 0.999 — residency path diverges from the Q8 reference", cos)
	}
	if amRef != amNat {
		t.Fatalf("native-q4 argmax %d != GGUF->Q8 argmax %d (cosine %.6f)", amNat, amRef, cos)
	}
}
