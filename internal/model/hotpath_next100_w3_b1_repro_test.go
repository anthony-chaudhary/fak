package model

import (
	"encoding/binary"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type bug24FusedHeadBackend struct {
	compute.Backend
	wShape      []int
	argmaxCalls int
	logitsCalls int
}

func (b *bug24FusedHeadBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	c.UploadDtype = true
	return c
}

func (b *bug24FusedHeadBackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	return dt == compute.Q6_K
}

func (b *bug24FusedHeadBackend) Upload(t compute.Tensor, as compute.Dtype) compute.Tensor {
	if as == compute.Q6_K {
		out, in := 16, qkK
		if len(b.wShape) == 2 {
			out, in = b.wShape[0], b.wShape[1]
		}
		return compute.NewF32(b.Backend, []int{out, in}, make([]float32, out*in))
	}
	return b.Backend.Upload(t, compute.F32)
}

func (b *bug24FusedHeadBackend) RMSNormMatMulArgmax(w, x, normWeight compute.Tensor, eps float32) int {
	b.argmaxCalls++
	return b.Backend.Argmax(b.Backend.MatMul(w, b.Backend.RMSNorm(x, normWeight, eps)))
}

func (b *bug24FusedHeadBackend) RMSNormMatMul(w, x, normWeight compute.Tensor, eps float32) compute.Tensor {
	b.logitsCalls++
	return b.Backend.MatMul(w, b.Backend.RMSNorm(x, normWeight, eps))
}

func TestHotPathNext100Bug24_HALFinalLogitsUsesMatHead(t *testing.T) {
	const out, in = 16, qkK
	raw := make([]byte, out*(in/qkK)*q6kBlockBytes)
	for block := 0; block < out*(in/qkK); block++ {
		binary.LittleEndian.PutUint16(raw[(block+1)*q6kBlockBytes-2:], 0x3c00)
	}
	qt := quantizeKQuantFromRaw(raw, out, in, kindQ6K)
	normData := make([]byte, in*4)
	for i := 0; i < in; i++ {
		binary.LittleEndian.PutUint32(normData[i*4:], 0x3f800000)
	}
	m := &Model{
		Cfg: Config{
			HiddenSize: in,
			VocabSize:  out,
			RMSNormEps: 1e-5,
		},
		manifest: map[string]tensorMeta{
			"model.norm.weight": {Dtype: "F32", Shape: []int{in}, Nbytes: len(normData)},
		},
		raw: normData,
		kqw: map[string]*kQuantTensor{"lm_head.weight": qt},
	}

	be := &bug24FusedHeadBackend{Backend: compute.Default()}
	s := m.NewBackendSession(be)
	t.Cleanup(s.Close)

	xData := make([]float32, in)
	for i := range xData {
		xData[i] = 0.1
	}
	x := compute.NewF32(be, []int{in}, xData)
	defer be.Free(x)

	_, tok := s.halFinalLogits(x, halArgmax, false, false, func() {})
	if tok < 0 || tok >= out {
		t.Fatalf("halArgmax token = %d, out of [0, %d)", tok, out)
	}
	if be.argmaxCalls != 1 {
		t.Fatalf("RMSNormMatMulArgmax calls = %d, want 1", be.argmaxCalls)
	}

	logits, _ := s.halFinalLogits(x, halFullLogits, false, false, func() {})
	defer be.Free(logits)
	if be.logitsCalls != 1 {
		t.Fatalf("RMSNormMatMul calls = %d, want 1", be.logitsCalls)
	}
}

func TestHotPathNext100Bug25_MetalPrefillHybridSuffixAndTokenLoop(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	m := NewSynthetic(cfg)
	t.Cleanup(func() {
		if err := m.CloseWeights(); err != nil {
			t.Errorf("close weights: %v", err)
		}
	})
	m.Quantize()

	s := m.NewSession()
	s.Quant = true
	s.Metal = true
	t.Cleanup(s.Close)

	s.tokenHiddenQ(1, 0)
	if s.Cache.Len() != 1 {
		t.Fatalf("prefix cache len = %d, want 1", s.Cache.Len())
	}

	logits := s.Prefill([]int{2, 3})
	if len(logits) != cfg.VocabSize {
		t.Fatalf("Prefill logits len = %d, want %d", len(logits), cfg.VocabSize)
	}
	if s.Cache.Len() != 3 {
		t.Fatalf("cache len after Prefill = %d, want 3", s.Cache.Len())
	}

	s.PrefillNoLogits([]int{4, 5})
	if s.Cache.Len() != 5 {
		t.Fatalf("cache len after PrefillNoLogits = %d, want 5", s.Cache.Len())
	}

	alibiCfg := Config{
		HiddenSize:        32,
		NumLayers:         1,
		NumHeads:          2,
		NumKVHeads:        2,
		HeadDim:           16,
		IntermediateSize:  64,
		VocabSize:         16,
		RMSNormEps:        1e-5,
		RopeTheta:         10000,
		Alibi:             true,
		TieWordEmbeddings: true,
	}
	am := NewSynthetic(alibiCfg)
	t.Cleanup(func() {
		if err := am.CloseWeights(); err != nil {
			t.Errorf("close weights: %v", err)
		}
	})
	am.Quantize()
	as := am.NewSession()
	as.Quant = true
	as.Metal = true
	t.Cleanup(as.Close)

	al := as.Prefill([]int{1, 2})
	if len(al) != alibiCfg.VocabSize {
		t.Fatalf("Alibi Prefill logits len = %d, want %d", len(al), alibiCfg.VocabSize)
	}
	as.PrefillNoLogits([]int{3, 4})
	if as.Cache.Len() != 4 {
		t.Fatalf("Alibi cache len = %d, want 4", as.Cache.Len())
	}
}
