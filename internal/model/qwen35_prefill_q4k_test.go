package model

import (
	"io"
	"os"
	"strings"
	"testing"
)

func qwen35HybridQ4KTestCfg() Config {
	return Config{
		HiddenSize:            256,
		NumLayers:             4,
		NumHeads:              4,
		NumKVHeads:            2,
		HeadDim:               64,
		IntermediateSize:      256,
		VocabSize:             512,
		RMSNormEps:            1e-5,
		RopeTheta:             10000,
		TieWordEmbeddings:     true,
		EOSTokenID:            -1,
		LayerTypes:            []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		LinearConvKernelDim:   3,
		LinearKeyHeadDim:      64,
		LinearNumKeyHeads:     2,
		LinearValueHeadDim:    64,
		LinearNumValueHeads:   4,
		AttnOutputGate:        true,
		FullAttentionInterval: 4,
		NormGain1p:            true,
	}
}

func TestQwen35MetalForwardSequenceReceiptDefaultTransferBytesAreZero(t *testing.T) {
	s := NewSynthetic(qwen35HybridQ4KTestCfg()).NewSession()
	receipt := s.Qwen35MetalForwardSequenceReceipt()
	if receipt.Available || receipt.HostUploadBytes != 0 || receipt.HostReadbackBytes != 0 {
		t.Fatalf("default Metal sequence receipt = %+v, want unavailable with zero transfer bytes", receipt)
	}
}

func fillQ4KMajority(t *testing.T, m *Model, cfg Config) {
	t.Helper()
	projs := [][2]any{}
	nKVhd := cfg.NumKVHeads * cfg.HeadDim
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		projs = append(projs,
			[2]any{p + "mlp.gate_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.up_proj.weight", cfg.IntermediateSize},
			[2]any{p + "mlp.down_proj.weight", cfg.HiddenSize},
		)
		if !cfg.isLinearAttnLayer(l) {
			projs = append(projs,
				[2]any{p + "self_attn.v_proj.weight", nKVhd},
				[2]any{p + "self_attn.o_proj.weight", cfg.HiddenSize},
			)
		}
	}
	fillQ4KW(t, m, projs, 99)
}

func TestPrefillQwen35HybridQ4KMatchesTokenLoop(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize() // build q8w for the q/k + linear_attn.* minority
	fillQ4KMajority(t, m, cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	ref := m.NewSession()
	ref.Q4K = true
	var refHidden []float32
	for _, id := range prompt {
		refHidden = ref.tokenHiddenQ(id, ref.Cache.Len())
	}
	want := ref.headResident(refHidden)

	got := m.NewSession()
	got.Q4K = true
	gotLogits := got.Prefill(prompt)

	assertQuantLogitsClose(t, "hybrid q4k batched prefill logits", want, gotLogits)
	kTol := prefillQ4KKTol()
	vTol := prefillQ4KVTol()
	assertKVCacheQuantCloseTol(t, "hybrid q4k batched prefill", ref.Cache, got.Cache, kTol, vTol)
	assertLinearAttnCacheQuantClose(t, "hybrid q4k batched prefill", ref.Cache.linear, got.Cache.linear)
}

func TestPrefillQwen35HybridQ4KNoLogitsMatchesState(t *testing.T) {
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	want := m.NewSession()
	want.Q4K = true
	if logits := want.Prefill(prompt); len(logits) != cfg.VocabSize {
		t.Fatalf("Prefill logits len = %d, want %d", len(logits), cfg.VocabSize)
	}

	got := m.NewSession()
	got.Q4K = true
	got.PrefillNoLogits(prompt)

	assertKVCacheQuantClose(t, "hybrid q4k no-logits prefill", want.Cache, got.Cache)
	assertLinearAttnCacheQuantClose(t, "hybrid q4k no-logits prefill", want.Cache.linear, got.Cache.linear)
}

func TestPrefillQwen35HybridQ4KAppendMatchesMonolithic(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	prompt := []int{
		3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
		67, 71, 73, 79, 83, 89, 97,
		101, 103, 107, 109, 113, 127, 131, 137, 139,
	}

	monolithic := m.NewSession()
	monolithic.Q4K = true
	wantLogits := monolithic.Prefill(prompt)
	assertQ4KHybridPrefillMarker(t, monolithic, 1, 0)

	chunked := m.NewSession()
	chunked.Q4K = true
	chunked.PrefillNoLogits(prompt[:16])
	assertQ4KHybridPrefillMarker(t, chunked, 1, 0)
	chunked.PrefillNoLogits(prompt[16:23])
	assertQ4KHybridPrefillMarker(t, chunked, 2, 16)
	gotLogits := chunked.Prefill(prompt[23:])
	assertQ4KHybridPrefillMarker(t, chunked, 3, 23)

	assertQuantLogitsClose(t, "hybrid q4k append logits", wantLogits, gotLogits)
	if got, want := argmax(gotLogits), argmax(wantLogits); got != want {
		t.Fatalf("hybrid q4k append greedy token = %d, want %d", got, want)
	}
	assertKVCacheQuantCloseTol(t, "hybrid q4k append", monolithic.Cache, chunked.Cache, prefillQ4KKTol(), prefillQ4KVTol())
	assertLinearAttnCacheQuantClose(t, "hybrid q4k append", monolithic.Cache.linear, chunked.Cache.linear)
	if got, want := chunked.Cache.Len(), len(prompt); got != want {
		t.Fatalf("chunked cache len = %d, want %d", got, want)
	}
	for pos, got := range chunked.Cache.pos {
		if got != pos {
			t.Fatalf("chunked cache position[%d] = %d, want %d", pos, got, pos)
		}
	}

	unsupportedCfg := cfg
	unsupportedCfg.AttnOutputGate = false
	unsupported := NewSynthetic(unsupportedCfg).NewSession()
	unsupported.Q4K = true
	before := unsupported.Cache.Clone()
	if logits, used := unsupported.tryPrefillQwen35HybridQ4K(prompt[:16], true); used || logits != nil {
		t.Fatalf("unsupported resident geometry = (used=%v, logits=%d), want fail-closed decline", used, len(logits))
	}
	assertQ4KHybridPrefillMarker(t, unsupported, 0, 0)
	assertKVCacheQuantClose(t, "unsupported geometry decline", before, unsupported.Cache)
	assertLinearAttnCacheQuantClose(t, "unsupported geometry decline", before.linear, unsupported.Cache.linear)
}

func assertQ4KHybridPrefillMarker(t *testing.T, s *Session, chunks, base int) {
	t.Helper()
	if s.q4kHybridPrefillChunks != chunks || s.q4kHybridPrefillLastBase != base {
		t.Fatalf("resident q4k hybrid marker = (chunks=%d, base=%d), want (%d, %d)",
			s.q4kHybridPrefillChunks, s.q4kHybridPrefillLastBase, chunks, base)
	}
}

func TestPrefillQwen35HybridQ4KDeterministic(t *testing.T) {
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	s1 := m.NewSession()
	s1.Q4K = true
	l1 := s1.Prefill(prompt)
	s2 := m.NewSession()
	s2.Q4K = true
	l2 := s2.Prefill(prompt)

	assertFloat32BitsEqual(t, "hybrid q4k prefill determinism", l1, l2)
	assertLinearAttnCacheQuantClose(t, "hybrid q4k prefill determinism", s1.Cache.linear, s2.Cache.linear)
}

func TestPrefillQwen35HybridQ4KProfilePrintsHybridSplit(t *testing.T) {
	t.Setenv("FAK_QPROFILE", "1")

	oldStderr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	os.Stderr = w
	writerClosed := false
	defer func() {
		os.Stderr = oldStderr
		if !writerClosed {
			_ = w.Close()
		}
	}()

	out := make(chan string, 1)
	go func() {
		var b strings.Builder
		_, _ = io.Copy(&b, r)
		out <- b.String()
	}()

	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	prompt := []int{3, 7, 11, 5, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61}

	s := m.NewSession()
	s.Q4K = true
	s.Prefill(prompt)

	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	writerClosed = true
	got := <-out
	for _, want := range []string{
		"[metalprof-hybrid P=16]",
		"total=",
		"gemm+roundtrip=",
		"rest(recurrence/attn/norm)=",
		"path=q4k",
		"[metalprof-split P=16]",
		"q4k_metal=",
		"q8_cpu=",
		"q6k=",
		"[metalprof-q4ksplit P=16]",
		"q4k_gpu_compute=",
		"q4k_roundtrip=",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("profile output %q missing %q", got, want)
		}
	}
}
