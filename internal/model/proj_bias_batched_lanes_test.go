package model

import (
	"math"
	"testing"
)

func projBiasArchConfig() Config {
	return Config{
		HiddenSize: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateSize: 128, VocabSize: 200, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1,
	}
}

func projBiasExtras(cfg Config) map[string][]int {
	H, I := cfg.HiddenSize, cfg.IntermediateSize
	extra := map[string][]int{}
	for l := 0; l < cfg.NumLayers; l++ {
		p := layerPrefix(l)
		extra[p+"self_attn.o_proj.bias"] = []int{H}
		extra[p+"mlp.gate_proj.bias"] = []int{I}
		extra[p+"mlp.up_proj.bias"] = []int{I}
		extra[p+"mlp.down_proj.bias"] = []int{H}
	}
	return extra
}

func newProjBiasModel(t *testing.T, cfg Config) *Model {
	t.Helper()
	extra := projBiasExtras(cfg)
	m := newSyntheticExtra(cfg, extra)
	for name := range extra {
		if !m.has(name) {
			t.Fatalf("%s is absent: the per-token path would skip it too, test is vacuous", name)
		}
		nonZero := false
		for _, v := range m.tensor(name) {
			if v != 0 {
				nonZero = true
				break
			}
		}
		if !nonZero {
			t.Fatalf("%s is all zero: a dropped bias would be undetectable, test is vacuous", name)
		}
	}
	return m
}

func assertProjBiasEqualF32(t *testing.T, what string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: len %d != %d", what, len(want), len(got))
	}
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("%s[%d]: reference %v != batched %v "+
				"(a projection bias the per-token path applies was dropped in the batched lane)",
				what, i, want[i], got[i])
		}
	}
}

func assertProjBiasCaches(t *testing.T, label string, cfg Config, want, got *KVCache) {
	t.Helper()
	if want.Len() != got.Len() {
		t.Fatalf("%s cache len %d != %d", label, want.Len(), got.Len())
	}
	for l := 0; l < cfg.NumLayers; l++ {
		assertProjBiasEqualF32(t, label+" K", want.K[l], got.K[l])
		assertProjBiasEqualF32(t, label+" Kraw", want.Kraw[l], got.Kraw[l])
		assertProjBiasEqualF32(t, label+" V", want.V[l], got.V[l])
	}
	for i := range want.pos {
		if want.pos[i] != got.pos[i] {
			t.Fatalf("%s pos[%d] %d != %d", label, i, want.pos[i], got.pos[i])
		}
	}
}

func projBiasPrompt(vocab, n, salt int) []int {
	p := make([]int, n)
	for i := range p {
		p[i] = (salt*97 + i*1299709 + 17) % vocab
	}
	return p
}

func TestPrefillBatchedProjBias(t *testing.T) {
	cfg := projBiasArchConfig()
	if q8PrefillNeedsTokenLoop(cfg) {
		t.Fatal("premise broken: this config no longer routes to prefillBatched, so the test is vacuous")
	}
	m := newProjBiasModel(t, cfg)

	prompt := projBiasPrompt(cfg.VocabSize, 12, 0)

	ref := m.NewSession()
	var refX []float32
	for _, id := range prompt {
		refX = ref.tokenHidden(id, ref.Cache.Len())
	}
	refLogits := ref.head(refX)

	bat := m.NewSession()
	batLogits := bat.head(bat.prefillBatched(prompt))

	assertProjBiasEqualF32(t, "prefillBatched logits", refLogits, batLogits)
	assertProjBiasCaches(t, "prefillBatched", cfg, ref.Cache, bat.Cache)
}

func TestBatchedDecodeProjBias(t *testing.T) {
	cfg := projBiasArchConfig()
	if !batchDecodeFastPathOK(cfg, false) {
		t.Fatal("premise broken: this config no longer routes to stepBatchF32, so the test is vacuous")
	}
	m := newProjBiasModel(t, cfg)

	V := cfg.VocabSize
	B := 4
	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		prompts[b] = projBiasPrompt(V, 3+b*2, b+1)
	}
	if _, rect := rectangularPrefillLen(prompts); rect {
		t.Fatal("premise broken: prompts are rectangular, so the rect prefill lane would mask the decode lane")
	}

	ref := make([]*Session, B)
	refLogits := make([][]float32, B)
	for b := 0; b < B; b++ {
		ref[b] = m.NewSession()
		refLogits[b] = ref[b].Prefill(prompts[b])
	}
	bs := m.NewBatchSession(B)
	batLogits := bs.PrefillEach(prompts)
	for b := 0; b < B; b++ {
		assertProjBiasEqualF32(t, "shared-prefill user logits", refLogits[b], batLogits[b])
	}

	for s := 0; s < 6; s++ {
		next := make([]int, B)
		for b := 0; b < B; b++ {
			next[b] = (s*53 + b*17 + 1) % V
		}
		for b := 0; b < B; b++ {
			refLogits[b] = ref[b].Step(next[b])
		}
		batLogits = bs.StepBatch(next)
		for b := 0; b < B; b++ {
			assertProjBiasEqualF32(t, "batched-step user logits", refLogits[b], batLogits[b])
		}
	}
	for b := 0; b < B; b++ {
		assertProjBiasCaches(t, "batched-step user", cfg, ref[b].Cache, bs.Seqs[b].Cache)
	}
}

func TestVerifyForwardProjBias(t *testing.T) {
	cfg := projBiasArchConfig()
	m := newProjBiasModel(t, cfg)

	ids := projBiasPrompt(cfg.VocabSize, 5, 3)

	got := m.NewSession()
	if !verifyForwardBatchedOK(got) {
		t.Fatal("premise broken: this session no longer routes to verifyForwardBatched, so the test is vacuous")
	}
	gotLogits := got.VerifyForward(ids, nil, nil)
	if len(gotLogits) != len(ids) {
		t.Fatalf("VerifyForward returned %d rows, want %d", len(gotLogits), len(ids))
	}

	ref := m.NewSession()
	for i, id := range ids {
		assertProjBiasEqualF32(t, "verify chain logits", ref.Step(id), gotLogits[i])
	}
	assertProjBiasCaches(t, "verify chain", cfg, ref.Cache, got.Cache)
}

func TestBatchRectPrefillProjBias(t *testing.T) {
	cfg := projBiasArchConfig()
	if !batchRectFastPathOK(cfg, false) {
		t.Fatal("premise broken: this config no longer routes to prefillEachRectF32, so the test is vacuous")
	}
	m := newProjBiasModel(t, cfg)

	V := cfg.VocabSize
	B, P := 3, 7
	if P > batchRectPrefillMaxTokens {
		t.Fatalf("premise broken: P=%d exceeds the rect-prefill cap %d", P, batchRectPrefillMaxTokens)
	}
	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		prompts[b] = projBiasPrompt(V, P, b+11)
	}
	if _, rect := rectangularPrefillLen(prompts); !rect {
		t.Fatal("premise broken: prompts are not rectangular, so prefillEachRectF32 is never entered")
	}

	ref := make([]*Session, B)
	refLogits := make([][]float32, B)
	for b := 0; b < B; b++ {
		ref[b] = m.NewSession()
		refLogits[b] = ref[b].Prefill(prompts[b])
	}
	bs := m.NewBatchSession(B)
	batLogits := bs.PrefillEach(prompts)
	for b := 0; b < B; b++ {
		assertProjBiasEqualF32(t, "rect-prefill user logits", refLogits[b], batLogits[b])
		assertProjBiasCaches(t, "rect-prefill user", cfg, ref[b].Cache, bs.Seqs[b].Cache)
	}
}

func TestBatchedDecodeQProjBias(t *testing.T) {
	cfg := projBiasArchConfig()
	if !batchDecodeFastPathOK(cfg, true) {
		t.Fatal("premise broken: this config no longer routes to stepBatchQ, so the test is vacuous")
	}
	m := newProjBiasModel(t, cfg)
	m.Quantize()

	V := cfg.VocabSize
	B := 3
	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		prompts[b] = projBiasPrompt(V, 6, b+21)
	}
	next := make([]int, B)
	for b := 0; b < B; b++ {
		next[b] = (b*31 + 5) % V
	}

	newPrefilled := func() *BatchSession {
		bs := m.NewBatchSession(B)
		bs.SetQuant(true)
		bs.PrefillEach(prompts)
		return bs
	}
	withBias := newPrefilled()
	zeroed := newPrefilled()

	got := withBias.StepBatch(next)
	before := make([][]float32, B)
	for b := 0; b < B; b++ {
		before[b] = append([]float32(nil), got[b]...)
	}

	for l := 0; l < cfg.NumLayers; l++ {
		for _, n := range []string{
			"self_attn.o_proj.bias", "mlp.gate_proj.bias", "mlp.up_proj.bias", "mlp.down_proj.bias",
		} {
			clear(m.tensor(layerName(l, n)))
		}
	}
	after := zeroed.StepBatch(next)

	for b := 0; b < B; b++ {
		same := len(before[b]) == len(after[b])
		for i := range before[b] {
			if math.Float32bits(before[b][i]) != math.Float32bits(after[b][i]) {
				same = false
				break
			}
		}
		if same {
			t.Fatalf("Q8 batched decode user %d: zeroing self_attn.o_proj.bias and "+
				"mlp.{gate,up,down}_proj.bias left the logits bit-identical, so this lane "+
				"never reads them — the per-token Q8 decode (quant_forward.go:312/329/330/337) "+
				"and the Q8 rect prefill (batch_prefill.go:291/323/329) both do", b)
		}
	}
}
