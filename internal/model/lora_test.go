package model

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func loraTestCfg() Config {
	return Config{
		HiddenSize: 32, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8,
		IntermediateSize: 64, VocabSize: 97, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true, EOSTokenID: -1,
	}
}

func lcgFill(n int, seed uint64, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		seed = seed*6364136223846793005 + 1442695040888963407
		u := float32(seed>>40) / float32(1<<24)
		out[i] = (u*2 - 1) * scale
	}
	return out
}

func loraMaxAbsDiff(a, b []float32) float32 {
	var m float32
	for i := range a {
		d := a[i] - b[i]
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

func newTestAdapter(bundle, target string, out, in, rank int, alpha float64, seed uint64) *LoRAAdapter {
	return &LoRAAdapter{
		Adapter: bundle, Target: target,
		In: in, Out: out, Rank: rank, Alpha: alpha,
		A: lcgFill(rank*in, seed, 0.1),
		B: lcgFill(out*rank, seed^0xabcdef, 0.1),
	}
}

func TestLoRAAdapterDeltaMatchesMerge(t *testing.T) {
	const out, in, rank = 48, 40, 6
	w := lcgFill(out*in, 1, 0.1)
	x := lcgFill(in, 2, 1.0)
	a := newTestAdapter("b", "model.layers.0.self_attn.q_proj.weight", out, in, rank, 12, 7)

	dynamic := matRows(w, x, out, in)
	delta := a.Delta(x)
	for o := range dynamic {
		dynamic[o] += delta[o]
	}

	wm := append([]float32(nil), w...)
	if err := a.MergeInto(wm); err != nil {
		t.Fatalf("MergeInto: %v", err)
	}
	merged := matRows(wm, x, out, in)

	if d := loraMaxAbsDiff(dynamic, merged); d > 1e-4 {
		t.Fatalf("dynamic apply vs merged weight diverge: max|Δ|=%g (>1e-4)", d)
	}
	base := matRows(w, x, out, in)
	if loraMaxAbsDiff(base, merged) < 1e-6 {
		t.Fatalf("adapter is a no-op; witness would be vacuous")
	}
}

func TestLoRASetComposeAndSwitch(t *testing.T) {
	const out, in, rank = 32, 32, 4
	target := "model.layers.0.self_attn.q_proj.weight"
	x := lcgFill(in, 3, 1.0)
	a1 := newTestAdapter("math", target, out, in, rank, 8, 11)
	a2 := newTestAdapter("code", target, out, in, rank, 8, 13)

	set := NewLoRASet()
	if err := set.Add(a1); err != nil {
		t.Fatal(err)
	}
	if err := set.Add(a2); err != nil {
		t.Fatal(err)
	}

	d1 := a1.Delta(x)
	d2 := a2.Delta(x)
	want := make([]float32, out)
	for o := range want {
		want[o] = d1[o] + d2[o]
	}
	both := set.Delta(target, x)
	if d := loraMaxAbsDiff(both, want); d > 1e-5 {
		t.Fatalf("composed delta != sum of adapters: max|Δ|=%g", d)
	}

	set.Deactivate("code")
	if set.IsActive("code") {
		t.Fatal("code should be inactive after Deactivate")
	}
	only := set.Delta(target, x)
	if d := loraMaxAbsDiff(only, d1); d > 1e-6 {
		t.Fatalf("after switching off code, delta != math alone: max|Δ|=%g", d)
	}

	set.Deactivate("math")
	if set.Delta(target, x) != nil {
		t.Fatal("delta should be nil when no bundle is active")
	}
	if len(set.Targets()) != 0 {
		t.Fatalf("no active targets expected, got %v", set.Targets())
	}

	set.Activate("code")
	if d := loraMaxAbsDiff(set.Delta(target, x), d2); d > 1e-6 {
		t.Fatalf("reactivated code delta wrong: max|Δ|=%g", d)
	}
}

func TestLoRAOverheadWithinBudget(t *testing.T) {
	typical := &LoRAAdapter{In: 2048, Out: 2048, Rank: 16}
	if of := typical.OverheadFraction(); of >= 0.05 {
		t.Fatalf("rank-16 dynamic overhead %.4f should be < 5%%", of)
	}
	fat := &LoRAAdapter{In: 2048, Out: 2048, Rank: 128}
	if of := fat.OverheadFraction(); of < 0.05 {
		t.Fatalf("rank-128 dynamic overhead %.4f should exceed 5%% (metric must discriminate)", of)
	}
}

func TestMergeLoRAChangesForward(t *testing.T) {
	cfg := loraTestCfg()
	ids := []int{1, 5, 9, 2}
	target := "model.layers.0.self_attn.q_proj.weight"

	base := NewSynthetic(cfg).Forward(ids)

	m := NewSynthetic(cfg)
	if err := m.MergeLoRA(nil); err != nil {
		t.Fatalf("MergeLoRA(nil): %v", err)
	}
	if err := m.MergeLoRA(NewLoRASet()); err != nil {
		t.Fatalf("MergeLoRA(empty): %v", err)
	}
	noop := m.Forward(ids)
	for p := 0; p < base.Seq; p++ {
		assertFloat32BitsEqual(t, "nil/empty merge invariance pos "+itoa(p), noop.Logits[p], base.Logits[p])
	}

	set := NewLoRASet()
	if err := set.Add(newTestAdapter("math", target, 32, 32, 4, 8, 21)); err != nil {
		t.Fatal(err)
	}
	merged := NewSynthetic(cfg)
	if err := merged.MergeLoRA(set); err != nil {
		t.Fatalf("MergeLoRA: %v", err)
	}
	got := merged.Forward(ids)
	moved := false
	for p := 0; p < base.Seq; p++ {
		if loraMaxAbsDiff(got.Logits[p], base.Logits[p]) > 1e-5 {
			moved = true
		}
	}
	if !moved {
		t.Fatal("merged adapter did not change the forward logits — it never reached decode")
	}

	ref := NewSynthetic(cfg)
	if err := newTestAdapter("math", target, 32, 32, 4, 8, 21).MergeInto(ref.tensor(target)); err != nil {
		t.Fatal(err)
	}
	refOut := ref.Forward(ids)
	for p := 0; p < base.Seq; p++ {
		assertFloat32BitsEqual(t, "model-merge == weight-merge pos "+itoa(p), got.Logits[p], refOut.Logits[p])
	}
}

func TestMergeLoRAMissingTargetErrors(t *testing.T) {
	set := NewLoRASet()
	if err := set.Add(newTestAdapter("x", "model.layers.0.nonexistent.weight", 8, 8, 2, 4, 1)); err != nil {
		t.Fatal(err)
	}
	if err := NewSynthetic(loraTestCfg()).MergeLoRA(set); err == nil {
		t.Fatal("expected an error merging an adapter whose target weight is absent")
	}
}

func TestLoadLoRAAdapterFromDisk(t *testing.T) {
	dir := t.TempDir()
	const out, in, rank = 32, 32, 4
	alpha := 8.0
	target := "model.layers.0.self_attn.q_proj.weight"
	aMat := lcgFill(rank*in, 31, 0.1)
	bMat := lcgFill(out*rank, 37, 0.1)

	cfg := LoRAConfig{R: rank, Alpha: alpha, TargetModules: []string{"q_proj"}, PeftType: "LORA"}
	cfgBytes, _ := json.Marshal(cfg)
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), cfgBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	writeSafetensors(t, filepath.Join(dir, "adapter_model.safetensors"), []NamedTensorF32{
		{Name: "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", Shape: []int{rank, in}, Data: aMat},
		{Name: "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", Shape: []int{out, rank}, Data: bMat},
	})

	set, err := LoadLoRAAdapter(dir)
	if err != nil {
		t.Fatalf("LoadLoRAAdapter: %v", err)
	}
	if got := set.Bundles(); len(got) != 1 || got[0] != filepath.Base(dir) {
		t.Fatalf("bundles = %v, want [%s]", got, filepath.Base(dir))
	}
	if got := set.Targets(); len(got) != 1 || got[0] != target {
		t.Fatalf("targets = %v, want [%s]", got, target)
	}

	x := lcgFill(in, 41, 1.0)
	want := (&LoRAAdapter{In: in, Out: out, Rank: rank, Alpha: alpha, A: aMat, B: bMat}).Delta(x)
	got := set.Delta(target, x)
	if d := loraMaxAbsDiff(got, want); d > 1e-6 {
		t.Fatalf("loaded adapter delta != reference: max|Δ|=%g", d)
	}
}

func TestResidentMatRowsLoRADecodeApply(t *testing.T) {
	cfg := loraTestCfg()
	m := NewSynthetic(cfg)
	name := "model.layers.0.self_attn.q_proj.weight"
	const out, in = 32, 32
	x := lcgFill(in, 5, 1.0)

	base := m.residentMatRows(name, x, out, in)
	bare := matRows(m.tensor(name), x, out, in)
	assertFloat32BitsEqual(t, "unadapted resident read == bare matvec", base, bare)

	set := NewLoRASet()
	if err := set.Add(newTestAdapter("math", name, out, in, 4, 8, 99)); err != nil {
		t.Fatal(err)
	}
	m.SetLoRA(set)
	got := m.residentMatRows(name, x, out, in)
	want := append([]float32(nil), base...)
	d := set.Delta(name, x)
	for o := range want {
		want[o] += d[o]
	}
	if diff := loraMaxAbsDiff(got, want); diff > 1e-5 {
		t.Fatalf("decode-time LoRA apply wrong: max|Δ|=%g", diff)
	}
	if loraMaxAbsDiff(got, base) < 1e-6 {
		t.Fatal("adapter did not change the projection output")
	}

	other := "model.layers.1.self_attn.q_proj.weight"
	otherBase := matRows(m.tensor(other), x, out, in)
	assertFloat32BitsEqual(t, "untargeted projection unchanged with set installed",
		m.residentMatRows(other, x, out, in), otherBase)

	m.ClearLoRA()
	assertFloat32BitsEqual(t, "ClearLoRA restores bare matvec", m.residentMatRows(name, x, out, in), bare)
}

func writeSafetensors(t *testing.T, path string, tensors []NamedTensorF32) {
	t.Helper()
	type entry struct {
		Dtype       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets []int  `json:"data_offsets"`
	}
	hdr := map[string]entry{}
	var data []byte
	for _, tn := range tensors {
		start := len(data)
		buf := make([]byte, len(tn.Data)*4)
		for i, v := range tn.Data {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		data = append(data, buf...)
		hdr[tn.Name] = entry{Dtype: "F32", Shape: tn.Shape, DataOffsets: []int{start, len(data)}}
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	var out []byte
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
	out = append(out, lenBuf[:]...)
	out = append(out, hdrBytes...)
	out = append(out, data...)
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
}
