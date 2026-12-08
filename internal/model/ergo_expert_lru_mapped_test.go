package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func ergoQ4KExpertConfig(t *testing.T) Config {
	t.Helper()
	var raw map[string]any
	if err := json.Unmarshal([]byte(ergoTinyConfigJSON), &raw); err != nil {
		t.Fatal(err)
	}
	for k, v := range map[string]any{
		"hidden_size": 256, "num_hidden_layers": 3, "head_dim": 64,
		"first_dense_intermediate_size": 256, "moe_intermediate_size": 256, "shared_expert_intermediate_size": 256,
	} {
		raw[k] = v
	}
	b, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	var cfg Config
	if err := json.Unmarshal(b, &cfg); err != nil {
		t.Fatal(err)
	}
	return cfg
}

type ergoQ4KExpert struct {
	name       string
	layer, e   int
	proj       string
	rows, cols int
	raw        []byte
}

func ergoQ4KExperts(t *testing.T, cfg Config) []ergoQ4KExpert {
	t.Helper()
	H, I := cfg.HiddenSize, cfg.expertIntermediate()
	var out []ergoQ4KExpert
	for _, l := range MoELayerIndices(cfg) {
		for i, proj := range []string{"up_proj", "down_proj"} {
			rows, cols := I, H
			if proj == "down_proj" {
				rows, cols = H, I
			}
			for e := 0; e < cfg.NumExperts; e++ {
				out = append(out, ergoQ4KExpert{
					name: expertName(l, e, proj+".weight"), layer: l, e: e, proj: proj, rows: rows, cols: cols,
					raw: buildRawQ4K(t, rows, cols, 9000+l*100+i*cfg.NumExperts+e),
				})
			}
		}
	}
	return out
}

func ergoQ4KExpertModels(t *testing.T) (ref, streamed *Model, blob []byte, reader *ergoUnreadableShard, tier *ExpertCheckpointTier, experts []ergoQ4KExpert) {
	t.Helper()
	cfg := ergoQ4KExpertConfig(t)
	experts = ergoQ4KExperts(t, cfg)
	ref, streamed = NewSyntheticErgo(cfg), NewSyntheticErgo(cfg)
	ref.q4kw = map[string]*q4kTensor{}
	for _, ex := range experts {
		delete(ref.manifest, ex.name)
		delete(streamed.manifest, ex.name)
		ref.q4kw[ex.name] = &q4kTensor{out: ex.rows, in: ex.cols, nblk: ex.cols / qkK, raw: ex.raw}
	}
	var fused []FusedExpertTensor
	for i := 0; i < len(experts); i += cfg.NumExperts {
		first := experts[i]
		fused = append(fused, FusedExpertTensor{
			Name:  fmt.Sprintf("blk.%d.ffn_%s_exps.weight", first.layer, strings.TrimSuffix(first.proj, "_proj")),
			Layer: first.layer, Proj: first.proj, Arch: "ergo", Quant: ExpertCheckpointQ4K,
			Offset: int64(len(blob)), Experts: cfg.NumExperts, Rows: first.rows, Cols: first.cols,
		})
		for _, ex := range experts[i : i+cfg.NumExperts] {
			blob = append(blob, ex.raw...)
		}
	}
	reader = &ergoUnreadableShard{}
	tier = NewExpertCheckpointTier(0)
	if err := tier.AddShardData(reader, int64(len(blob)), blob, fused); err != nil {
		t.Fatal(err)
	}
	streamed.SetExpertCheckpoint(tier)
	return ref, streamed, blob, reader, tier, experts
}

type ergoUnreadableShard struct{ reads int }

func (r *ergoUnreadableShard) ReadAt([]byte, int64) (int, error) {
	r.reads++
	return 0, errors.New("routed experts must be served from the mapping")
}

func ergoGreedyRun(s *Session, prompt []int, steps int) ([][]float32, []int) {
	logits := s.Prefill(prompt)
	all := [][]float32{logits}
	var ids []int
	for i := 0; i < steps; i++ {
		id := 0
		for j, v := range logits {
			if v > logits[id] {
				id = j
			}
		}
		ids = append(ids, id)
		logits = s.Step(id)
		all = append(all, logits)
	}
	return all, ids
}

// fak-test:runtime fast est=3s
func TestErgoExpertLRUServesRoutedExpertsFromFileMappingWithoutCopying(t *testing.T) {
	ref, streamed, blob, reader, tier, experts := ergoQ4KExpertModels(t)
	cfg := ref.Cfg
	prompt := []int{1, 7, 3, 12, 5}
	const slots, steps = 3, 6

	want, wantIDs := ergoGreedyRun(ref.NewSession(), prompt, steps)

	residentLRU := ref.NewSession()
	if err := residentLRU.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
		t.Fatal(err)
	}
	viaResident, _ := ergoGreedyRun(residentLRU, prompt, steps)

	s := streamed.NewSession()
	if err := s.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
		t.Fatal(err)
	}
	got, gotIDs := ergoGreedyRun(s, prompt, steps)

	for i := range wantIDs {
		if gotIDs[i] != wantIDs[i] {
			t.Fatalf("mapped LRU greedy %v, resident reference %v", gotIDs, wantIDs)
		}
	}
	for step := range want {
		scale := 0.0
		for _, v := range want[step] {
			scale = math.Max(scale, math.Abs(float64(v)))
		}
		for j := range want[step] {
			if d := math.Abs(float64(got[step][j] - want[step][j])); d > 1e-3*scale+1e-4 {
				t.Fatalf("step %d logit %d: mapped LRU %v, resident reference %v", step, j, got[step][j], want[step][j])
			}
			if got[step][j] != viaResident[step][j] {
				t.Fatalf("step %d logit %d: mapped LRU %v != resident-source LRU %v", step, j, got[step][j], viaResident[step][j])
			}
		}
	}

	st, ok := s.ErgoExpertLRU()
	if !ok {
		t.Fatal("LRU not attached")
	}
	var routed int64
	for _, ex := range experts {
		routed += int64(len(ex.raw))
	}
	if st.MappedSourceBytes != routed || st.ResidentSourceBytes != 0 || st.PinnedCopyBytes != 0 {
		t.Fatalf("source accounting %+v, want all %d routed bytes mapped", st, routed)
	}
	moe := int64(len(MoELayerIndices(cfg)))
	pair := int64(len(experts[0].raw) + len(experts[cfg.NumExperts].raw))
	if st.VRAMSlotBytes != moe*slots*pair || st.VRAMSlotBytes >= routed {
		t.Fatalf("slot staging %d B, want %d B and below the %d routed bytes", st.VRAMSlotBytes, moe*slots*pair, routed)
	}
	if st.Refills == 0 || st.Fallbacks != 0 {
		t.Fatalf("stats %+v: want refills through eviction and no fallbacks", st)
	}
	if reader.reads != 0 {
		t.Fatalf("%d shard ReadAt calls copied routed experts", reader.reads)
	}
	if ts := tier.Stats(); ts.BytesRead != 0 || ts.ResidentBytes != 0 || ts.PeakBytes != 0 {
		t.Fatalf("checkpoint tier materialized experts: %+v", ts)
	}
	lo := uintptr(unsafe.Pointer(&blob[0]))
	hi := lo + uintptr(len(blob))
	for _, proj := range []*ergoExpertProj{s.ergoLRU.up, s.ergoLRU.down} {
		for _, l := range MoELayerIndices(cfg) {
			entries, err := proj.group(l).b.LayerEntries(l)
			if err != nil {
				t.Fatal(err)
			}
			for e, entry := range entries {
				if entry.Resident {
					continue
				}
				hb, ok := entry.Backing.Buf().(compute.HostBuffer)
				if !ok || len(hb.I8()) == 0 {
					t.Fatalf("layer %d expert %d: host source is not a host buffer", l, e)
				}
				if p := uintptr(unsafe.Pointer(&hb.I8()[0])); p < lo || p >= hi {
					t.Fatalf("layer %d expert %d: host source %#x outside the shard mapping [%#x,%#x)", l, e, p, lo, hi)
				}
			}
		}
	}
}

// fak-test:runtime fast est=1s
func TestErgoExpertLRURefusesUnmappedStreamedExperts(t *testing.T) {
	_, streamed, blob, _, _, _ := ergoQ4KExpertModels(t)
	cfg := streamed.Cfg
	var fused []FusedExpertTensor
	for _, mt := range streamed.expertCheckpoint.shards[0].tensors {
		layer, proj := -1, ""
		for _, l := range MoELayerIndices(cfg) {
			for _, p := range []string{"up", "down"} {
				if mt.desc.Name == fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, p) {
					layer, proj = l, p+"_proj"
				}
			}
		}
		fused = append(fused, FusedExpertTensor{Name: mt.desc.Name, Layer: layer, Proj: proj, Arch: "ergo", Quant: ExpertCheckpointQ4K,
			Offset: mt.desc.Offset, Experts: mt.desc.Experts, Rows: mt.desc.Rows, Cols: mt.desc.Cols})
	}
	unmapped := NewExpertCheckpointTier(0)
	if err := unmapped.AddShard(&ergoUnreadableShard{}, int64(len(blob)), fused); err != nil {
		t.Fatal(err)
	}
	streamed.SetExpertCheckpoint(unmapped)
	err := streamed.NewSession().AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: 3})
	if err == nil || !strings.Contains(err.Error(), "FAK_GGUF_MMAP") {
		t.Fatalf("unmapped streamed experts: err %v, want a refusal naming FAK_GGUF_MMAP", err)
	}
}

// fak-test:runtime fast est=1s
func TestErgoExpertLRUCountsNonF32ActivationFallback(t *testing.T) {
	ref, _, _, _, _, _ := ergoQ4KExpertModels(t)
	s := ref.NewSession()
	if err := s.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: 3}); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, ref.Cfg.HiddenSize)
	for i := range x {
		x[i] = float32(i%5) * 0.1
	}
	q8 := sessionQ8Kernel{s}
	if _, _, ok := ergoLRUFor(q8, q8.prep(x)); ok {
		t.Fatal("non-f32 activations took the LRU path")
	}
	if _, _, ok := ergoLRUFor(splitKernel{host: sessionResidentKernel{s}, device: sessionResidentKernel{s}}, x); ok {
		t.Fatal("split expert kernel took the LRU path")
	}
	st, _ := s.ErgoExpertLRU()
	if st.Fallbacks != 2 || !strings.Contains(st.LastFallback, "split") {
		t.Fatalf("fallback stats %+v, want 2 counted fallbacks", st)
	}
	if lru, got, ok := ergoLRUFor(sessionResidentKernel{s}, x); !ok || lru != s.ergoLRU || &got[0] != &x[0] {
		t.Fatal("f32 activations did not take the LRU path")
	}
	if st, _ := s.ErgoExpertLRU(); st.Fallbacks != 2 {
		t.Fatalf("f32 activations counted a fallback: %+v", st)
	}
}
