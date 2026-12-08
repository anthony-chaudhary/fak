package model

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type ergoMixedQuant struct {
	kind  kQuantKind
	ckpt  ExpertCheckpointQuant
	dtype compute.Dtype
}

func ergoFiniteIQRaw(q ergoMixedQuant, rows, cols int, seed int64) []byte {
	blocks := rows * cols / qkK
	bb := q.kind.blockBytes()
	raw := make([]byte, blocks*bb)
	r := rand.New(rand.NewSource(seed))
	_, _ = r.Read(raw)
	for b := 0; b < blocks; b++ {
		blk := raw[b*bb : (b+1)*bb]
		switch q.kind {
		case kindIQ2XXS:
			binary.LittleEndian.PutUint16(blk, 0x2000)
		case kindIQ1M:
			sc := blk[bb-8:]
			for i := 0; i < 4; i++ {
				w := binary.LittleEndian.Uint16(sc[2*i:]) & 0x0fff
				if i == 1 {
					w |= 0x2000
				}
				binary.LittleEndian.PutUint16(sc[2*i:], w)
			}
		}
	}
	return raw
}

// fak-test:runtime fast est=3s
func TestErgoExpertLRUBindsPerLayerMixedIQ2XXSAndIQ1MExperts(t *testing.T) {
	cfg := ergoQ4KExpertConfig(t)
	layers := MoELayerIndices(cfg)
	if len(layers) < 2 {
		t.Fatalf("fixture has %d MoE layers, want at least 2 to mix quant types", len(layers))
	}
	quants := []ergoMixedQuant{
		{kind: kindIQ1M, ckpt: ExpertCheckpointIQ1M, dtype: compute.IQ1_M},
		{kind: kindIQ2XXS, ckpt: ExpertCheckpointIQ2XXS, dtype: compute.IQ2_XXS},
	}
	if quants[1].kind.blockBytes() <= quants[0].kind.blockBytes() {
		t.Fatalf("layer 1 quant %d B/block must be wider than layer 0 %d B/block", quants[1].kind.blockBytes(), quants[0].kind.blockBytes())
	}
	H, I := cfg.HiddenSize, cfg.expertIntermediate()
	ref, streamed := NewSyntheticErgo(cfg), NewSyntheticErgo(cfg)
	ref.kqw = map[string]*kQuantTensor{}
	var blob []byte
	var fused []FusedExpertTensor
	var routed, wantSlotPair int64
	const slots, steps = 3, 6
	for ord, l := range layers {
		q := quants[ord%len(quants)]
		for pi, proj := range []string{"up_proj", "down_proj"} {
			rows, cols := I, H
			if proj == "down_proj" {
				rows, cols = H, I
			}
			fused = append(fused, FusedExpertTensor{
				Name:  fmt.Sprintf("blk.%d.ffn_%s_exps.weight", l, strings.TrimSuffix(proj, "_proj")),
				Layer: l, Proj: proj, Arch: "ergo", Quant: q.ckpt,
				Offset: int64(len(blob)), Experts: cfg.NumExperts, Rows: rows, Cols: cols,
			})
			for e := 0; e < cfg.NumExperts; e++ {
				name := expertName(l, e, proj+".weight")
				raw := ergoFiniteIQRaw(q, rows, cols, int64(7000+l*100+pi*cfg.NumExperts+e))
				delete(ref.manifest, name)
				delete(streamed.manifest, name)
				ref.kqw[name] = &kQuantTensor{out: rows, in: cols, nblk: cols / qkK, kind: q.kind, raw: raw}
				blob = append(blob, raw...)
				routed += int64(len(raw))
				if e == 0 {
					wantSlotPair += slots * int64(len(raw))
				}
			}
		}
	}
	reader := &ergoUnreadableShard{}
	tier := NewExpertCheckpointTier(0)
	if err := tier.AddShardData(reader, int64(len(blob)), blob, fused); err != nil {
		t.Fatal(err)
	}
	streamed.SetExpertCheckpoint(tier)

	prompt := []int{1, 7, 3, 12, 5}
	want, wantIDs := ergoGreedyRun(ref.NewSession(), prompt, steps)

	s := streamed.NewSession()
	if err := s.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
		t.Fatalf("mixed IQ2_XXS/IQ1_M experts refused: %v", err)
	}
	for _, proj := range []*ergoExpertProj{s.ergoLRU.up, s.ergoLRU.down} {
		if len(proj.groups) != len(quants) {
			t.Fatalf("%d binder groups, want one per quant type (%d)", len(proj.groups), len(quants))
		}
		for ord, l := range layers {
			if got, w := proj.group(l).dt, quants[ord%len(quants)].dtype; got != w {
				t.Fatalf("layer %d bound as %v, want %v", l, got, w)
			}
		}
	}
	got, gotIDs := ergoGreedyRun(s, prompt, steps)
	for i := range wantIDs {
		if gotIDs[i] != wantIDs[i] {
			t.Fatalf("mixed LRU greedy %v, reference %v", gotIDs, wantIDs)
		}
	}
	for step := range want {
		scale := 0.0
		for _, v := range want[step] {
			scale = math.Max(scale, math.Abs(float64(v)))
		}
		for j := range want[step] {
			if math.IsNaN(float64(got[step][j])) {
				t.Fatalf("step %d logit %d is NaN", step, j)
			}
			if d := math.Abs(float64(got[step][j] - want[step][j])); d > 1e-3*scale+1e-4 {
				t.Fatalf("step %d logit %d: mixed LRU %v, reference %v", step, j, got[step][j], want[step][j])
			}
		}
	}
	st, _ := s.ErgoExpertLRU()
	if st.MappedSourceBytes != routed || st.ResidentSourceBytes != 0 {
		t.Fatalf("source accounting %+v, want all %d routed bytes mapped", st, routed)
	}
	if st.VRAMSlotBytes != wantSlotPair {
		t.Fatalf("slot staging %d B, want per-layer sum %d B", st.VRAMSlotBytes, wantSlotPair)
	}
	if st.Refills == 0 || st.Fallbacks != 0 || reader.reads != 0 {
		t.Fatalf("stats %+v reads %d: want refills from the mapping and no fallbacks", st, reader.reads)
	}
	var wantMiss int64
	for _, proj := range []*ergoExpertProj{s.ergoLRU.up, s.ergoLRU.down} {
		for _, g := range proj.groups {
			var q ergoMixedQuant
			for _, c := range quants {
				if c.dtype == g.dt {
					q = c
				}
			}
			wantMiss += g.b.Stats().Refills * int64(H*I/qkK*q.kind.blockBytes())
		}
	}
	if st.MissBytes != wantMiss || st.MissBytes <= st.Refills*int64(H*I/qkK*quants[0].kind.blockBytes()) {
		t.Fatalf("miss bytes %d, want %d counted per refilled expert width (refills %d)", st.MissBytes, wantMiss, st.Refills)
	}
	pair, err := s.ergoExpertSlabBytes()
	if err != nil {
		t.Fatal(err)
	}
	var maxPair int64
	for _, q := range quants {
		maxPair = max(maxPair, int64(2*H*I/qkK*q.kind.blockBytes()))
	}
	if pair != maxPair {
		t.Fatalf("auto sizing pair %d B, want the largest per-layer pair %d B", pair, maxPair)
	}
	binders := []*MoEExpertBinder{}
	for _, proj := range []*ergoExpertProj{s.ergoLRU.up, s.ergoLRU.down} {
		for _, g := range proj.groups {
			binders = append(binders, g.b)
		}
	}
	s.Close()
	if s.ergoLRU != nil {
		t.Fatal("session close left the expert LRU attached")
	}
	for _, b := range binders {
		if !b.closed {
			t.Fatal("session close left an expert binder open")
		}
	}
}
