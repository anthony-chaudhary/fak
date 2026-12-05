package model

import "testing"

func regionSet(t *testing.T, m *Model) map[*byte]int {
	t.Helper()
	out := make(map[*byte]int)
	for _, r := range m.residentDecodeRegions() {
		if len(r) == 0 {
			t.Fatalf("residentDecodeRegions returned an empty region: mbind would be called on nothing")
		}
		out[&r[0]]++
	}
	return out
}

func q4kSlab(n int) *q4kTensor {
	return &q4kTensor{out: 1, in: qkK, nblk: 1, raw: make([]byte, n)}
}

func kquantSlab(n int) *kQuantTensor {
	return &kQuantTensor{out: 1, in: qkK, nblk: 1, kind: kindQ6K, raw: make([]byte, n)}
}

func TestResidentDecodeRegionsCoversEveryStreamedRawStore(t *testing.T) {
	q4k := q4kSlab(128)
	kq := kquantSlab(64)
	m := &Model{
		q4kw: map[string]*q4kTensor{"model.layers.0.mlp.gate_proj.weight": q4k},
		kqw:  map[string]*kQuantTensor{"model.layers.0.mlp.down_proj.weight": kq},
	}

	got := regionSet(t, m)
	if got[&q4k.raw[0]] != 1 {
		t.Errorf("resident Q4_K slab placed %d times, want exactly 1", got[&q4k.raw[0]])
	}
	if got[&kq.raw[0]] != 1 {
		t.Errorf("resident k-quant (Q6_K) slab placed %d times, want exactly 1: the q4_k_m "+
			"Q5_K/Q6_K minority is streamed by kQuantMatRows on the same decode path, so "+
			"leaving it out keeps those bytes on the loader's first-touch NUMA node", got[&kq.raw[0]])
	}
	if len(got) != 2 {
		t.Errorf("collected %d distinct regions, want 2 (one per resident raw store)", len(got))
	}
}

func TestResidentDecodeRegionsPlacesAliasedHeadOnce(t *testing.T) {
	head := q4kSlab(96)
	other := q4kSlab(32)
	m := &Model{
		q4kw:    map[string]*q4kTensor{"lm_head.weight": head, "model.layers.0.mlp.up_proj.weight": other},
		q4khead: head,
	}

	got := regionSet(t, m)
	if got[&head.raw[0]] != 1 {
		t.Errorf("aliased lm_head slab placed %d times, want exactly 1", got[&head.raw[0]])
	}
	if len(got) != 2 {
		t.Errorf("collected %d distinct regions, want 2 (aliased head must not double-count)", len(got))
	}
}

func TestResidentDecodeRegionsSkipsUnbackedTensors(t *testing.T) {
	live := q4kSlab(48)
	m := &Model{
		q4kw: map[string]*q4kTensor{
			"live":   live,
			"nil":    nil,
			"freed":  {out: 1, in: qkK, nblk: 1, raw: nil},
			"empty":  {out: 1, in: qkK, nblk: 1, raw: []byte{}},
			"nilraw": {out: 1, in: qkK, nblk: 1},
		},
		kqw: map[string]*kQuantTensor{
			"kq-nil":   nil,
			"kq-freed": {out: 1, in: qkK, nblk: 1, kind: kindQ6K, raw: nil},
		},
	}

	regions := m.residentDecodeRegions()
	if len(regions) != 1 {
		t.Fatalf("collected %d regions, want 1: only the live slab is backed", len(regions))
	}
	if &regions[0][0] != &live.raw[0] {
		t.Errorf("collected region is not the live slab")
	}
}

func TestResidentDecodeRegionsEmptyModel(t *testing.T) {
	if regions := (&Model{}).residentDecodeRegions(); len(regions) != 0 {
		t.Errorf("empty model collected %d regions, want 0", len(regions))
	}
}

func TestNUMAInterleaveLabelUnrunBeforeApply(t *testing.T) {
	m := &Model{}
	if got := m.NUMAInterleaveLabel(); got != "interleave=unrun" {
		t.Errorf("NUMAInterleaveLabel() before apply = %q, want %q", got, "interleave=unrun")
	}

	applied := m.ApplyDecodeNUMAInterleave()
	if applied == "" {
		t.Fatal("ApplyDecodeNUMAInterleave returned an empty label; the placement decision must always be reportable")
	}
	if applied == "interleave=unrun" {
		t.Error("ApplyDecodeNUMAInterleave cached the unrun sentinel; a run must record a real verdict")
	}
	if got := m.NUMAInterleaveLabel(); got != applied {
		t.Errorf("NUMAInterleaveLabel() = %q after apply returned %q; the cached verdict must match", got, applied)
	}
}
