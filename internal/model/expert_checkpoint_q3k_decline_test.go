package model

import (
	"bytes"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestExpertCheckpointTierStagesQ3K(t *testing.T) {
	const H, E = 256, 4
	nblk := H / qkK
	stride := int64(H * nblk * q3kBlockBytes)

	expertBytes := func(e int) []byte {
		raw := make([]byte, stride)
		for i := range raw {
			raw[i] = byte((e*37 + i*11) & 0xff)
		}
		return raw
	}
	var blob []byte
	for e := 0; e < E; e++ {
		blob = append(blob, expertBytes(e)...)
	}

	tier := NewExpertCheckpointTier(0)
	if err := tier.AddShard(bytes.NewReader(blob), int64(len(blob)), []FusedExpertTensor{{
		Name: "blk.0.ffn_down_exps.weight", Layer: 0, Proj: "down_proj",
		Quant: ExpertCheckpointQ3K, Offset: 0, Experts: E, Rows: H, Cols: H,
	}}); err != nil {
		t.Fatalf("AddShard over a well-formed Q3_K slab: %v", err)
	}

	name := expertName(0, 2, "down_proj.weight")
	ck, ok := tier.staging(name)
	if !ok {
		t.Fatalf("staging declined %s; the Q3_K slab must be admitted", name)
	}
	if ck.dt != compute.Q3_K {
		t.Fatalf("staging dtype = %s, want Q3_K (the verbatim host tensor kind from fak#13149)", ck.dt)
	}
	if ck.bytes != stride {
		t.Fatalf("staging resident bytes = %d, want one expert stride %d", ck.bytes, stride)
	}
	if got := ck.key; got != "kquant-raw:"+name {
		t.Fatalf("staging key = %q, want the kquant-raw ring key for %s", got, name)
	}

	tensor := ck.mk()
	if tensor.Dtype != compute.Q3_K {
		t.Fatalf("staged tensor dtype = %s, want Q3_K", tensor.Dtype)
	}
	hb, ok := tensor.Buf().(compute.HostBuffer)
	if !ok {
		t.Fatal("staged Q3_K tensor is not host-addressable; the CPU reference backend was not used")
	}
	want := expertBytes(2)
	i8 := hb.I8()
	if len(i8) != len(want) {
		t.Fatalf("staged Q3_K byte length = %d, want %d", len(i8), len(want))
	}
	got := make([]byte, len(want))
	for i, v := range i8 {
		got[i] = byte(v)
	}
	if !bytes.Equal(got, want) {
		t.Fatal("staged Q3_K tensor did not carry expert 2's stride bytes verbatim")
	}

	st := tier.Stats()
	if st.Reads != 1 || st.BytesRead != stride {
		t.Fatalf("tier ledger reads=%d bytes=%d, want 1 read / %d bytes", st.Reads, st.BytesRead, stride)
	}
}

func TestExpertCheckpointQ3KMemberGeometry(t *testing.T) {
	if ExpertCheckpointQ4K != 0 || ExpertCheckpointQ5K != 1 || ExpertCheckpointQ6K != 2 || ExpertCheckpointQ2K != 3 {
		t.Fatalf("existing enum values shifted: Q4K=%d Q5K=%d Q6K=%d Q2K=%d, want 0/1/2/3",
			ExpertCheckpointQ4K, ExpertCheckpointQ5K, ExpertCheckpointQ6K, ExpertCheckpointQ2K)
	}
	if ExpertCheckpointQ3K != 4 {
		t.Fatalf("Q3_K enum value = %d, want the next iota after Q2_K (4)", ExpertCheckpointQ3K)
	}
	if got := ExpertCheckpointQ3K.String(); got != "Q3_K" {
		t.Fatalf("Q3_K String() = %q, want Q3_K", got)
	}
	w, b, ok := ExpertCheckpointQ3K.blockGeometry()
	if !ok {
		t.Fatal("Q3_K blockGeometry declined; an admitted member must have geometry")
	}
	if w != qkK || b != q3kBlockBytes {
		t.Fatalf("Q3_K geometry = %d weights / %d bytes, want %d / %d", w, b, qkK, q3kBlockBytes)
	}
}

func TestExpertCheckpointQ3KIsDistinctFromVerbatimKQuants(t *testing.T) {
	if _, _, ok := ExpertCheckpointQ2K.blockGeometry(); !ok {
		t.Fatal("Q2_K geometry must exist")
	}
	q2 := expertCheckpointEntry{quant: ExpertCheckpointQ2K}
	q3 := expertCheckpointEntry{quant: ExpertCheckpointQ3K}
	if q2.dtype() != compute.Q2_K {
		t.Fatalf("Q2_K staging dtype = %s, want Q2_K (verbatim)", q2.dtype())
	}
	if q3.dtype() != compute.Q3_K {
		t.Fatalf("Q3_K staging dtype = %s, want Q3_K (verbatim host tensor, fak#13149)", q3.dtype())
	}
	if q2.halKey("n") != q3.halKey("n") {
		t.Fatalf("Q2_K and Q3_K ring keys differ (%q vs %q); both non-Q4_K arms share the kquant-raw prefix",
			q2.halKey("n"), q3.halKey("n"))
	}
}
