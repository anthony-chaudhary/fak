package model

import (
	"bytes"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// fak-test:runtime fast est=50ms lane=default
func TestExpertCheckpointTierCrossShardFaultReturnsOwningShardBytes(t *testing.T) {
	const E, H = 4, 256
	downStride := int64(H * (H / qkK) * q3kBlockBytes)
	gateStride := int64(H * (H / qkK) * q2kBlockBytes)

	patterned := func(n, salt int) []byte {
		b := make([]byte, n)
		per := n / E
		for i := range b {
			b[i] = byte((salt*197 + (i/per)*131 + i*7 + 17) & 0xff)
		}
		return b
	}
	downSlab := patterned(int(downStride)*E, 1)
	gateSlab := patterned(int(gateStride)*E, 2)
	upSlab := patterned(int(gateStride)*E, 3)

	var shardB []byte
	shardB = append(shardB, gateSlab...)
	shardB = append(shardB, upSlab...)

	tier := NewExpertCheckpointTier(0) // stream-through: no host retention
	if err := tier.AddShard(bytes.NewReader(downSlab), int64(len(downSlab)), []FusedExpertTensor{{
		Name: "blk.0.ffn_down_exps.weight", Layer: 0, Proj: "down_proj", Arch: "deepseek41",
		Quant: ExpertCheckpointQ3K, Offset: 0, Experts: E, Rows: H, Cols: H,
	}}); err != nil {
		t.Fatalf("AddShard (down shard): %v", err)
	}
	if err := tier.AddShard(bytes.NewReader(shardB), int64(len(shardB)), []FusedExpertTensor{
		{Name: "blk.0.ffn_gate_exps.weight", Layer: 0, Proj: "gate_proj", Arch: "deepseek41",
			Quant: ExpertCheckpointQ2K, Offset: 0, Experts: E, Rows: H, Cols: H},
		{Name: "blk.0.ffn_up_exps.weight", Layer: 0, Proj: "up_proj", Arch: "deepseek41",
			Quant: ExpertCheckpointQ2K, Offset: int64(len(gateSlab)), Experts: E, Rows: H, Cols: H},
	}); err != nil {
		t.Fatalf("AddShard (gate/up shard): %v", err)
	}

	type want struct {
		leaf   string
		suffix string
		slab   []byte
		stride int64
		dt     compute.Dtype
	}
	wants := []want{
		{"w1", "gate_proj.weight", gateSlab, gateStride, compute.Q2_K},
		{"w3", "up_proj.weight", upSlab, gateStride, compute.Q2_K},
		{"w2", "down_proj.weight", downSlab, downStride, compute.Q3_K},
	}
	for e := 0; e < E; e++ {
		for _, w := range wants {
			name := expertNameArch("deepseek41", 0, e, w.suffix)
			ck, ok := tier.staging(name)
			if !ok {
				t.Fatalf("staging declined %s; the cross-shard index lost a leaf", name)
			}
			if ck.dt != w.dt {
				t.Fatalf("%s: staging dtype = %s, want %s", name, ck.dt, w.dt)
			}
			if ck.bytes != w.stride {
				t.Fatalf("%s: staging bytes = %d, want one expert stride %d", name, ck.bytes, w.stride)
			}
			hb, ok := ck.mk().Buf().(compute.HostBuffer)
			if !ok {
				t.Fatalf("%s: staged tensor is not host-addressable", name)
			}
			i8 := hb.I8()
			want := w.slab[e*int(w.stride) : (e+1)*int(w.stride)]
			if len(i8) != len(want) {
				t.Fatalf("%s: staged %d bytes, want %d", name, len(i8), len(want))
				continue
			}
			got := make([]byte, len(i8))
			for i, v := range i8 {
				got[i] = byte(v)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("%s: faulted bytes are not this expert's slice of the shard that owns %s", name, w.suffix)
			}
		}
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestExpertCheckpointTierCrossShardPrefetchHandsOffOwningShardBytes(t *testing.T) {
	const E, H = 4, 256
	downStride := int64(H * (H / qkK) * q3kBlockBytes)
	gateStride := int64(H * (H / qkK) * q2kBlockBytes)
	patterned := func(n, salt int) []byte {
		b := make([]byte, n)
		per := n / E
		for i := range b {
			b[i] = byte((salt*197 + (i/per)*131 + i*7 + 17) & 0xff)
		}
		return b
	}
	downSlab := patterned(int(downStride)*E, 11)
	gateSlab := patterned(int(gateStride)*E, 12)
	upSlab := patterned(int(gateStride)*E, 13)

	var shardB []byte
	shardB = append(shardB, gateSlab...)
	shardB = append(shardB, upSlab...)

	tier := NewExpertCheckpointTier(0)
	if err := tier.AddShard(bytes.NewReader(downSlab), int64(len(downSlab)), []FusedExpertTensor{{
		Name: "blk.0.ffn_down_exps.weight", Layer: 0, Proj: "down_proj", Arch: "deepseek41",
		Quant: ExpertCheckpointQ3K, Offset: 0, Experts: E, Rows: H, Cols: H,
	}}); err != nil {
		t.Fatalf("AddShard (down shard): %v", err)
	}
	if err := tier.AddShard(bytes.NewReader(shardB), int64(len(shardB)), []FusedExpertTensor{
		{Name: "blk.0.ffn_gate_exps.weight", Layer: 0, Proj: "gate_proj", Arch: "deepseek41",
			Quant: ExpertCheckpointQ2K, Offset: 0, Experts: E, Rows: H, Cols: H},
		{Name: "blk.0.ffn_up_exps.weight", Layer: 0, Proj: "up_proj", Arch: "deepseek41",
			Quant: ExpertCheckpointQ2K, Offset: int64(len(gateSlab)), Experts: E, Rows: H, Cols: H},
	}); err != nil {
		t.Fatalf("AddShard (gate/up shard): %v", err)
	}

	names := make([]string, 0, E*3)
	for e := 0; e < E; e++ {
		for _, suffix := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
			names = append(names, expertNameArch("deepseek41", 0, e, suffix))
		}
	}
	started, join := tier.prefetchJoined(names)
	if started != len(names) {
		t.Fatalf("Prefetch started %d reads, want %d (every indexed leaf)", started, len(names))
	}
	join()

	for e := 0; e < E; e++ {
		cases := []struct {
			suffix string
			slab   []byte
			stride int64
		}{
			{"gate_proj.weight", gateSlab, gateStride},
			{"up_proj.weight", upSlab, gateStride},
			{"down_proj.weight", downSlab, downStride},
		}
		for _, c := range cases {
			name := expertNameArch("deepseek41", 0, e, c.suffix)
			w, err := tier.fault(name)
			if err != nil {
				t.Fatalf("fault(%s): %v", name, err)
			}
			var raw []byte
			if w.q4 != nil {
				raw = w.q4.raw
			} else if w.kq != nil {
				raw = w.kq.raw
			}
			want := c.slab[e*int(c.stride) : (e+1)*int(c.stride)]
			if !bytes.Equal(raw, want) {
				t.Errorf("%s: prefetched handoff does not carry this expert's bytes from the owning shard", name)
			}
		}
	}
}
