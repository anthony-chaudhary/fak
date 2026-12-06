package model

import (
	"bytes"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41TestBulkSlab struct {
	bytes int64
	be    compute.Backend
	freed atomic.Int32
}

func (s *v41TestBulkSlab) Bytes() int64 { return s.bytes }

func (s *v41TestBulkSlab) SliceTensor(offset int64, spec BulkWeightSpec) compute.Tensor {
	n := 1
	for _, d := range spec.Shape {
		n *= d
	}
	return compute.NewF32(s.be, spec.Shape, make([]float32, n))
}

func (s *v41TestBulkSlab) Free() {
	s.freed.Add(1)
}

type v41TestBulkBackend struct {
	compute.Backend
	mu    sync.Mutex
	slabs []*v41TestBulkSlab
}

func newV41TestBulkBackend() *v41TestBulkBackend {
	return &v41TestBulkBackend{Backend: compute.Default()}
}

func (b *v41TestBulkBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	return c
}

func (b *v41TestBulkBackend) AllocWeightSlab(bytes int64, site string) (BulkWeightSlab, error) {
	slab := &v41TestBulkSlab{bytes: bytes, be: b.Backend}
	b.mu.Lock()
	b.slabs = append(b.slabs, slab)
	b.mu.Unlock()
	return slab, nil
}

func TestV41PackedShardParallelParity(t *testing.T) {
	cfg := v41TestReducedConfig(t, 1, 2)
	inv, err := DeepSeekV41Inventory(cfg)
	if err != nil {
		t.Fatalf("DeepSeekV41Inventory: %v", err)
	}
	tensors := v41TestInventoryTensors(t, inv)
	path := writeTinySafetensors(t, tensors)

	serialShard, err := OpenV41PackedShard(path, cfg)
	if err != nil {
		t.Fatalf("OpenV41PackedShard: %v", err)
	}
	defer serialShard.Close()

	for _, pcfg := range []ParallelLoadConfig{
		{Concurrency: 2, ChunkSize: 4096, UseDirectIO: false, Fadvise: true},
		{Concurrency: 4, ChunkSize: 4096, UseDirectIO: true, Fadvise: false},
	} {
		parShard, err := OpenV41PackedShardParallel(path, cfg, pcfg)
		if err != nil {
			t.Fatalf("OpenV41PackedShardParallel(%+v): %v", pcfg, err)
		}
		if parShard.Len() != serialShard.Len() {
			parShard.Close()
			t.Fatalf("Len=%d want %d", parShard.Len(), serialShard.Len())
		}
		var refs []V41PackedTensor
		for _, entry := range inv.Entries() {
			ref, err := parShard.Reference(entry.Name)
			if err != nil {
				parShard.Close()
				t.Fatalf("Reference(%s): %v", entry.Name, err)
			}
			refs = append(refs, ref)
		}
		batch, err := parShard.ReadBatchParallel(refs, 0, pcfg)
		if err != nil {
			parShard.Close()
			t.Fatalf("ReadBatchParallel: %v", err)
		}
		for i, ref := range refs {
			wantRef, err := serialShard.Reference(ref.Ref.Name)
			if err != nil {
				parShard.Close()
				t.Fatalf("serial Reference(%s): %v", ref.Ref.Name, err)
			}
			want, err := serialShard.Read(wantRef, 0)
			if err != nil {
				parShard.Close()
				t.Fatalf("serial Read(%s): %v", ref.Ref.Name, err)
			}
			if !bytes.Equal(want, batch[i]) {
				parShard.Close()
				t.Fatalf("ReadBatchParallel(%s) mismatch", ref.Ref.Name)
			}
		}
		parShard.Close()
	}
}

func TestV41PackedShardsMultiShardParallelAndBulkArena(t *testing.T) {
	cfg := v41TestReducedConfig(t, 1, 2)
	inv, err := DeepSeekV41Inventory(cfg)
	if err != nil {
		t.Fatalf("DeepSeekV41Inventory: %v", err)
	}
	all := v41TestInventoryTensors(t, inv)
	part1 := map[string]tinySTTensor{}
	part2 := map[string]tinySTTensor{}
	entries := inv.Entries()
	mid := len(entries) / 2
	for i, e := range entries {
		dst := part1
		if i >= mid {
			dst = part2
		}
		dst[e.Name] = all[e.Name]
		if e.HasScale() {
			dst[e.ScaleName] = all[e.ScaleName]
		}
	}
	p1 := writeTinySafetensors(t, part1)
	p2 := writeTinySafetensors(t, part2)

	pcfg := ParallelLoadConfig{Concurrency: 4, ChunkSize: 4096, UseDirectIO: true}
	shards, err := OpenV41PackedShardsParallel([]string{p1, p2}, cfg, pcfg)
	if err != nil {
		t.Fatalf("OpenV41PackedShardsParallel: %v", err)
	}
	defer func() {
		for _, sh := range shards {
			_ = sh.Close()
		}
	}()
	if len(shards) != 2 || shards[0].Len()+shards[1].Len() != len(entries) {
		t.Fatalf("shards=%d total=%d want %d", len(shards), shards[0].Len()+shards[1].Len(), len(entries))
	}

	var refs []V41PackedTensor
	for _, e := range entries[:mid] {
		ref, err := shards[0].Reference(e.Name)
		if err != nil {
			t.Fatalf("Reference(%s): %v", e.Name, err)
		}
		refs = append(refs, ref)
	}
	m := &Model{}
	be := newV41TestBulkBackend()
	staged, err := shards[0].StageBulkWeights(m, be, refs, pcfg, nil)
	if err != nil {
		t.Fatalf("StageBulkWeights: %v", err)
	}
	if len(staged) != len(refs) {
		t.Fatalf("staged=%d want %d", len(staged), len(refs))
	}
	if len(be.slabs) != 1 {
		t.Fatalf("slabs=%d want 1 coalesced slab", len(be.slabs))
	}
	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	if got := be.slabs[0].freed.Load(); got != 1 {
		t.Fatalf("slab freed=%d want 1", got)
	}
}

func TestV41StaticPreloadOffsetOrderAndBulkArena(t *testing.T) {
	tier := NewExpertCheckpointTier(0)
	tier.mu.Lock()
	tier.index["layer0.e2"] = expertCheckpointEntry{shard: 1, fused: "f0", expert: 2, layer: 0, rows: 4, cols: 4, stride: 64, quant: ExpertCheckpointQ4K}
	tier.index["layer0.e0"] = expertCheckpointEntry{shard: 0, fused: "f0", expert: 0, layer: 0, rows: 4, cols: 4, stride: 64, quant: ExpertCheckpointQ4K}
	tier.index["layer0.e1"] = expertCheckpointEntry{shard: 0, fused: "f0", expert: 1, layer: 0, rows: 4, cols: 4, stride: 64, quant: ExpertCheckpointQ4K}
	tier.mu.Unlock()

	names, total := tier.v41StaticNamesForLayers(map[int]bool{0: true})
	if total != 192 || len(names) != 3 {
		t.Fatalf("names=%v total=%d", names, total)
	}
	if names[0] != "layer0.e0" || names[1] != "layer0.e1" || names[2] != "layer0.e2" {
		t.Fatalf("unexpected shard/expert offset order: %v", names)
	}
}
