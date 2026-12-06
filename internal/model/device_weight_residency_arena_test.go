package model

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type arenaMockSlab struct {
	bytes int64
	freed *int
	owner *arenaMockBackend
}

func (s *arenaMockSlab) Bytes() int64 { return s.bytes }

func (s *arenaMockSlab) SliceTensor(offset int64, spec BulkWeightSpec) compute.Tensor {
	if offset%DefaultWeightArenaAlign != 0 {
		panic("unaligned slice offset")
	}
	return compute.NewF32(s.owner, spec.Shape, make([]float32, spec.ByteLen/4))
}

func (s *arenaMockSlab) Free() {
	*s.freed++
}

type arenaMockBackend struct {
	compute.Backend
	allocCalls int
	freeCalls  int
	failAfter  int
}

func newArenaMockBackend() *arenaMockBackend {
	return &arenaMockBackend{Backend: compute.Default()}
}

func (b *arenaMockBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	return c
}

func (b *arenaMockBackend) AllocWeightSlab(bytes int64, site string) (BulkWeightSlab, error) {
	if b.failAfter > 0 && b.allocCalls >= b.failAfter {
		return nil, errors.New("injected slab oom")
	}
	b.allocCalls++
	return &arenaMockSlab{bytes: bytes, freed: &b.freeCalls, owner: b}, nil
}

func TestBulkWeightArenaAlignmentAndSlabPacking(t *testing.T) {
	specs := []BulkWeightSpec{
		{Key: "w0", ByteLen: 12},
		{Key: "w1", ByteLen: 300},
		{Key: "w2", ByteLen: 512},
	}
	plans := PlanBulkWeightArena(specs, 256, 1024)
	if len(plans) != 2 {
		t.Fatalf("plans = %d, want 2", len(plans))
	}
	if plans[0].TotalBytes != 768 || len(plans[0].Entries) != 2 {
		t.Fatalf("unexpected slab 0: %+v", plans[0])
	}
	if plans[0].Entries[0].Offset != 0 || plans[0].Entries[1].Offset != 256 {
		t.Fatalf("unexpected slab 0 offsets: %+v", plans[0].Entries)
	}
	if plans[1].TotalBytes != 512 || plans[1].Entries[0].Offset != 0 {
		t.Fatalf("unexpected slab 1: %+v", plans[1])
	}
}

func TestStageBulkWeightsSingleSlabAndRefCountedTeardown(t *testing.T) {
	m := &Model{}
	be := newArenaMockBackend()
	specs := []BulkWeightSpec{
		{Key: "layer.0.q", ByteLen: 128, Shape: []int{32}, Dtype: compute.F32, Layout: compute.RowMajor},
		{Key: "layer.0.k", ByteLen: 256, Shape: []int{64}, Dtype: compute.F32, Layout: compute.RowMajor},
		{Key: "layer.0.v", ByteLen: 512, Shape: []int{128}, Dtype: compute.F32, Layout: compute.RowMajor},
	}

	got, err := m.StageBulkWeights(be, specs)
	if err != nil {
		t.Fatalf("StageBulkWeights: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("len(got) = %d, want 3", len(got))
	}
	if be.allocCalls != 1 {
		t.Fatalf("allocCalls = %d, want 1 single slab", be.allocCalls)
	}
	if bytes := m.ResidentDeviceWeightBytes(be); bytes != 128+256+512 {
		t.Fatalf("ResidentDeviceWeightBytes = %d, want %d", bytes, 128+256+512)
	}

	got2, err := m.StageBulkWeights(be, specs[:1])
	if err != nil || len(got2) != 1 || be.allocCalls != 1 {
		t.Fatalf("dedup StageBulkWeights failed: allocCalls=%d err=%v", be.allocCalls, err)
	}

	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	if be.freeCalls != 1 {
		t.Fatalf("freeCalls = %d, want 1", be.freeCalls)
	}
	if bytes := m.ResidentDeviceWeightBytes(be); bytes != 0 {
		t.Fatalf("ResidentDeviceWeightBytes after close = %d, want 0", bytes)
	}
}
