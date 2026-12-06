package model

import (
	"bytes"
	"errors"
	"testing"
	"unsafe"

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

type pinnedRingMockFence struct {
	ring   *compute.PinnedSlotRing
	slot   int
	gen    uint64
	waited bool
}

func (f *pinnedRingMockFence) Done() bool { return f.waited }

func (f *pinnedRingMockFence) Wait() {
	if f.waited {
		return
	}
	f.waited = true
	_ = f.ring.Complete(f.slot, f.gen)
}

type pinnedRingMockSlot struct {
	ring   *compute.PinnedSlotRing
	slot   int
	gen    uint64
	buf    []byte
	closed bool
}

func (s *pinnedRingMockSlot) Bytes() []byte { return s.buf }
func (s *pinnedRingMockSlot) Cap() int      { return cap(s.buf) }

func (s *pinnedRingMockSlot) Release() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.ring.Release(s.slot, s.gen)
}

func (s *pinnedRingMockSlot) CommitPinnedSlot(dst unsafe.Pointer, n int) (compute.Fence, error) {
	if s.closed {
		return nil, errors.New("slot closed")
	}
	if _, err := s.ring.Submit(s.slot, s.gen); err != nil {
		return nil, err
	}
	s.closed = true
	dstSlice := unsafe.Slice((*byte)(dst), n)
	copy(dstSlice, s.buf[:n])
	return &pinnedRingMockFence{ring: s.ring, slot: s.slot, gen: s.gen}, nil
}

type computeArenaMockSlab struct {
	owner *computeArenaMockBackend
	mem   []byte
	freed *int
}

func (s *computeArenaMockSlab) Bytes() int64 { return int64(len(s.mem)) }

func (s *computeArenaMockSlab) PtrAt(offset int64) unsafe.Pointer {
	if offset < 0 || offset >= int64(len(s.mem)) {
		return nil
	}
	return unsafe.Pointer(&s.mem[offset])
}

func (s *computeArenaMockSlab) SliceTensor(offset int64, byteLen int, shape []int, dt compute.Dtype, lo compute.Layout, q *compute.QuantSpec) compute.Tensor {
	if offset%DefaultWeightArenaAlign != 0 {
		panic("unaligned slab slice")
	}
	n := byteLen / 4
	vals := make([]float32, n)
	raw := s.mem[offset : offset+int64(byteLen)]
	if len(raw) >= n*4 && n > 0 {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), n*4), raw[:n*4])
	}
	return compute.NewF32(s.owner, shape, vals)
}

func (s *computeArenaMockSlab) CopyFromHost(offset int64, src []byte) error {
	copy(s.mem[offset:offset+int64(len(src))], src)
	return nil
}

func (s *computeArenaMockSlab) Free() {
	*s.freed++
}

type computeArenaMockBackend struct {
	compute.Backend
	ring       *compute.PinnedSlotRing
	ringCfg    compute.CUDAPinnedRingConfig
	slabs      []*computeArenaMockSlab
	allocCalls int
	freeCalls  int
}

func newComputeArenaMockBackend(ringCfg compute.CUDAPinnedRingConfig) *computeArenaMockBackend {
	return &computeArenaMockBackend{
		Backend: compute.Default(),
		ring:    compute.NewPinnedSlotRing(ringCfg),
		ringCfg: ringCfg,
	}
}

func (b *computeArenaMockBackend) Name() string { return "cuda" }

func (b *computeArenaMockBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	return c
}

func (b *computeArenaMockBackend) ConfigurePinnedRing(cfg compute.CUDAPinnedRingConfig) error {
	b.ringCfg = cfg
	b.ring = compute.NewPinnedSlotRing(cfg)
	return nil
}

func (b *computeArenaMockBackend) PinnedRingConfig() compute.CUDAPinnedRingConfig {
	return b.ringCfg
}

func (b *computeArenaMockBackend) AcquireRingSlot(n int) (compute.PinnedSlot, error) {
	slot, gen, buf, err := b.ring.Acquire(n)
	if err != nil {
		return nil, err
	}
	return &pinnedRingMockSlot{ring: b.ring, slot: slot, gen: gen, buf: buf}, nil
}

func (b *computeArenaMockBackend) AllocComputeWeightSlab(bytes int64, site string) (compute.WeightSlab, error) {
	b.allocCalls++
	slab := &computeArenaMockSlab{owner: b, mem: make([]byte, bytes), freed: &b.freeCalls}
	b.slabs = append(b.slabs, slab)
	return slab, nil
}

func TestStageModelWeightsAndSafetensorsZeroCopyPinnedRingArena(t *testing.T) {
	path, cfg := writeSingleFileSafetensors(t)
	m, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	ringCfg := compute.CUDAPinnedRingConfig{
		Slots:        2,
		SlotCapBytes: 4096,
		Streams:      2,
		MaxTotal:     8 << 20,
	}
	be := newComputeArenaMockBackend(ringCfg)
	prof := NewStartupProfile()

	staged, err := m.StageModelWeights(be, prof)
	if err != nil {
		t.Fatalf("StageModelWeights: %v", err)
	}
	if len(staged) != len(m.manifest) {
		t.Fatalf("staged = %d, want %d", len(staged), len(m.manifest))
	}
	if be.allocCalls != 1 {
		t.Fatalf("allocCalls = %d, want 1 coalesced VRAM slab", be.allocCalls)
	}
	_, issued, recycled := be.ring.Stats()
	if issued == 0 || issued != recycled {
		t.Fatalf("expected pinned ring transfers recycled: issued=%d recycled=%d", issued, recycled)
	}
	snap := prof.Snapshot()
	var h2dBytes int64
	for _, ph := range snap.Phases {
		if ph.Name == StartupPhaseH2DDMA {
			h2dBytes = ph.Bytes
		}
	}
	if h2dBytes != int64(len(m.raw)) {
		t.Fatalf("h2d_dma bytes = %d, want %d", h2dBytes, len(m.raw))
	}
	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	if be.freeCalls != 1 {
		t.Fatalf("freeCalls = %d, want 1", be.freeCalls)
	}

	pr, err := OpenParallelSafetensorsReader(path, ParallelLoadConfig{
		Concurrency: 2,
		ChunkSize:   4096,
		UseDirectIO: true,
	})
	if err != nil {
		t.Fatalf("OpenParallelSafetensorsReader: %v", err)
	}
	defer pr.Close()

	m2 := &Model{}
	be2 := newComputeArenaMockBackend(ringCfg)
	prof2 := NewStartupProfile()
	staged2, err := m2.StageSafetensorsWeights(be2, pr, nil, prof2)
	if err != nil {
		t.Fatalf("StageSafetensorsWeights: %v", err)
	}
	if len(staged2) == 0 {
		t.Fatal("expected non-empty staged safetensors weights")
	}
	if be2.allocCalls != 1 {
		t.Fatalf("StageSafetensorsWeights allocCalls = %d, want 1", be2.allocCalls)
	}
	_, issued2, recycled2 := be2.ring.Stats()
	if issued2 == 0 || issued2 != recycled2 {
		t.Fatalf("expected direct safetensors pinned ring transfers recycled: issued=%d recycled=%d", issued2, recycled2)
	}

	firstName := pr.TensorNames()[0]
	gotFloats := be2.Read(staged2[0])
	wantBuf := make([]byte, len(gotFloats)*4)
	if _, err := pr.ReadTensorInto(firstName, wantBuf); err != nil {
		t.Fatalf("ReadTensorInto(%s): %v", firstName, err)
	}
	gotBytes := unsafe.Slice((*byte)(unsafe.Pointer(&gotFloats[0])), len(gotFloats)*4)
	if !bytes.Equal(wantBuf, gotBytes) {
		t.Fatalf("StageSafetensorsWeights(%s) byte mismatch", firstName)
	}
	if err := m2.CloseWeights(); err != nil {
		t.Fatalf("m2.CloseWeights: %v", err)
	}
}

func TestStageBulkWeightsOptOutFallsBackToPerTensorStage(t *testing.T) {
	prevArena := compute.IsCUDAWeightArenaEnabled()
	t.Cleanup(func() {
		compute.SetCUDAWeightArenaEnabled(prevArena)
	})
	compute.SetCUDAWeightArenaEnabled(false)

	m := &Model{}
	be := newArenaMockBackend()
	stageCalls := 0
	specs := []BulkWeightSpec{
		{
			Key:     "layer.0.q",
			ByteLen: 128,
			Shape:   []int{32},
			Dtype:   compute.F32,
			Layout:  compute.RowMajor,
			Stage: func() compute.Tensor {
				stageCalls++
				return compute.NewF32(be, []int{32}, make([]float32, 32))
			},
		},
	}
	if _, err := m.StageBulkWeights(be, specs); err != nil {
		t.Fatalf("StageBulkWeights fallback: %v", err)
	}
	if be.allocCalls != 0 {
		t.Fatalf("allocCalls = %d, want 0 when arena disabled", be.allocCalls)
	}
	if stageCalls != 1 {
		t.Fatalf("stageCalls = %d, want 1", stageCalls)
	}
	_ = m.CloseWeights()
}
