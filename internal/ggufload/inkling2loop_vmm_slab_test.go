package ggufload

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type fakeVMMSlabBackend struct {
	*inkling2LRUTestBackend
	name         string
	granularity  int64
	slabBuf      []byte
	vramDummy    byte
	baseCalls    int
	createCalls  int
	importCalls  int
	releaseCalls int
	copyCalls    int
	copiedBytes  int64
	expertCopies int
}

func (b *fakeVMMSlabBackend) Name() string {
	if b.name != "" {
		return b.name
	}
	return b.Backend.Name()
}

func newFakeVMMSlabBackend(freeVRAM, totalVRAM int64) *fakeVMMSlabBackend {
	return &fakeVMMSlabBackend{
		inkling2LRUTestBackend: &inkling2LRUTestBackend{
			Backend:   compute.Default(),
			freeVRAM:  freeVRAM,
			totalVRAM: totalVRAM,
		},
		granularity: 4096,
	}
}

func (b *fakeVMMSlabBackend) VMMAvailable() bool    { return true }
func (b *fakeVMMSlabBackend) VMMGranularity() int64 { return b.granularity }

func (b *fakeVMMSlabBackend) CreateVMMSlab(bytes int64) (unsafe.Pointer, int64, int, error) {
	b.createCalls++
	aligned := ((bytes + b.granularity - 1) / b.granularity) * b.granularity
	if aligned <= 0 {
		aligned = b.granularity
	}
	b.slabBuf = make([]byte, aligned)
	return unsafe.Pointer(&b.slabBuf[0]), aligned, 77, nil
}

func (b *fakeVMMSlabBackend) ImportVMMSlab(exportFD int, alignedBytes int64) (unsafe.Pointer, error) {
	b.importCalls++
	if len(b.slabBuf) < int(alignedBytes) {
		b.slabBuf = make([]byte, alignedBytes)
	}
	return unsafe.Pointer(&b.slabBuf[0]), nil
}

func (b *fakeVMMSlabBackend) ReleaseVMMSlab(_ unsafe.Pointer, _ int64) error {
	b.releaseCalls++
	return nil
}

func (b *fakeVMMSlabBackend) CopyToVMMSlab(dst unsafe.Pointer, src []byte) error {
	b.copyCalls++
	b.copiedBytes += int64(len(src))
	if len(src) > 0 && len(b.slabBuf) > 0 {
		off := uintptr(dst) - uintptr(unsafe.Pointer(&b.slabBuf[0]))
		copy(b.slabBuf[off:off+uintptr(len(src))], src)
	}
	return nil
}

func (b *fakeVMMSlabBackend) NewSlabTensor(ptr unsafe.Pointer, n int, _ unsafe.Pointer, _ int, shape []int, dt compute.Dtype, lo compute.Layout, q *compute.QuantSpec) compute.Tensor {
	data := unsafe.Slice((*byte)(ptr), n)
	if dt == compute.Q3_K {
		return compute.NewQ3K(b, shape, data)
	}
	return compute.NewRawIQ(b, dt, shape, data)
}

func (b *fakeVMMSlabBackend) Ink2CopyExpertAsync(_, _ unsafe.Pointer, _ int) error {
	b.expertCopies++
	return nil
}

func (b *fakeVMMSlabBackend) Ink2TensorBasePtr(_ compute.Tensor) unsafe.Pointer {
	b.baseCalls++
	if b.baseCalls%2 == 0 {
		return unsafe.Pointer(&b.vramDummy)
	}
	return unsafe.Pointer(&b.dummyBase)
}

func TestInkling2SlabManifestRoundTripAndValidation(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(ggufPath, []byte("GGUF-test-payload-12345"), 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(ggufPath)
	if err != nil {
		t.Fatal(err)
	}
	m := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           ggufPath,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               "inkling2_loop",
		HP:                 model.Inkling2LoopHParams{Layers: 2, CoreStart: 0, CoreEnd: 1},
		SlabBytes:          2097152,
		Float32ArenaBytes:  []byte{0, 0, 0xc0, 0x3f, 0, 0, 0x20, 0xc0},
		HostVecs:           []Inkling2SlabHostVec{{Role: "tok_norm", Layer: -1, Offset: 0, Len: 2}},
	}
	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	got, err := DecodeInkling2SlabManifest(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidateInkling2SlabManifest(got, ggufPath); err != nil {
		t.Fatalf("valid manifest rejected: %v", err)
	}

	got.Version = 999
	if err := ValidateInkling2SlabManifest(got, ggufPath); err == nil {
		t.Fatal("expected layout version mismatch error")
	}
	got.Version = Inkling2SlabLayoutVersion

	if err := os.WriteFile(ggufPath, []byte("GGUF-mutated-payload-99999"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := ValidateInkling2SlabManifest(got, ggufPath); err == nil {
		t.Fatal("expected GGUF identity mismatch error")
	}
}

func TestInkling2SlabMultiShardIdentityMismatchRefused(t *testing.T) {
	dir := t.TempDir()
	s1 := filepath.Join(dir, "model-00001-of-00002.gguf")
	s2 := filepath.Join(dir, "model-00002-of-00002.gguf")
	if err := os.WriteFile(s1, []byte("shard-1-header-payload"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(s2, []byte("shard-2-experts-payload"), 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(s1)
	if err != nil {
		t.Fatal(err)
	}
	m := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           s1,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		SlabBytes:          4096,
	}
	if err := ValidateInkling2SlabManifest(m, s1); err != nil {
		t.Fatalf("multi-shard valid manifest rejected: %v", err)
	}
	if err := os.WriteFile(s2, []byte("shard-2-mutated-payload"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := ValidateInkling2SlabManifest(m, s1); err == nil {
		t.Fatal("expected multi-shard GGUF identity mismatch error after shard 2 mutation")
	}
}

func TestInkling2SlabHybridSplitAndAttachZeroEagerCopy(t *testing.T) {
	dir := t.TempDir()
	shardPath := filepath.Join(dir, "model-00001-of-00001.gguf")
	const (
		experts     = 4
		rows        = 1
		cols        = 256
		expertBytes = 110
		stackBytes  = experts * expertBytes
	)
	shardData := make([]byte, stackBytes*4)
	for i := range shardData {
		shardData[i] = byte(i + 1)
	}
	if err := os.WriteFile(shardPath, shardData, 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(shardPath)
	if err != nil {
		t.Fatal(err)
	}
	m := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           shardPath,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               "inkling2_loop",
		HP: model.Inkling2LoopHParams{
			Layers:      3,
			Experts:     experts,
			ExpertsUsed: 1,
		},
		SlabBytes:         4096,
		FullLayers:        1,
		LRUEnabled:        true,
		LRUAdmitThreshold: 2,
		LRUReserveBytes:   1024,
		Placement: Inkling2DevicePlacement{
			ResidentLayers:   3,
			MappedHostStacks: 4,
		},
		DeviceEntries: []Inkling2SlabDeviceEntry{
			{
				IsExpert: true, Role: "gate_up", Layer: 0, Typ: TensorQ3_K,
				Dtype: compute.Q3_K, Layout: compute.RowMajor,
				Rows: rows, Cols: cols, PadK: cols, Experts: experts,
				Offset: 0, Bytes: stackBytes,
			},
			{
				IsExpert: true, Role: "down", Layer: 0, Typ: TensorQ3_K,
				Dtype: compute.Q3_K, Layout: compute.RowMajor,
				Rows: rows, Cols: cols, PadK: cols, Experts: experts,
				Offset: align256(stackBytes), Bytes: stackBytes,
			},
		},
		HostExperts: []Inkling2SlabHostExperts{
			{Role: "gate_up", Layer: 1, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: 0, ByteLen: stackBytes},
			{Role: "down", Layer: 1, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: stackBytes, ByteLen: stackBytes},
			{Role: "gate_up", Layer: 2, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: stackBytes * 2, ByteLen: stackBytes},
			{Role: "down", Layer: 2, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: stackBytes * 3, ByteLen: stackBytes},
		},
	}

	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	decoded, err := DecodeInkling2SlabManifest(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if !decoded.LRUEnabled || decoded.FullLayers != 1 || decoded.LRUAdmitThreshold != 2 || len(decoded.HostExperts) != 4 {
		t.Fatalf("unexpected decoded hybrid manifest: %+v", decoded)
	}

	be := newFakeVMMSlabBackend(16<<20, 16<<20)
	attached, err := AttachInkling2LoopDeviceFromVMMSlab(be, 42, shardPath, decoded)
	if err != nil {
		t.Fatalf("AttachInkling2LoopDeviceFromVMMSlab: %v", err)
	}
	defer attached.Close()

	if be.importCalls != 1 {
		t.Fatalf("importCalls = %d, want 1", be.importCalls)
	}
	if be.expertCopies != 0 {
		t.Fatalf("expected 0 eager H2D expert copies at attach time, got %d", be.expertCopies)
	}
	l0gu, ok := attached.Weights.Layers[0].GateUp.(*inkling2DeviceExperts)
	if !ok || l0gu.pool != nil {
		t.Fatalf("layer 0 GateUp should be VMM slab resident with nil LRU pool")
	}
	l1gu, ok := attached.Weights.Layers[1].GateUp.(*inkling2DeviceExperts)
	if !ok || l1gu.pool == nil || l1gu.pool.lru == nil {
		t.Fatalf("layer 1 GateUp should have mapped-host Expert-LRU pool")
	}
	if l1gu.pool.lru.admitThreshold != 2 {
		t.Fatalf("admitThreshold = %d, want 2", l1gu.pool.lru.admitThreshold)
	}
	for e := 0; e < experts; e++ {
		if l1gu.pool.gateUp.hostPtrs[e] != l1gu.pool.gateUp.mappedPtr(e) {
			t.Fatalf("expert %d should point to mapped host at attach time", e)
		}
	}
	if p, ok := Inkling2DevicePlacementOf(attached); !ok || p.MappedHostStacks != 4 || !p.FullyResident() {
		t.Fatalf("unexpected placement: ok=%v %+v", ok, p)
	}
	if err := l1gu.pool.apply([]int32{0, 0}); err != nil {
		t.Fatalf("pool.apply: %v", err)
	}
	if be.expertCopies == 0 {
		t.Fatalf("expected lazy H2D copy after admit threshold reached")
	}
	if l1gu.pool.gateUp.hostPtrs[0] == l1gu.pool.gateUp.mappedPtr(0) {
		t.Fatalf("expert 0 hostPtr should point to VRAM slot after lazy refill")
	}
	if err := attached.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if be.releaseCalls != 1 {
		t.Fatalf("releaseCalls = %d, want 1", be.releaseCalls)
	}
}

func TestInkling2SlabStreamingTwoPassUpload(t *testing.T) {
	t.Setenv(inkling2ExpertLRUEnv, "1")
	t.Setenv(inkling2ExpertLRUFullEnv, "1")

	const (
		layers      = 3
		experts     = 4
		rows        = 1
		cols        = 256
		expertBytes = 110
		stackBytes  = experts * expertBytes
	)
	dir := t.TempDir()
	shardPath := filepath.Join(dir, "model-00001-of-00001.gguf")
	shardData := make([]byte, stackBytes*layers*2+cols*4)
	for i := range shardData {
		shardData[i] = byte(i%251 + 1)
	}
	if err := os.WriteFile(shardPath, shardData, 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(shardPath)
	if err != nil {
		t.Fatal(err)
	}
	mIn := newInkling2LRUTestModel(layers, experts)
	mIn.Arch = "inkling2_loop"
	mIn.HP.Layers = layers
	mIn.HP.Experts = experts
	mIn.HP.ExpertsUsed = 1
	off := 0
	for i := range mIn.Weights.Layers {
		mIn.Weights.Layers[i].Wq = &inkling2QuantMatrix{
			name: "wq", typ: TensorQ3_K, rows: rows, cols: cols, rowBytes: expertBytes,
			raw: shardData[off : off+expertBytes],
		}
		off += expertBytes
		mIn.Weights.Layers[i].GateUp = &inkling2QuantExperts{
			typ: TensorQ3_K, experts: experts, rows: rows, cols: cols,
			raw: shardData[off : off+stackBytes],
		}
		off += stackBytes
		mIn.Weights.Layers[i].Down = &inkling2QuantExperts{
			typ: TensorQ3_K, experts: experts, rows: rows, cols: cols,
			raw: shardData[off : off+stackBytes],
		}
		off += stackBytes
	}

	be := newFakeVMMSlabBackend(64<<20, 64<<20)
	m, exportFD, base, slabBytes, manifest, err := openInkling2LoopModelToVMMSlab(
		mIn,
		[]inkling2MappedShard{{path: shardPath, data: shardData}},
		shardPath, sz, mt, sum, be, be,
	)
	if err != nil {
		t.Fatalf("openInkling2LoopModelToVMMSlab: %v", err)
	}
	defer m.Close()

	if exportFD != 77 || base == nil || slabBytes <= 0 {
		t.Fatalf("unexpected slab return: fd=%d base=%v bytes=%d", exportFD, base, slabBytes)
	}
	if be.createCalls != 1 {
		t.Fatalf("createCalls = %d, want 1", be.createCalls)
	}
	if be.copyCalls == 0 || be.copiedBytes == 0 {
		t.Fatalf("expected streaming CopyToVMMSlab calls, got calls=%d bytes=%d", be.copyCalls, be.copiedBytes)
	}
	if manifest.Version != Inkling2SlabLayoutVersion {
		t.Fatalf("manifest version = %d, want %d", manifest.Version, Inkling2SlabLayoutVersion)
	}
	if manifest.FullLayers != 1 || !manifest.LRUEnabled || len(manifest.HostExperts) != 4 {
		t.Fatalf("expected hybrid split fullLayers=1 with 4 HostExperts, got full=%d lru=%v hostExperts=%d",
			manifest.FullLayers, manifest.LRUEnabled, len(manifest.HostExperts))
	}
	for _, he := range manifest.HostExperts {
		if he.ShardPath != shardPath || he.ByteLen != stackBytes || len(he.Raw) != 0 {
			t.Fatalf("expected zero-copy shard descriptor for host experts, got %+v", he)
		}
	}
}

func TestInkling2StandbyPrewarmHostExpertsAdopted(t *testing.T) {
	t.Setenv(inkling2ExpertLRUEnv, "1")
	t.Setenv(inkling2ExpertLRUFullEnv, "1")

	const (
		layers      = 3
		experts     = 4
		rows        = 1
		cols        = 256
		expertBytes = 110
		stackBytes  = experts * expertBytes
	)
	dir := t.TempDir()
	shardPath := filepath.Join(dir, "model-00001-of-00001.gguf")
	shardData := make([]byte, stackBytes*layers*2+cols*4)
	for i := range shardData {
		shardData[i] = byte(i%251 + 1)
	}
	if err := os.WriteFile(shardPath, shardData, 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(shardPath)
	if err != nil {
		t.Fatal(err)
	}

	be := newFakeVMMSlabBackend(64<<20, 64<<20)
	p1 := &ink2LayerLRUPool{lru: newInk2ExpertLRULazy(experts, 2, 1), ptrDev: be}
	p2 := &ink2LayerLRUPool{lru: newInk2ExpertLRULazy(experts, 2, 1), ptrDev: be}
	pre := &inkling2PrewarmedStandbyHostExperts{
		ggufPath:       shardPath,
		fullLayers:     1,
		mappedBytes:    int64(4 * stackBytes),
		vramSlotsBytes: int64(4 * expertBytes),
		layers: map[int]inkling2PrewarmedHostLayer{
			1: {
				pool:   p1,
				gateUp: &inkling2DeviceExperts{be: be, pool: p1, rows: rows, cols: cols},
				down:   &inkling2DeviceExperts{be: be, pool: p1, rows: rows, cols: cols},
			},
			2: {
				pool:   p2,
				gateUp: &inkling2DeviceExperts{be: be, pool: p2, rows: rows, cols: cols},
				down:   &inkling2DeviceExperts{be: be, pool: p2, rows: rows, cols: cols},
			},
		},
	}
	standbyPrewarmMu.Lock()
	standbyPrewarm = pre
	standbyPrewarmMu.Unlock()
	t.Cleanup(func() {
		standbyPrewarmMu.Lock()
		standbyPrewarm = nil
		standbyPrewarmMu.Unlock()
	})

	manifest := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           shardPath,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               "inkling2_loop",
		HP:                 model.Inkling2LoopHParams{Layers: layers, Experts: experts, ExpertsUsed: 1},
		SlabBytes:          4096,
		LRUEnabled:         true,
		LRUAdmitThreshold:  1,
		FullLayers:         1,
		HostExperts: []Inkling2SlabHostExperts{
			{Role: "gate_up", Layer: 1, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts},
			{Role: "down", Layer: 1, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts},
			{Role: "gate_up", Layer: 2, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts},
			{Role: "down", Layer: 2, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts},
		},
	}

	attached, err := AttachInkling2LoopDeviceFromVMMSlab(be, 77, shardPath, manifest)
	if err != nil {
		t.Fatalf("AttachInkling2LoopDeviceFromVMMSlab: %v", err)
	}
	if takeStandbyPrewarmedHostExperts(shardPath, 1, 2) != nil {
		t.Fatal("expected prewarmed cache to be consumed after attach")
	}
	l1gu, ok := attached.Weights.Layers[1].GateUp.(*inkling2DeviceExperts)
	if !ok || l1gu.pool == nil {
		t.Fatalf("expected prewarmed layer 1 GateUp with pool")
	}
	if err := attached.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if be.releaseCalls != 1 {
		t.Fatalf("releaseCalls = %d, want 1", be.releaseCalls)
	}
}

// fak-test:runtime fast est=5ms
func TestInkling2SlabDemandPagedAttachAndPrewarmBypass(t *testing.T) {
	t.Setenv(inkling2ExpertLRUEnv, "1")
	t.Setenv(inkling2ExpertLRUAdmitEnv, "1")
	t.Setenv(inkling2ExpertLRUDemandHostEnv, "")

	dir := t.TempDir()
	shardPath := filepath.Join(dir, "model-00001-of-00001.gguf")
	const (
		experts     = 6
		rows        = 1
		cols        = 256
		expertBytes = 110
		stackBytes  = experts * expertBytes
	)
	shardData := make([]byte, stackBytes*4)
	for i := range shardData {
		shardData[i] = byte(i%251 + 1)
	}
	if err := os.WriteFile(shardPath, shardData, 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := inkling2GGUFIdentity(shardPath)
	if err != nil {
		t.Fatal(err)
	}

	be := newFakeVMMSlabBackend(16<<20, 16<<20)
	be.name = "cuda"
	if err := PrewarmInkling2StandbyHostExperts(shardPath, be); err != nil {
		t.Fatalf("PrewarmInkling2StandbyHostExperts: %v", err)
	}
	if be.mappedUploads != 0 {
		t.Fatalf("expected PrewarmInkling2StandbyHostExperts bypass with 0 mapped uploads, got %d", be.mappedUploads)
	}
	if takeStandbyPrewarmedHostExperts(shardPath, 1, 2) != nil {
		t.Fatal("expected standbyPrewarm to remain nil when demand-paged mode is active")
	}

	manifest := &Inkling2SlabManifest{
		Version:            Inkling2SlabLayoutVersion,
		GGUFPath:           shardPath,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		Arch:               "inkling2_loop",
		HP: model.Inkling2LoopHParams{
			Layers:      3,
			Experts:     experts,
			ExpertsUsed: 2,
		},
		SlabBytes:         4096,
		FullLayers:        1,
		LRUEnabled:        true,
		LRUAdmitThreshold: 1,
		LRUReserveBytes:   16<<20 - int64(2*2*2*expertBytes),
		Placement: Inkling2DevicePlacement{
			ResidentLayers:   3,
			MappedHostStacks: 4,
		},
		DeviceEntries: []Inkling2SlabDeviceEntry{
			{
				IsExpert: true, Role: "gate_up", Layer: 0, Typ: TensorQ3_K,
				Dtype: compute.Q3_K, Layout: compute.RowMajor,
				Rows: rows, Cols: cols, PadK: cols, Experts: experts,
				Offset: 0, Bytes: stackBytes,
			},
			{
				IsExpert: true, Role: "down", Layer: 0, Typ: TensorQ3_K,
				Dtype: compute.Q3_K, Layout: compute.RowMajor,
				Rows: rows, Cols: cols, PadK: cols, Experts: experts,
				Offset: align256(stackBytes), Bytes: stackBytes,
			},
		},
		HostExperts: []Inkling2SlabHostExperts{
			{Role: "gate_up", Layer: 1, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: 0, ByteLen: stackBytes},
			{Role: "down", Layer: 1, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: stackBytes, ByteLen: stackBytes},
			{Role: "gate_up", Layer: 2, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: stackBytes * 2, ByteLen: stackBytes},
			{Role: "down", Layer: 2, Typ: TensorQ3_K, Rows: rows, Cols: cols, Experts: experts, ShardPath: shardPath, FileOffset: stackBytes * 3, ByteLen: stackBytes},
		},
	}

	attached, err := AttachInkling2LoopDeviceFromVMMSlab(be, 42, shardPath, manifest)
	if err != nil {
		t.Fatalf("AttachInkling2LoopDeviceFromVMMSlab: %v", err)
	}
	if be.mappedUploads != 0 {
		t.Fatalf("expected 0 UploadMappedHostWeight calls on demand-paged VMM attach, got %d", be.mappedUploads)
	}
	if be.expertCopies != 0 {
		t.Fatalf("expected 0 eager H2D copies on demand-paged VMM attach, got %d", be.expertCopies)
	}

	l1gu, ok := attached.Weights.Layers[1].GateUp.(*inkling2DeviceExperts)
	if !ok || l1gu.pool == nil || l1gu.pool.gateUp == nil {
		t.Fatalf("expected layer 1 GateUp demand-paged LRU pool")
	}
	st := l1gu.pool.gateUp
	if !st.demandHost || len(st.hostRaw) != stackBytes {
		t.Fatalf("expected demandHost=true with hostRaw len=%d, got demandHost=%v len=%d", stackBytes, st.demandHost, len(st.hostRaw))
	}
	if st.vramStack.Buf() == nil {
		t.Fatalf("expected vramStack set on demand-paged VMM pool")
	}
	if l1gu.stack.Dtype != compute.Q3_K || len(l1gu.stack.Shape) != 2 || l1gu.stack.Shape[0] != experts*rows {
		t.Fatalf("unexpected stack metadata: dtype=%v shape=%v", l1gu.stack.Dtype, l1gu.stack.Shape)
	}
	for e, p := range st.hostPtrs {
		if p != nil {
			t.Fatalf("expert %d hostPtr=%v, want nil at attach time", e, p)
		}
	}

	if err := l1gu.pool.apply([]int32{0, 1}); err != nil {
		t.Fatalf("pool.apply on lazy demand-paged VMM pool: %v", err)
	}
	if be.expertCopies == 0 {
		t.Fatalf("expected H2D expert copies after apply")
	}
	if st.hostPtrs[0] == nil || st.hostPtrs[1] == nil {
		t.Fatalf("expected experts 0,1 promoted into VRAM after apply")
	}

	if err := l1gu.pool.applyWave([]int32{2, 3}); err != nil {
		t.Fatalf("pool.applyWave on lazy demand-paged VMM pool: %v", err)
	}
	if st.hostPtrs[2] == nil || st.hostPtrs[3] == nil {
		t.Fatalf("expected experts 2,3 promoted into VRAM after applyWave")
	}
	if st.hostPtrs[0] != nil || st.hostPtrs[1] != nil {
		t.Fatalf("expected evicted experts 0,1 cleared to nil, got %v, %v", st.hostPtrs[0], st.hostPtrs[1])
	}

	if err := attached.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if be.releaseCalls != 1 {
		t.Fatalf("releaseCalls = %d, want 1", be.releaseCalls)
	}
	if be.ptrTableFrees != 4 {
		t.Fatalf("ptrTableFrees = %d, want 4", be.ptrTableFrees)
	}
}
