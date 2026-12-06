package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

type fastBootMockFence struct {
	ring   *compute.PinnedSlotRing
	slot   int
	gen    uint64
	waited bool
}

func (f *fastBootMockFence) Done() bool { return f.waited }

func (f *fastBootMockFence) Wait() {
	if f.waited {
		return
	}
	f.waited = true
	_ = f.ring.Complete(f.slot, f.gen)
}

type fastBootMockSlot struct {
	ring   *compute.PinnedSlotRing
	slot   int
	gen    uint64
	buf    []byte
	closed bool
}

func (s *fastBootMockSlot) Bytes() []byte { return s.buf }
func (s *fastBootMockSlot) Cap() int      { return cap(s.buf) }

func (s *fastBootMockSlot) Release() error {
	if s.closed {
		return nil
	}
	s.closed = true
	return s.ring.Release(s.slot, s.gen)
}

func (s *fastBootMockSlot) CommitPinnedSlot(dst unsafe.Pointer, n int) (compute.Fence, error) {
	if s.closed {
		return nil, errors.New("slot closed")
	}
	if _, err := s.ring.Submit(s.slot, s.gen); err != nil {
		return nil, err
	}
	s.closed = true
	copy(unsafe.Slice((*byte)(dst), n), s.buf[:n])
	return &fastBootMockFence{ring: s.ring, slot: s.slot, gen: s.gen}, nil
}

type fastBootMockSlab struct {
	owner *fastBootMockCUDABackend
	mem   []byte
	freed *int
}

func (s *fastBootMockSlab) Bytes() int64 { return int64(len(s.mem)) }

func (s *fastBootMockSlab) PtrAt(offset int64) unsafe.Pointer {
	if offset < 0 || offset >= int64(len(s.mem)) {
		return nil
	}
	return unsafe.Pointer(&s.mem[offset])
}

func (s *fastBootMockSlab) SliceTensor(offset int64, byteLen int, shape []int, dt compute.Dtype, lo compute.Layout, q *compute.QuantSpec) compute.Tensor {
	n := byteLen / 4
	vals := make([]float32, n)
	if n > 0 {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), n*4), s.mem[offset:offset+int64(byteLen)])
	}
	return compute.NewF32(s.owner, shape, vals)
}

func (s *fastBootMockSlab) CopyFromHost(offset int64, src []byte) error {
	copy(s.mem[offset:offset+int64(len(src))], src)
	return nil
}

func (s *fastBootMockSlab) Free() { *s.freed++ }

type fastBootMockCUDABackend struct {
	compute.Backend
	name          string
	sm            int
	configured    bool
	configuredCfg compute.CUDAPinnedRingConfig
	ring          *compute.PinnedSlotRing
	allocCalls    int
	freeCalls     int
}

func newFastBootMockCUDABackend(name string, sm int) *fastBootMockCUDABackend {
	cfg := compute.ResolveCUDAPinnedRingConfig(sm, func(string) string { return "" })
	return &fastBootMockCUDABackend{
		Backend:       compute.Default(),
		name:          name,
		sm:            sm,
		configuredCfg: cfg,
		ring:          compute.NewPinnedSlotRing(cfg),
	}
}

func (b *fastBootMockCUDABackend) Name() string { return b.name }

func (b *fastBootMockCUDABackend) SMVersion() int { return b.sm }

func (b *fastBootMockCUDABackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	return c
}

func (b *fastBootMockCUDABackend) ConfigurePinnedRing(cfg compute.CUDAPinnedRingConfig) error {
	b.configured = true
	b.configuredCfg = cfg
	b.ring = compute.NewPinnedSlotRing(cfg)
	return nil
}

func (b *fastBootMockCUDABackend) PinnedRingConfig() compute.CUDAPinnedRingConfig {
	return b.configuredCfg
}

func (b *fastBootMockCUDABackend) AcquireRingSlot(n int) (compute.PinnedSlot, error) {
	slot, gen, buf, err := b.ring.Acquire(n)
	if err != nil {
		return nil, err
	}
	return &fastBootMockSlot{ring: b.ring, slot: slot, gen: gen, buf: buf}, nil
}

func (b *fastBootMockCUDABackend) AllocComputeWeightSlab(bytes int64, site string) (compute.WeightSlab, error) {
	b.allocCalls++
	return &fastBootMockSlab{owner: b, mem: make([]byte, bytes), freed: &b.freeCalls}, nil
}

func writeTinyServeFastBootSafetensors(t *testing.T) (string, fakmodel.Config) {
	t.Helper()
	const H, I, V = 16, 32, 8
	cfg := fakmodel.Config{
		HiddenSize: H, NumLayers: 1, NumHeads: 2, NumKVHeads: 2, HeadDim: 8,
		IntermediateSize: I, VocabSize: V, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true,
	}
	type spec struct {
		name  string
		shape []int
		n     int
	}
	specs := []spec{
		{"model.embed_tokens.weight", []int{V, H}, V * H},
		{"model.layers.0.self_attn.q_proj.weight", []int{H, H}, H * H},
		{"model.layers.0.self_attn.k_proj.weight", []int{H, H}, H * H},
		{"model.layers.0.self_attn.v_proj.weight", []int{H, H}, H * H},
		{"model.layers.0.self_attn.o_proj.weight", []int{H, H}, H * H},
		{"model.layers.0.mlp.gate_proj.weight", []int{I, H}, I * H},
		{"model.layers.0.mlp.up_proj.weight", []int{I, H}, I * H},
		{"model.layers.0.mlp.down_proj.weight", []int{H, I}, H * I},
		{"model.layers.0.input_layernorm.weight", []int{H}, H},
		{"model.layers.0.post_attention_layernorm.weight", []int{H}, H},
		{"model.norm.weight", []int{H}, H},
	}
	hdr := make(map[string]map[string]any, len(specs))
	var data []byte
	off := 0
	for i, sp := range specs {
		nbytes := sp.n * 4
		hdr[sp.name] = map[string]any{
			"dtype":        "F32",
			"shape":        sp.shape,
			"data_offsets": []int{off, off + nbytes},
		}
		for j := 0; j < sp.n; j++ {
			var b [4]byte
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(float32(i+1)*0.01+float32(j)*0.001))
			data = append(data, b[:]...)
		}
		off += nbytes
	}
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "model.safetensors")
	var out []byte
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
	out = append(out, lenBuf[:]...)
	out = append(out, hdrBytes...)
	out = append(out, data...)
	if err := os.WriteFile(path, out, 0o600); err != nil {
		t.Fatal(err)
	}
	return path, cfg
}

func TestServeFastBootCUDADefaultsAndOptOuts(t *testing.T) {
	t.Cleanup(func() {
		fakmodel.SetDefaultParallelSafetensorsLoad(false, fakmodel.ParallelLoadConfig{})
		compute.SetCUDAPinnedRingEnabled(true)
		compute.SetCUDAWeightArenaEnabled(true)
	})

	cudaBe := newFastBootMockCUDABackend("cuda", 103)
	rt := &serveRuntime{chatBackend: cudaBe}
	prof := fakmodel.NewStartupProfile()

	rec := ApplyServeCUDAFastBootWithEnv(nil, rt, func(string) string { return "" }, prof)
	if !rec.Active || !rec.ParallelSafetensors || !rec.PinnedRing || !rec.WeightArena {
		t.Fatalf("expected all CUDA fast-boot features active by default: %+v", rec)
	}
	if !cudaBe.configured {
		t.Fatal("expected ConfigurePinnedRing called on CUDA backend")
	}
	if !fakmodel.DefaultParallelSafetensorsEnabled(func(string) string { return "" }) {
		t.Fatal("expected parallel safetensors default enabled")
	}
	if !compute.IsCUDAPinnedRingEnabled() || !compute.IsCUDAWeightArenaEnabled() {
		t.Fatal("expected pinned ring and weight arena enabled")
	}
	if len(rt.startupMessages) == 0 {
		t.Fatal("expected startup message recorded")
	}

	optOutEnv := func(k string) string {
		if k == "FAK_CUDA_FAST_BOOT" {
			return "0"
		}
		return ""
	}
	recOff := ApplyServeCUDAFastBootWithEnv(nil, rt, optOutEnv, nil)
	if recOff.Active || recOff.OptOutReason != "env-disabled" {
		t.Fatalf("expected opt-out receipt, got %+v", recOff)
	}
	if fakmodel.DefaultParallelSafetensorsEnabled(func(string) string { return "" }) {
		t.Fatal("expected parallel safetensors disabled after opt-out")
	}
	if compute.IsCUDAPinnedRingEnabled() || compute.IsCUDAWeightArenaEnabled() {
		t.Fatal("expected pinned ring and weight arena disabled after opt-out")
	}

	cpuRT := &serveRuntime{chatBackend: compute.Default()}
	recCPU := ApplyServeCUDAFastBootWithEnv(nil, cpuRT, func(string) string { return "" }, nil)
	if recCPU.Active || recCPU.OptOutReason != "non-cuda-backend" {
		t.Fatalf("expected non-cuda fallback receipt, got %+v", recCPU)
	}
}

func TestServeFastBootEndToEndStageModelWeights(t *testing.T) {
	t.Cleanup(func() {
		fakmodel.SetDefaultParallelSafetensorsLoad(false, fakmodel.ParallelLoadConfig{})
		compute.SetCUDAPinnedRingEnabled(true)
		compute.SetCUDAWeightArenaEnabled(true)
	})

	cudaBe := newFastBootMockCUDABackend("cuda", 103)
	rt := &serveRuntime{chatBackend: cudaBe}
	prof := fakmodel.NewStartupProfile()

	rec := ApplyServeCUDAFastBootWithEnv(nil, rt, func(string) string { return "" }, prof)
	if !rec.Active {
		t.Fatalf("expected active CUDA fast boot: %+v", rec)
	}

	path, cfg := writeTinyServeFastBootSafetensors(t)
	m, err := fakmodel.LoadSafetensorsWithStartupProfile(path, cfg, prof)
	if err != nil {
		t.Fatalf("LoadSafetensorsWithStartupProfile: %v", err)
	}
	defer m.CloseWeights()

	rt.inKernelModel = m
	bytesStaged, err := stageServeModelWeightsFastBootWithEnv(rt, func(string) string { return "" }, prof)
	if err != nil {
		t.Fatalf("StageServeModelWeightsFastBoot: %v", err)
	}
	if bytesStaged <= 0 {
		t.Fatalf("expected positive resident device bytes, got %d", bytesStaged)
	}
	if cudaBe.allocCalls != 1 {
		t.Fatalf("allocCalls = %d, want 1 single VRAM slab", cudaBe.allocCalls)
	}
	_, issued, recycled := cudaBe.ring.Stats()
	if issued == 0 || issued != recycled {
		t.Fatalf("expected pinned ring transfers recycled: issued=%d recycled=%d", issued, recycled)
	}
	snap := prof.Snapshot()
	var h2dBytes int64
	for _, ph := range snap.Phases {
		if ph.Name == fakmodel.StartupPhaseH2DDMA {
			h2dBytes = ph.Bytes
		}
	}
	if h2dBytes != bytesStaged {
		t.Fatalf("h2d_dma bytes = %d, want %d", h2dBytes, bytesStaged)
	}
}
