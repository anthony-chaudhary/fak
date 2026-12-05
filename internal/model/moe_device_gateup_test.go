package model

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type deviceExpertRouteBackend struct {
	compute.Backend
	matmul int
	swiglu int
}

func (b *deviceExpertRouteBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.UploadDtype = true
	c.DeviceMemory = true
	return c
}

func (b *deviceExpertRouteBackend) MatMul(w, x compute.Tensor) compute.Tensor {
	b.matmul++
	return b.Backend.MatMul(w, x)
}

func (b *deviceExpertRouteBackend) SwiGLU(g, u compute.Tensor) compute.Tensor {
	b.swiglu++
	return b.Backend.SwiGLU(g, u)
}

func (b *deviceExpertRouteBackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	return compute.BackendSupportsDeviceWeightDtype(b.Backend, dt)
}

func (b *deviceExpertRouteBackend) deviceMatmuls() int { return b.matmul }

func TestExpertSwiGLUUsesResidentDeviceQ4KGateUp(t *testing.T) {
	const h, i = 256, 256
	cfg := Config{HiddenSize: h, IntermediateSize: i, MoEIntermediateSize: i}
	m := &Model{Cfg: cfg, q4kw: map[string]*q4kTensor{}}
	for _, proj := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
		name := expertName(0, 0, proj)
		m.q4kw[name] = quantizeQ4KFromRaw(make([]byte, (h/256)*i*q4kBlockBytes), i, h)
	}
	be := &deviceExpertRouteBackend{Backend: compute.Default()}
	s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}
	x := make([]float32, h)
	x[0] = 1

	got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	if len(got) != h {
		t.Fatalf("expert output len=%d want %d", len(got), h)
	}
	if be.matmul != 3 || be.swiglu != 1 {
		t.Fatalf("device route calls: MatMul=%d SwiGLU=%d, want 3/1 (gate+up+down resident on device, #13129)", be.matmul, be.swiglu)
	}
	for _, proj := range []string{"gate_proj.weight", "up_proj.weight", "down_proj.weight"} {
		if _, ok := s.halW["q4k:"+expertName(0, 0, proj)]; !ok {
			t.Errorf("resident device route did not stage %s", proj)
		}
	}
}

func TestExpertSwiGLUDeviceDownKQuantParity(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	for _, tc := range []struct {
		name string
		kind kQuantKind
	}{
		{name: "Q5_K", kind: kindQ5K},
		{name: "Q6_K", kind: kindQ6K},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const H, I = 256, 256
			m, names := deviceDownExpertModel(t, tc.kind, H, I)
			x := make([]float32, H)
			for i := range x {
				x[i] = float32((i%19)-9) / 64
			}

			want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

			be := &deviceExpertRouteBackend{Backend: compute.Default()}
			s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}
			rec := &expertHALRecordingBackend{Backend: be, uploads: map[compute.Dtype]int{}}
			s.Backend = rec

			got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})

			if rec.matmuls != 3 || rec.swiglu != 1 {
				t.Fatalf("device ops matmul=%d swiglu=%d, want 3/1 (#13129 must retain down on device)", rec.matmuls, rec.swiglu)
			}
			desc, ok := LookupQuantDescriptor(tc.kind)
			if !ok {
				t.Fatalf("no descriptor for %s", tc.name)
			}
			if rec.uploads[desc.Dtype()] != 1 {
				t.Fatalf("down %s uploads=%d, want 1", tc.name, rec.uploads[desc.Dtype()])
			}
			if rec.uploads[compute.F16] != 0 {
				t.Fatalf("expanded F16 uploads=%d, want 0 — k-quant residency stays at checkpoint size", rec.uploads[compute.F16])
			}
			if _, ok := s.halW["kquant-raw:"+names[2]]; !ok {
				t.Fatalf("down_proj not staged verbatim by weightHALKQuant; halW holds %d entries", len(s.halW))
			}
			routedExpertParity(t, "incremental device down "+tc.name, got, want)

			downUploads := rec.uploads[desc.Dtype()]
			expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
			if rec.matmuls != 6 || rec.swiglu != 2 {
				t.Fatalf("two-token device ops matmul=%d swiglu=%d, want 6/2", rec.matmuls, rec.swiglu)
			}
			if rec.uploads[desc.Dtype()] != downUploads {
				t.Fatalf("warm token re-uploaded the down weight: %s uploads %d -> %d", tc.name, downUploads, rec.uploads[desc.Dtype()])
			}
		})
	}
}

func deviceDownExpertModel(t *testing.T, kind kQuantKind, H, I int) (*Model, [3]string) {
	t.Helper()
	cfg := expertHALTestConfig(H)
	cfg.IntermediateSize = I
	cfg.MoEIntermediateSize = I
	m := NewSyntheticMoE(cfg)
	names := [3]string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 0, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
	}
	m.q4kw = map[string]*q4kTensor{}
	m.kqw = map[string]*kQuantTensor{}
	for i, name := range names[:2] {
		m.q4kw[name] = &q4kTensor{out: I, in: H, raw: routedExpertRawQ4K(t, I, H, 401+i), nblk: I / qkK}
	}
	m.kqw[names[2]] = deviceDownKQuant(t, kind, I, H, 403)
	for _, name := range names {
		delete(m.manifest, name)
	}
	return m, names
}

func deviceDownKQuant(t *testing.T, kind kQuantKind, out, in int, seed int64) *kQuantTensor {
	t.Helper()
	switch kind {
	case kindQ5K:
		return expertHALQ5KTensor(out, in, uint64(seed))
	case kindQ6K:
		return expertHALQ6KTensor(out, in, seed)
	default:
		t.Fatalf("unsupported fixture kind %s", kind)
		return nil
	}
}

func TestExpertSwiGLUDeviceDownStaysHostWithoutDeviceKernel(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	const H, I = 256, 256

	t.Run("no-device-memory", func(t *testing.T) {
		m, _ := deviceDownExpertModel(t, kindQ6K, H, I)
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		s := &Session{M: m, Backend: rec, Q4K: true, halW: map[string]compute.Tensor{}}
		s.Backend = &nonDeviceSeamBackend{expertHALRecordingBackend: rec}

		got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
		if rec.matmuls != 0 || rec.swiglu != 0 {
			t.Fatalf("host fallback ran device ops matmul=%d swiglu=%d, want 0/0", rec.matmuls, rec.swiglu)
		}
		if rec.uploads[compute.Q6_K] != 0 {
			t.Fatalf("host fallback staged the k-quant down weight: q6_k uploads=%d, want 0", rec.uploads[compute.Q6_K])
		}
		routedExpertParity(t, "no-device-memory host fallback", got, want)
	})

	t.Run("kind-without-device-kernel", func(t *testing.T) {
		m, names := deviceDownExpertModel(t, kindQ6K, H, I)
		if SupportsHALKQuant(kindIQ4XS) {
			t.Fatalf("fixture assumption broken: %s advertises HAL support", kindIQ4XS)
		}
		m.kqw[names[2]] = iq4xsFixtureTensor(I, H)
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

		be := &deviceExpertRouteBackend{Backend: compute.Default()}
		s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}
		got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})

		if be.matmul != 2 || be.swiglu != 1 {
			t.Fatalf("seam ops matmul=%d swiglu=%d, want 2/1 (down must NOT run on device)", be.matmul, be.swiglu)
		}
		if _, ok := s.halW["kquant-raw:"+names[2]]; ok {
			t.Fatalf("down weight with no device kernel was staged on the backend")
		}
		routedExpertParity(t, "kind-without-device-kernel host fallback", got, want)
	})

	t.Run("vulkan-q5k-down-has-no-kernel", func(t *testing.T) {
		m, names := deviceDownExpertModel(t, kindQ5K, H, I)
		if !SupportsHALKQuant(kindQ5K) {
			t.Fatalf("fixture assumption broken: %s does not advertise HAL support", kindQ5K)
		}
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}

		var got []float32
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("Q5_K down on a Vulkan-like backend PANICKED instead of declining: %v", r)
				}
			}()
			got = expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
		}()

		if be.matmuls != 2 || be.swiglu != 1 {
			t.Fatalf("seam ops matmul=%d swiglu=%d, want 2/1 (Q5_K down must NOT run on device)", be.matmuls, be.swiglu)
		}
		if be.uploads[compute.Q5_K] != 0 {
			t.Fatalf("Q5_K down weight was staged on the backend: q5_k uploads=%d, want 0", be.uploads[compute.Q5_K])
		}
		if _, ok := s.halW["kquant-raw:"+names[2]]; ok {
			t.Fatalf("Q5_K down weight with no device kernel was staged on the backend")
		}
		routedExpertParity(t, "vulkan-q5k-down host fallback", got, want)

		if len(be.weights) == 0 {
			t.Fatalf("backend dtype predicate was never consulted")
		}
	})

	t.Run("vulkan-q6k-down-runs-on-device", func(t *testing.T) {
		m, names := deviceDownExpertModel(t, kindQ6K, H, I)
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}

		got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})

		if be.matmuls != 3 || be.swiglu != 1 {
			t.Fatalf("device ops matmul=%d swiglu=%d, want 3/1 (Q6_K down must run on device)", be.matmuls, be.swiglu)
		}
		desc, ok := LookupQuantDescriptor(kindQ6K)
		if !ok {
			t.Fatalf("no descriptor for Q6_K")
		}
		if be.uploads[desc.Dtype()] != 1 {
			t.Fatalf("Q6_K down uploads=%d, want 1", be.uploads[desc.Dtype()])
		}
		if _, ok := s.halW["kquant-raw:"+names[2]]; !ok {
			t.Fatalf("Q6_K down_proj not staged verbatim by weightHALKQuant")
		}
		routedExpertParity(t, "vulkan-q6k-down device", got, want)
	})
}

func q2kFixtureTensor(out, in int, seed uint64) *kQuantTensor {
	nblk := in / qkK
	raw := make([]byte, out*nblk*q2kBlockBytes)
	lcgBytes(raw, seed)
	pinResidentQuantScales(raw, out, nblk, kindQ2K)
	return &kQuantTensor{out: out, in: in, nblk: nblk, kind: kindQ2K, raw: raw}
}

func TestExpertSwiGLUDeviceQ2KGateUpResident(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	for _, tc := range []struct {
		name  string
		downK kQuantKind
	}{
		{name: "non-hal-down-declines", downK: kindIQ4XS},
		{name: "q3k-down-device", downK: kindQ3K},
		{name: "q2k-down-device", downK: kindQ6K},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const H, I = 256, 256
			cfg := expertHALTestConfig(H)
			cfg.IntermediateSize = I
			cfg.MoEIntermediateSize = I
			m := NewSyntheticMoE(cfg)
			names := [3]string{
				expertName(0, 0, "gate_proj.weight"),
				expertName(0, 0, "up_proj.weight"),
				expertName(0, 0, "down_proj.weight"),
			}
			m.q4kw = map[string]*q4kTensor{}
			m.kqw = map[string]*kQuantTensor{
				names[0]: q2kFixtureTensor(I, H, 0x13357),
				names[1]: q2kFixtureTensor(I, H, 0x13358),
			}
			switch tc.downK {
			case kindIQ4XS:
				m.kqw[names[2]] = iq4xsFixtureTensor(H, I)
			case kindQ3K:
				m.kqw[names[2]] = q3kFixtureTensor(H, I)
			default:
				m.kqw[names[2]] = deviceDownKQuant(t, kindQ6K, H, I, 403)
			}
			for _, name := range names {
				delete(m.manifest, name)
			}
			x := make([]float32, H)
			for i := range x {
				x[i] = float32((i%19)-9) / 64
			}
			want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

			rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
			be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
			s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

			var got []float32
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("Q2_K gate/up %s PANICKED instead of running or declining: %v", tc.name, r)
					}
				}()
				got = expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
			}()

			wantMatmuls := 2
			if tc.downK == kindQ6K || tc.downK == kindQ3K {
				wantMatmuls = 3
			}
			if be.matmuls != wantMatmuls || be.swiglu != 1 {
				t.Fatalf("seam ops matmul=%d swiglu=%d, want %d/1 (Q2_K gate/up on device)", be.matmuls, be.swiglu, wantMatmuls)
			}
			if be.uploads[compute.Q2_K] < 2 {
				t.Fatalf("Q2_K uploads=%d, want one per gate/up projection", be.uploads[compute.Q2_K])
			}
			if _, ok := s.halW["kquant-raw:"+names[0]]; !ok {
				t.Fatalf("Q2_K gate_proj not staged verbatim; halW holds %d entries", len(s.halW))
			}
			if _, ok := s.halW["kquant-raw:"+names[1]]; !ok {
				t.Fatalf("Q2_K up_proj not staged verbatim; halW holds %d entries", len(s.halW))
			}
			if tc.downK == kindIQ4XS {
				if _, ok := s.halW["kquant-raw:"+names[2]]; ok {
					t.Fatal("IQ4_XS down with no device kernel was staged on the backend")
				}
			}
			routedExpertParity(t, "incremental device Q2_K gate/up "+tc.name, got, want)
		})
	}
}

func TestExpertSwiGLUDeviceQ2KGateUpCheckpointBacked(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	const H, I = 256, 256
	cfg := expertHALTestConfig(H)
	cfg.IntermediateSize = I
	cfg.MoEIntermediateSize = I
	m := NewSyntheticMoE(cfg)
	names := [3]string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 0, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
	}
	tier := NewExpertCheckpointTier(0)
	for i, proj := range []string{"gate_proj", "up_proj"} {
		qt := q2kFixtureTensor(I, H, uint64(0x2000+i))
		if err := tier.AddShard(bytes.NewReader(qt.raw), int64(len(qt.raw)), []FusedExpertTensor{{
			Name: "blk.0.ffn_" + proj + "_exps.weight", Layer: 0, Proj: proj,
			Quant: ExpertCheckpointQ2K, Offset: 0, Experts: 1, Rows: I, Cols: H,
		}}); err != nil {
			t.Fatalf("AddShard over the Q2_K %s slab: %v", proj, err)
		}
	}
	m.expertCheckpoint = tier
	m.q4kw = map[string]*q4kTensor{}
	m.kqw = map[string]*kQuantTensor{names[2]: q3kFixtureTensor(H, I)}
	for _, name := range names {
		delete(m.manifest, name)
	}
	if _, ok := m.residentF32Mat(names[0]); ok {
		t.Fatalf("fixture still resolves %s resident; the tier read is not exercised", names[0])
	}
	if !m.expertCheckpoint.Has(names[0]) || !m.expertCheckpoint.Has(names[1]) {
		t.Fatal("fixture tier does not index Q2_K gate/up; the read cannot resolve")
	}

	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}
	gateQ2 := q2kFixtureTensor(I, H, 0x2000)
	upQ2 := q2kFixtureTensor(I, H, 0x2001)
	downHost := q3kFixtureTensor(H, I)
	want := make([]float32, H)
	{
		g := make([]float32, I)
		u := make([]float32, I)
		kQuantMatRowsRange(gateQ2, x, g, 0, I)
		kQuantMatRowsRange(upQ2, x, u, 0, I)
		fused := make([]float32, I)
		for i := 0; i < I; i++ {
			fused[i] = act(g[i], m.Cfg) * u[i]
		}
		kQuantMatRowsRange(downHost, fused, want, 0, H)
	}

	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}

	got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})

	if be.matmuls != 3 || be.swiglu != 1 {
		t.Fatalf("seam ops matmul=%d swiglu=%d, want 3/1 (checkpoint Q2_K gate/up + resident Q3_K down on device)", be.matmuls, be.swiglu)
	}
	if be.uploads[compute.Q2_K] < 2 {
		t.Fatalf("checkpoint Q2_K uploads=%d, want one per gate/up projection", be.uploads[compute.Q2_K])
	}
	if _, ok := s.halW["kquant-raw:"+names[0]]; !ok {
		t.Fatalf("checkpoint Q2_K gate_proj not staged; halW holds %d entries", len(s.halW))
	}
	if _, ok := s.halW["kquant-raw:"+names[1]]; !ok {
		t.Fatalf("checkpoint Q2_K up_proj not staged; halW holds %d entries", len(s.halW))
	}
	routedExpertParity(t, "checkpoint-backed device Q2_K gate/up", got, want)

	q2Uploads := be.uploads[compute.Q2_K]
	expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
	if be.matmuls != 6 || be.swiglu != 2 {
		t.Fatalf("warm-token device ops matmul=%d swiglu=%d, want 6/2", be.matmuls, be.swiglu)
	}
	if be.uploads[compute.Q2_K] != q2Uploads {
		t.Fatalf("warm token re-uploaded the checkpoint Q2_K weights: %d -> %d", q2Uploads, be.uploads[compute.Q2_K])
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestExpertDownDeviceWeightStagesCheckpointTier(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	const H, I = 256, 256
	cfg := expertHALTestConfig(H)
	cfg.IntermediateSize = I
	cfg.MoEIntermediateSize = I
	m := NewSyntheticMoE(cfg)
	names := [3]string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 0, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
	}
	tier := NewExpertCheckpointTier(0)
	down := q3kFixtureTensor(H, I)
	if err := tier.AddShard(bytes.NewReader(down.raw), int64(len(down.raw)), []FusedExpertTensor{{
		Name: "blk.0.ffn_down_exps.weight", Layer: 0, Proj: "down_proj",
		Quant: ExpertCheckpointQ3K, Offset: 0, Experts: 1, Rows: H, Cols: I,
	}}); err != nil {
		t.Fatalf("AddShard over the Q3_K down slab: %v", err)
	}
	m.expertCheckpoint = tier
	m.q4kw = map[string]*q4kTensor{}
	m.kqw = map[string]*kQuantTensor{}
	for _, name := range names {
		delete(m.manifest, name)
	}
	if !m.expertCheckpoint.Has(names[2]) {
		t.Fatal("fixture tier does not index the Q3_K down; the tier read cannot resolve")
	}

	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
	s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
	gotW, release, ok := s.q4kExpertDownDeviceWeight(names[2])
	if !ok {
		t.Fatal("q4kExpertDownDeviceWeight declined a stageable checkpoint Q3_K down")
	}
	defer release()
	if gotW.Dtype != compute.Q3_K {
		t.Fatalf("staged checkpoint down dtype = %v, want Q3_K", gotW.Dtype)
	}
	if _, staged := s.halW["kquant-raw:"+names[2]]; !staged {
		t.Fatalf("checkpoint Q3_K down %s was not staged device-side", names[2])
	}
}

func TestExpertSwiGLUDeviceQ2KGateUpDeclinesCleanly(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	const H, I = 256, 256
	buildModel := func() (*Model, [3]string) {
		cfg := expertHALTestConfig(H)
		cfg.IntermediateSize = I
		cfg.MoEIntermediateSize = I
		m := NewSyntheticMoE(cfg)
		names := [3]string{
			expertName(0, 0, "gate_proj.weight"),
			expertName(0, 0, "up_proj.weight"),
			expertName(0, 0, "down_proj.weight"),
		}
		m.q4kw = map[string]*q4kTensor{}
		m.kqw = map[string]*kQuantTensor{
			names[0]: q2kFixtureTensor(I, H, 0x3001),
			names[1]: q2kFixtureTensor(I, H, 0x3002),
			names[2]: deviceDownKQuant(t, kindQ6K, H, I, 403),
		}
		for _, name := range names {
			delete(m.manifest, name)
		}
		return m, names
	}

	t.Run("q3k-gate-up-no-hal-descriptor", func(t *testing.T) {
		m, names := buildModel()
		m.kqw[names[0]] = iq4xsFixtureTensor(I, H)
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		want := expertSwiGLU(m, 0, 0, x, residentKernel{m})
		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
		got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("Q3_K gate/up ran device ops matmul=%d swiglu=%d, want 0/0 (host fallback)", be.matmuls, be.swiglu)
		}
		routedExpertParity(t, "q3k gate/up host fallback", got, want)
	})

	t.Run("backend-without-q2k-kernel", func(t *testing.T) {
		m, names := buildModel()
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		want := expertSwiGLU(m, 0, 0, x, residentKernel{m})
		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &q4kOnlySeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
		got := expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("Q2_K gate/up ran device ops matmul=%d swiglu=%d, want 0/0 on a Q4_K-only backend", be.matmuls, be.swiglu)
		}
		if be.uploads[compute.Q2_K] != 0 {
			t.Fatalf("Q2_K staged on a backend with no Q2_K kernel: uploads=%d", be.uploads[compute.Q2_K])
		}
		routedExpertParity(t, "no-q2k-kernel host fallback", got, want)
		_ = names
	})

	t.Run("gelu-expert-declines", func(t *testing.T) {
		m, _ := buildModel()
		m.Cfg.ActGeluTanh = true
		x := make([]float32, H)
		for i := range x {
			x[i] = float32((i%19)-9) / 64
		}
		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
		expertSwiGLU(m, 0, 0, x, sessionQ4KKernel{s: s})
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("GELU expert ran device ops matmul=%d swiglu=%d, want 0/0", be.matmuls, be.swiglu)
		}
	})

	t.Run("biased-projection-declines", func(t *testing.T) {
		m, names := buildModel()
		m.manifest[names[0][:len(names[0])-len("weight")]+"bias"] = tensorMeta{Shape: []int{I}}
		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
		x := make([]float32, H)
		if _, _, _, _, _, ok := expertInputDeviceAdmitted(s, names[0], names[1], x, H); ok {
			t.Fatal("biased gate projection was admitted to the device seam; want a clean decline")
		}
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("biased gate projection ran device ops matmul=%d swiglu=%d, want 0/0", be.matmuls, be.swiglu)
		}
	})

	t.Run("wrong-hidden-width-declines", func(t *testing.T) {
		m, names := buildModel()
		rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		be := &vulkanLikeSeamBackend{expertHALRecordingBackend: rec}
		s := &Session{M: m, Backend: be, halW: map[string]compute.Tensor{}}
		x := make([]float32, H/2)
		if _, _, _, _, _, ok := expertInputDeviceAdmitted(s, names[0], names[1], x, H); ok {
			t.Fatal("wrong-width activation was admitted; want a clean decline")
		}
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("wrong-width activation ran device ops matmul=%d swiglu=%d, want 0/0", be.matmuls, be.swiglu)
		}
	})
}

type q4kOnlySeamBackend struct {
	*expertHALRecordingBackend
}

func (b *q4kOnlySeamBackend) Caps() compute.Caps {
	c := b.expertHALRecordingBackend.Backend.Caps()
	c.UploadDtype = true
	c.DeviceMemory = true
	return c
}

func (b *q4kOnlySeamBackend) SupportsRoutedExpertKQuant() bool { return false }

func (b *q4kOnlySeamBackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	return dt == compute.F32 || dt == compute.Q4_K
}

type nonDeviceSeamBackend struct{ *expertHALRecordingBackend }

func (b *nonDeviceSeamBackend) Caps() compute.Caps {
	c := b.expertHALRecordingBackend.Backend.Caps()
	c.UploadDtype = true
	c.DeviceMemory = false
	return c
}

func (nonDeviceSeamBackend) SupportsRoutedExpertKQuant() bool { return false }

type vulkanLikeSeamBackend struct {
	*expertHALRecordingBackend
	weights []compute.Dtype
}

func (b *vulkanLikeSeamBackend) Caps() compute.Caps {
	c := b.expertHALRecordingBackend.Backend.Caps()
	c.UploadDtype = true
	c.DeviceMemory = true
	return c
}

func (b *vulkanLikeSeamBackend) SupportsRoutedExpertKQuant() bool { return false }

func (b *vulkanLikeSeamBackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	b.weights = append(b.weights, dt)
	switch dt {
	case compute.F32, compute.Q8_0, compute.Q4_K, compute.Q6_K, compute.Q3_K, compute.Q2_K:
		return true
	default:
		return false
	}
}

func q3kFixtureTensor(out, in int) *kQuantTensor {
	nblk := in / qkK
	raw := make([]byte, out*nblk*q3kBlockBytes)
	lcgBytes(raw, 0x13129)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*q3kBlockBytes:]
			binary.LittleEndian.PutUint16(blk[q3kBlockBytes-2:], 0x2800) // d = 2^-6, keeps the oracle finite and nonzero
		}
	}
	return &kQuantTensor{out: out, in: in, nblk: nblk, kind: kindQ3K, raw: raw}
}

func iq4xsFixtureTensor(out, in int) *kQuantTensor {
	nblk := in / qkK
	raw := make([]byte, out*nblk*iq4xsBlockBytes)
	lcgBytes(raw, 0x13677)
	for o := 0; o < out; o++ {
		for b := 0; b < nblk; b++ {
			blk := raw[(o*nblk+b)*iq4xsBlockBytes:]
			binary.LittleEndian.PutUint16(blk[0:], 0x2800) // d = 2^-6
		}
	}
	return &kQuantTensor{out: out, in: in, nblk: nblk, kind: kindIQ4XS, raw: raw}
}
