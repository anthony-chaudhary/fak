package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestExpertEngineDeviceKernelForExpertEncoding(t *testing.T) {
	const H = 256
	m := NewSyntheticMoE(expertHALTestConfig(H))

	m.q4kw = map[string]*q4kTensor{
		expertName(0, 0, "gate_proj.weight"): &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 901), nblk: 1},
		expertName(0, 0, "up_proj.weight"):   &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 902), nblk: 1},
	}
	m.kqw = map[string]*kQuantTensor{
		expertName(0, 1, "gate_proj.weight"): q2kFixtureTensor(H, H, 905),
		expertName(0, 0, "down_proj.weight"): expertHALQ6KTensor(H, H, 903),
	}

	cases := []struct {
		desc string
		name string
		want expertEngine
	}{
		{"Q4_K gate has a device kernel", expertName(0, 0, "gate_proj.weight"), expertEngineDevice},
		{"Q4_K up has a device kernel", expertName(0, 0, "up_proj.weight"), expertEngineDevice},
		{"resident Q2_K gate has a device kernel (the V4.1 mission encoding)", expertName(0, 1, "gate_proj.weight"), expertEngineDevice},
		{"resident Q6_K down has a device kernel (fak#13129 landed)", expertName(0, 0, "down_proj.weight"), expertEngineDevice},
		{"an absent expert weight answers host", expertName(0, 7, "gate_proj.weight"), expertEngineHost},
	}
	for _, c := range cases {
		if got := deviceKernelForExpertEncoding(m, c.name); got != c.want {
			t.Errorf("%s: deviceKernelForExpertEncoding(%q) = %v, want %v", c.desc, c.name, got, c.want)
		}
	}

	mQ3K := NewSyntheticMoE(expertHALTestConfig(H))
	mQ3K.q4kw = nil
	mQ3K.kqw = map[string]*kQuantTensor{
		expertName(0, 0, "down_proj.weight"): q3kFixtureTensor(H, H),
	}
	if got := deviceKernelForExpertEncoding(mQ3K, expertName(0, 0, "down_proj.weight")); got != expertEngineDevice {
		t.Errorf("resident Q3_K down (fak#13677 kernel) = %v, want expertEngineDevice", got)
	}

	if got := deviceKernelForExpertEncoding(nil, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
		t.Errorf("nil model = %v, want expertEngineHost", got)
	}
	if got := deviceKernelForExpertEncoding(&Model{Cfg: m.Cfg}, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
		t.Errorf("model with nil q4kw = %v, want expertEngineHost", got)
	}

	mNonHAL := NewSyntheticMoE(expertHALTestConfig(H))
	mNonHAL.q4kw = nil
	mNonHAL.kqw = map[string]*kQuantTensor{
		expertName(0, 0, "gate_proj.weight"): iq4xsFixtureTensor(H, H),
	}
	if got := deviceKernelForExpertEncoding(mNonHAL, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
		t.Errorf("non-HAL IQ4_XS resident gate = %v, want expertEngineHost (predicate must not bless a kind with no device kernel)", got)
	}

	sNoBackend := &Session{M: m}
	if got := expertEngineForWeight(sNoBackend, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
		t.Errorf("session with no backend = %v, want expertEngineHost", got)
	}
	sBackend := &Session{M: m, Backend: compute.Default()}
	if got := expertEngineForWeight(sBackend, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
		t.Errorf("cpu-ref backend (no DeviceMemory cap) = %v, want expertEngineHost", got)
	}
	if got := expertEngineForWeight(nil, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
		t.Errorf("nil session = %v, want expertEngineHost", got)
	}
}

type splitDeviceEngineBackend struct {
	expertHALRecordingBackend
}

func (b *splitDeviceEngineBackend) SupportsRoutedExpertKQuant() bool { return false }

func TestSplitKernelDeviceEngineMatchesHostCPU(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m, _ := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

	be := &splitDeviceEngineBackend{expertHALRecordingBackend: expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}}
	s := &Session{M: m, Backend: be, Q4K: true, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
	mat := s.glmDsaMatKernel()
	sk, ok := mat.(splitKernel)
	if !ok {
		t.Fatalf("glmDsaMatKernel = %T, want splitKernel for CPUOffloadExperts", mat)
	}
	if _, ok := sk.device.(backendKernel); !ok {
		t.Fatalf("split device side = %T, want backendKernel (the kernel owning the backend)", sk.device)
	}
	if got := expertEngineForWeight(s, expertName(0, 0, "gate_proj.weight")); got != expertEngineDevice {
		t.Fatalf("expertEngineForWeight(Q4_K gate on a device-capable offload session) = %v, want expertEngineDevice", got)
	}
	if _, ok := s.expertSwiGLUHAL(expertName(0, 0, "gate_proj.weight"), expertName(0, 0, "up_proj.weight"), expertName(0, 0, "down_proj.weight"), x); ok {
		t.Fatalf("fixture backend admitted expertSwiGLUHAL — the new split engine branch is not isolated")
	}

	got := expertSwiGLU(m, 0, 0, x, mat)

	if be.matmuls != 2 || be.swiglu != 1 {
		t.Fatalf("split device engine ops matmul=%d swiglu=%d, want exactly 2/1 (down must stay host until fak#13129)", be.matmuls, be.swiglu)
	}
	if be.uploads[compute.Q6_K] != 0 {
		t.Fatalf("split device engine staged a Q6_K down projection (uploads=%d), want 0 (down stays host-resident)", be.uploads[compute.Q6_K])
	}
	if be.uploads[compute.Q4_K] != 2 {
		t.Errorf("device engine staged %d Q4_K gate/up projections, want 2", be.uploads[compute.Q4_K])
	}
	for _, proj := range []string{"gate_proj.weight", "up_proj.weight"} {
		if _, ok := s.halW["q4k:"+expertName(0, 0, proj)]; ok {
			t.Errorf("ring-less offload session memoized %s in halW (unbounded routed-expert residency)", proj)
		}
	}
	if st := s.Q4KExpertStats(); st.RoutedExpertsDeviceHAL != 1 || st.RoutedExpertsOffHAL != 0 {
		t.Errorf("counters device=%d off=%d, want 1/0 (a routed expert executed device-side)", st.RoutedExpertsDeviceHAL, st.RoutedExpertsOffHAL)
	}

	routedExpertParity(t, "split device engine (Q4_K gate/up + SwiGLU device; Q6_K down host)", got, want)
}

func TestSplitKernelDeviceEngineFailClosed(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m, _ := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}
	hostOracle := expertSwiGLU(m, 0, 0, x, residentKernel{m})

	t.Run("no device backend", func(t *testing.T) {
		s := &Session{M: m, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
		mat := s.glmDsaMatKernel()
		sk, ok := mat.(splitKernel)
		if !ok {
			t.Fatalf("glmDsaMatKernel = %T, want splitKernel", mat)
		}
		if _, ok := sk.device.(sessionQ4KKernel); ok {
			t.Fatalf("no-backend split device side unexpectedly carries a session")
		}
		if got := expertEngineForWeight(s, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
			t.Fatalf("no-backend engine = %v, want expertEngineHost", got)
		}
		got := expertSwiGLU(m, 0, 0, x, mat)
		for i := range got {
			if got[i] != hostOracle[i] {
				t.Fatalf("no-backend offload expert diverged at %d (%v != %v) — host arm not byte-for-byte", i, got[i], hostOracle[i])
			}
		}
	})

	t.Run("no device kernel for the encoding", func(t *testing.T) {
		mF32 := NewSyntheticMoE(expertHALTestConfig(H))
		be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		s := &Session{M: mF32, Backend: be, Q4K: true, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
		mat := s.glmDsaMatKernel()
		if got := expertEngineForWeight(s, expertName(0, 0, "gate_proj.weight")); got != expertEngineHost {
			t.Fatalf("engine for an f32-only expert = %v, want expertEngineHost", got)
		}
		ref := expertSwiGLU(mF32, 0, 0, x, residentKernel{mF32})
		before := be.matmuls
		got := expertSwiGLU(mF32, 0, 0, x, mat)
		if be.matmuls != before {
			t.Errorf("device engine fired for an encoding with no device kernel: matmul %d -> %d", before, be.matmuls)
		}
		for i := range got {
			if got[i] != ref[i] {
				t.Fatalf("no-device-kernel expert diverged at %d (%v != %v) — host arm not byte-for-byte", i, got[i], ref[i])
			}
		}
	})

	t.Run("residency is unchanged by the engine choice", func(t *testing.T) {
		hostName := expertName(0, 0, "gate_proj.weight")
		sPlain := &Session{M: m, CPUOffloadExperts: true}
		sDevice := &Session{M: m, Backend: &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}, Q4K: true, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
		plain := sPlain.glmDsaMatKernel().(splitKernel)
		dev := sDevice.glmDsaMatKernel().(splitKernel)
		if plain.onHost(hostName) != dev.onHost(hostName) {
			t.Fatalf("the engine choice changed host-side residency routing for %q", hostName)
		}
		if !plain.onHost(hostName) {
			t.Fatalf("%q is expected to stay host-ROUTED under offload (bytes host-resident)", hostName)
		}
	})
}

func TestSplitDeviceEngineDoesNotUploadOffloadedExperts(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m, _ := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	s := &Session{M: m, Backend: be, Q4K: true, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
	mat := s.glmDsaMatKernel()

	probeBE := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	capable := &Session{M: m, Backend: probeBE, Q4K: true, halW: map[string]compute.Tensor{}}
	if _, ok := capable.expertSwiGLUHAL(expertName(0, 0, "gate_proj.weight"), expertName(0, 0, "up_proj.weight"), expertName(0, 0, "down_proj.weight"), x); !ok {
		t.Fatalf("fixture backend does not admit expertSwiGLUHAL even without offload — the regression check would be vacuous")
	}
	if probeBE.uploads[compute.Q6_K] == 0 {
		t.Fatalf("HAL probe did not stage the Q6_K down — the isolation proof is not exercising the route it claims")
	}

	expertSwiGLU(m, 0, 0, x, mat)

	if be.uploads[compute.Q6_K] != 0 {
		t.Fatalf("offload path uploaded the Q6_K down projection=%d to the device — host-offloaded expert bytes reached device memory", be.uploads[compute.Q6_K])
	}
	for _, key := range []string{"kquant-raw:" + expertName(0, 0, "down_proj.weight")} {
		if _, ok := s.halW[key]; ok {
			t.Fatalf("offload path staged %q resident on the device — residency must stay host-routed", key)
		}
	}
	if be.uploads[compute.Q4_K] != 2 {
		t.Errorf("split device engine staged %d Q4_K gate/up projections, want 2 (the compute did not move)", be.uploads[compute.Q4_K])
	}
	for _, proj := range []string{"gate_proj.weight", "up_proj.weight"} {
		if _, ok := s.halW["q4k:"+expertName(0, 0, proj)]; ok {
			t.Errorf("ring-less offload session memoized %s in halW (unbounded routed-expert residency)", proj)
		}
	}
}

func TestSplitDeviceEngineEdgeCases(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	H := 256
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	newOffloadSession := func(t *testing.T, cfg Config, mutate func(*Model)) (*Model, *Session, *expertHALRecordingBackend) {
		t.Helper()
		m := NewSyntheticMoE(cfg)
		m.q4kw = map[string]*q4kTensor{}
		m.kqw = map[string]*kQuantTensor{}
		m.q4kw[expertName(0, 0, "gate_proj.weight")] = &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 411), nblk: 1}
		m.q4kw[expertName(0, 0, "up_proj.weight")] = &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 412), nblk: 1}
		m.kqw[expertName(0, 0, "down_proj.weight")] = expertHALQ6KTensor(H, H, 413)
		if mutate != nil {
			mutate(m)
		}
		be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		s := &Session{M: m, Backend: be, Q4K: true, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
		return m, s, be
	}

	t.Run("per-expert bias keeps the host arm", func(t *testing.T) {
		cfg := expertHALTestConfig(H)
		m, s, be := newOffloadSession(t, cfg, func(m *Model) {
			m.manifest[expertName(0, 0, "down_proj.bias")] = tensorMeta{Dtype: "F32", Shape: []int{H}, Nbytes: H * 4}
		})
		ref := expertSwiGLU(m, 0, 0, x, residentKernel{m})
		got := expertSwiGLU(m, 0, 0, x, s.glmDsaMatKernel())
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("bias expert took the device engine: matmul=%d swiglu=%d, want 0/0", be.matmuls, be.swiglu)
		}
		for i := range got {
			if got[i] != ref[i] {
				t.Fatalf("bias expert diverged at %d — host arm not byte-for-byte", i)
			}
		}
	})

	t.Run("GELU activation keeps the host arm", func(t *testing.T) {
		cfg := expertHALTestConfig(H)
		cfg.ActGeluTanh = true
		m, s, be := newOffloadSession(t, cfg, nil)
		ref := expertSwiGLU(m, 0, 0, x, residentKernel{m})
		got := expertSwiGLU(m, 0, 0, x, s.glmDsaMatKernel())
		if be.swiglu != 0 {
			t.Fatalf("GELU expert took the device SwiGLU: swiglu=%d, want 0", be.swiglu)
		}
		for i := range got {
			if got[i] != ref[i] {
				t.Fatalf("GELU expert diverged at %d — host arm not byte-for-byte", i)
			}
		}
	})

	t.Run("session without the Q4_K flag takes the host arm", func(t *testing.T) {
		cfg := expertHALTestConfig(H)
		m := NewSyntheticMoE(cfg)
		m.q4kw = map[string]*q4kTensor{
			expertName(0, 0, "gate_proj.weight"): &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 421), nblk: 1},
			expertName(0, 0, "up_proj.weight"):   &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 422), nblk: 1},
		}
		m.kqw = map[string]*kQuantTensor{expertName(0, 0, "down_proj.weight"): expertHALQ6KTensor(H, H, 423)}
		be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
		s := &Session{M: m, Backend: be, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}
		ref := expertSwiGLU(m, 0, 0, x, residentKernel{m})
		got := expertSwiGLU(m, 0, 0, x, s.glmDsaMatKernel())
		if be.matmuls != 0 || be.swiglu != 0 {
			t.Fatalf("s.Q4K=false expert took the device engine: matmul=%d swiglu=%d, want 0/0", be.matmuls, be.swiglu)
		}
		for i := range got {
			if got[i] != ref[i] {
				t.Fatalf("s.Q4K=false expert diverged at %d — host arm not byte-for-byte", i)
			}
		}
	})
}
