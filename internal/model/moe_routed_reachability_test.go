package model

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestRoutedExpertReachableFromGLMDsaMatKernel(t *testing.T) {
	cfg := expertHALTestConfig(64)
	m := NewSyntheticMoE(cfg)

	capable := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}

	cases := []struct {
		name string
		s    *Session
		want bool
	}{
		{"capable-backend-resident", &Session{M: m, Backend: capable, halW: map[string]compute.Tensor{}}, true},
		{"capable-backend-offload-host-pinned", &Session{M: m, Backend: capable, CPUOffloadExperts: true, halW: map[string]compute.Tensor{}}, false},
		{"non-routed-cpuref-backend", &Session{M: m, Backend: compute.Default(), halW: map[string]compute.Tensor{}}, false},
		{"host-only-no-backend", &Session{M: m}, false},
	}

	for _, tc := range cases {
		mat := tc.s.glmDsaMatKernel()
		if got := routedExpertKQuantActive(mat); got != tc.want {
			t.Errorf("%s: routedExpertKQuantActive(glmDsaMatKernel()=%T) = %v, want %v", tc.name, mat, got, tc.want)
		}
	}
}

func q4kmRoutedExpertModel(t *testing.T) (*Model, [3]string) {
	t.Helper()
	const H = 256
	m := NewSyntheticMoE(expertHALTestConfig(H))
	names := [3]string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 0, "up_proj.weight"),
		expertName(0, 0, "down_proj.weight"),
	}
	m.q4kw = map[string]*q4kTensor{}
	m.kqw = map[string]*kQuantTensor{}
	for i, name := range names[:2] {
		m.q4kw[name] = &q4kTensor{out: H, in: H, raw: routedExpertRawQ4K(t, H, H, 401+i), nblk: 1}
	}
	m.kqw[names[2]] = expertHALQ6KTensor(H, H, 403)
	for _, name := range names {
		delete(m.manifest, name)
	}
	return m, names
}

func routedExpertRawQ4K(t *testing.T, out, in, seed int) []byte {
	t.Helper()
	raw := buildRawQ4K(t, out, in, seed)
	for b := 0; b+q4kBlockBytes <= len(raw); b += q4kBlockBytes {
		for s := 0; s < 2; s++ {
			raw[b+s*2+1] = (raw[b+s*2+1] & 0x83) | byte(9<<2)
		}
	}
	return raw
}

func routedExpertParity(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: output len=%d, want %d", label, len(got), len(want))
	}
	var maxAbs, scale float64
	for i := range want {
		if v := float64(got[i]); math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("%s: output[%d]=%v", label, i, got[i])
		}
		if d := math.Abs(float64(got[i] - want[i])); d > maxAbs {
			maxAbs = d
		}
		if a := math.Abs(float64(want[i])); a > scale {
			scale = a
		}
	}
	if scale == 0 {
		t.Fatalf("%s: host oracle is all-zero — a vacuous parity comparison", label)
	}
	const relTol = 1e-5
	rel := maxAbs / math.Max(1, scale)
	if rel > relTol {
		t.Fatalf("%s: parity rel=%g > %g (maxAbs=%g, scale=%g)", label, rel, relTol, maxAbs, scale)
	}
	t.Logf("%s: parity rel=%g (bound %g) maxAbs=%g scale=%g", label, rel, relTol, maxAbs, scale)
}

func TestGLMDsaMatKernelRoutedExpertRunsOnDevice(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m, names := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

	be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}
	mat := s.glmDsaMatKernel()
	if _, ok := mat.(backendKernel); !ok {
		t.Fatalf("live decode matKernel = %T, want backendKernel (the kernel decodeBandGLMDsa builds)", mat)
	}

	got := expertSwiGLU(m, 0, 0, x, mat)

	if be.matmuls != 3 || be.swiglu != 1 {
		t.Fatalf("device expert ops matmul=%d swiglu=%d, want 3/1 (pre-#5111 this exact call ran 2/0: down_proj and the SwiGLU stayed host)", be.matmuls, be.swiglu)
	}
	if be.uploads[compute.Q4_K] != 2 || be.uploads[compute.Q6_K] != 1 {
		t.Fatalf("resident expert uploads q4_k=%d q6_k=%d, want 2/1 (gate+up from q4kw, down from kqw)", be.uploads[compute.Q4_K], be.uploads[compute.Q6_K])
	}
	if be.uploads[compute.F16] != 0 {
		t.Fatalf("expanded F16 uploads=%d, want 0 — k-quant residency must stay at checkpoint size", be.uploads[compute.F16])
	}
	for _, key := range []string{"q4k:" + names[0], "q4k:" + names[1], "kquant-raw:" + names[2]} {
		if _, ok := s.halW[key]; !ok {
			t.Fatalf("expert weight %q is not device-resident; halW holds %d entries", key, len(s.halW))
		}
	}
	routedExpertParity(t, "glm_moe_dsa routed expert (Q4_K gate/up + Q6_K down)", got, want)

	expertSwiGLU(m, 0, 0, x, mat)
	if be.uploads[compute.Q4_K] != 2 || be.uploads[compute.Q6_K] != 1 {
		t.Fatalf("warm token restaged resident weights: q4_k=%d q6_k=%d, want 2/1", be.uploads[compute.Q4_K], be.uploads[compute.Q6_K])
	}
	if be.matmuls != 6 || be.swiglu != 2 {
		t.Fatalf("two-token device ops matmul=%d swiglu=%d, want 6/2", be.matmuls, be.swiglu)
	}
}

func TestGLMDsaMatKernelStagesRoutedKQuantDownProj(t *testing.T) {
	m, names := q4kmRoutedExpertModel(t)
	dn := names[2]
	H, I := m.Cfg.HiddenSize, m.Cfg.expertIntermediate()

	g := make([]float32, I)
	for i := range g {
		g[i] = float32((i%23)-11) / 96
	}
	host := residentKernel{m}
	want := host.mul(dn, host.prep(g), H, I)

	be := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}
	mat := s.glmDsaMatKernel()
	got := mat.mul(dn, mat.prep(g), H, I)

	if be.matmuls != 1 || be.uploads[compute.Q6_K] != 1 {
		t.Fatalf("kqw branch of backendKernel.mul: matmul=%d q6_k uploads=%d, want 1/1 (pre-#5111 it returned the host kQuantMatRows at 0/0)", be.matmuls, be.uploads[compute.Q6_K])
	}
	if _, ok := s.halW["kquant-raw:"+dn]; !ok {
		t.Fatalf("down_proj was not staged verbatim by weightHALKQuant; halW holds %d entries", len(s.halW))
	}
	if be.uploads[compute.F16] != 0 {
		t.Fatalf("expanded F16 uploads=%d, want 0 — the raw Q6_K bytes stage as-is", be.uploads[compute.F16])
	}
	routedExpertParity(t, "backendKernel.mul Q6_K down_proj", got, want)

	mat.mul(dn, mat.prep(g), H, I)
	if be.uploads[compute.Q6_K] != 1 || be.matmuls != 2 {
		t.Fatalf("warm k-quant mul: q6_k uploads=%d matmul=%d, want 1/2", be.uploads[compute.Q6_K], be.matmuls)
	}
}

type routedIncapableBackend struct{ *expertHALRecordingBackend }

func (routedIncapableBackend) SupportsRoutedExpertKQuant() bool { return false }

func (routedIncapableBackend) SupportsDeviceWeightDtype(compute.Dtype) bool { return false }

func TestGLMDsaMatKernelRoutedExpertStaysHostWithoutCapability(t *testing.T) {
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	m, _ := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}
	want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

	rec := &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	s := &Session{M: m, Backend: &routedIncapableBackend{rec}, Q4K: true, halW: map[string]compute.Tensor{}}
	mat := s.glmDsaMatKernel()
	if _, ok := mat.(backendKernel); !ok {
		t.Fatalf("matKernel = %T, want backendKernel", mat)
	}
	if routedExpertKQuantActive(mat) {
		t.Fatal("routedExpertKQuantActive is true for a backend that declines the capability")
	}

	got := expertSwiGLU(m, 0, 0, x, mat)

	if rec.matmuls != 2 || rec.swiglu != 0 {
		t.Fatalf("capability-off ops matmul=%d swiglu=%d, want 2/0", rec.matmuls, rec.swiglu)
	}
	if rec.uploads[compute.Q6_K] != 0 {
		t.Fatalf("capability-off staged the k-quant down_proj on the device: q6_k uploads=%d, want 0", rec.uploads[compute.Q6_K])
	}
	routedExpertParity(t, "capability-off host fallback", got, want)
}
