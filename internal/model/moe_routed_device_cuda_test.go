//go:build cuda

package model

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestCUDAGLMDsaRoutedExpertsExecuteOnDevice(t *testing.T) {
	be := cudaExpertBackend(t)

	routed, ok := be.(interface{ SupportsRoutedExpertKQuant() bool })
	if !ok || !routed.SupportsRoutedExpertKQuant() {
		t.Fatalf("registered cuda backend does not advertise SupportsRoutedExpertKQuant (implements=%v) — routed GLM-5.2 experts would run host-resident, the #5111 dead-path condition", ok)
	}

	const tokens = 4
	m, names := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	want := expertSwiGLU(m, 0, 0, x, residentKernel{m})

	s := &Session{M: m, Backend: be, Q4K: true, halW: map[string]compute.Tensor{}}
	defer s.Close()
	mat := s.glmDsaMatKernel()
	if _, ok := mat.(backendKernel); !ok {
		t.Fatalf("live decode matKernel = %T, want backendKernel (the kernel decodeBandGLMDsa builds)", mat)
	}

	var got []float32
	for i := 0; i < tokens; i++ {
		got = expertSwiGLU(m, 0, 0, x, mat)
	}

	for _, key := range []string{"q4k:" + names[0], "q4k:" + names[1], "kquant-raw:" + names[2]} {
		if _, ok := s.halW[key]; !ok {
			t.Fatalf("expert weight %q is not device-resident; halW holds %d entries", key, len(s.halW))
		}
	}

	st := s.Q4KExpertStats()
	if st.RoutedExpertsDeviceHAL != tokens || st.RoutedExpertsOffHAL != 0 {
		t.Fatalf("routed experts on device: device_hal=%d off_hal=%d, want %d/0 — the resident routed path did not run on this GPU (#5111 dead-path condition; tok/s alone would not have shown it)",
			st.RoutedExpertsDeviceHAL, st.RoutedExpertsOffHAL, tokens)
	}

	cos := glmDsaCosine(got, want)
	const floor = 0.997
	if math.IsNaN(cos) || math.IsInf(cos, 0) || cos < floor {
		t.Fatalf("routed expert device/host cosine %.8f < %.3f", cos, floor)
	}

	t.Logf("GLM-MoE-DSA routed experts through the LIVE decode kernel (glmDsaMatKernel -> backendKernel -> expertSwiGLUHAL; q4_k_m mixture: Q4_K gate/up + raw Q6_K down) on cuda backend: cosine=%.6f routed_experts_device_hal=%d routed_experts_off_hal=%d device_hal_fraction=%.6f tier=%s class=%s",
		cos, st.RoutedExpertsDeviceHAL, st.RoutedExpertsOffHAL, st.RoutedExpertDeviceHALFraction(), be.Tier(), be.Class())
}
