package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func TestRoutedExpertDeviceHALCountersDiscriminateTheLiveRoute(t *testing.T) {
	const tokens = 3
	m, _ := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	newRec := func() *expertHALRecordingBackend {
		return &expertHALRecordingBackend{Backend: compute.Default(), uploads: map[compute.Dtype]int{}}
	}

	cases := []struct {
		name       string
		wrap       func(*expertHALRecordingBackend) compute.Backend
		wantDevice int64
		wantOff    int64
		wantFrac   float64
	}{
		{"routed-capable", func(r *expertHALRecordingBackend) compute.Backend { return r }, tokens, 0, 1},
		{"capability-off", func(r *expertHALRecordingBackend) compute.Backend { return &routedIncapableBackend{r} }, 0, tokens, 0},
	}

	for _, tc := range cases {
		rec := newRec()
		s := &Session{M: m, Backend: tc.wrap(rec), Q4K: true, halW: map[string]compute.Tensor{}}
		mat := s.glmDsaMatKernel()
		if _, ok := mat.(backendKernel); !ok {
			t.Fatalf("%s: matKernel = %T, want backendKernel (the kernel decodeBandGLMDsa builds)", tc.name, mat)
		}
		for i := 0; i < tokens; i++ {
			expertSwiGLU(m, 0, 0, x, mat)
		}

		got := s.Q4KExpertStats()
		if got.RoutedExpertsDeviceHAL != tc.wantDevice || got.RoutedExpertsOffHAL != tc.wantOff {
			t.Errorf("%s: device_hal=%d off_hal=%d, want %d/%d",
				tc.name, got.RoutedExpertsDeviceHAL, got.RoutedExpertsOffHAL, tc.wantDevice, tc.wantOff)
		}
		if f := got.RoutedExpertDeviceHALFraction(); f != tc.wantFrac {
			t.Errorf("%s: device-HAL fraction=%v, want %v", tc.name, f, tc.wantFrac)
		}
		if total := got.RoutedExpertsDeviceHAL + got.RoutedExpertsOffHAL; total != tokens {
			t.Errorf("%s: device_hal+off_hal=%d, want %d — an expert took an unrecorded route", tc.name, total, tokens)
		}
		if int64(rec.swiglu) != got.RoutedExpertsDeviceHAL {
			t.Errorf("%s: backend recorded %d device SwiGLUs but the counter claims %d",
				tc.name, rec.swiglu, got.RoutedExpertsDeviceHAL)
		}
	}
}

func TestRoutedExpertDeviceHALCountersIgnoreSessionlessKernels(t *testing.T) {
	m, _ := q4kmRoutedExpertModel(t)
	H := m.Cfg.HiddenSize
	x := make([]float32, H)
	for i := range x {
		x[i] = float32((i%19)-9) / 64
	}

	s := &Session{M: m} // no Backend => glmDsaMatKernel returns the sessionless host kernel
	mat := s.glmDsaMatKernel()
	if _, ok := mat.(backendKernel); ok {
		t.Fatalf("matKernel = %T, want a sessionless host kernel for a Session with no Backend", mat)
	}
	expertSwiGLU(m, 0, 0, x, mat) // must not panic on the nil-session recorders

	got := s.Q4KExpertStats()
	if got.RoutedExpertsDeviceHAL != 0 || got.RoutedExpertsOffHAL != 0 {
		t.Errorf("sessionless kernel recorded device_hal=%d off_hal=%d, want 0/0",
			got.RoutedExpertsDeviceHAL, got.RoutedExpertsOffHAL)
	}
	if f := got.RoutedExpertDeviceHALFraction(); f != 0 {
		t.Errorf("empty-denominator fraction=%v, want 0 (not NaN)", f)
	}
}
