//go:build !(darwin && arm64 && cgo)

package hil

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

// fak-test:runtime fast est=20ms lane=default
func TestParseNVIDIASMICSV(t *testing.T) {
	tests := []struct {
		name     string
		raw      string
		wantOK   bool
		wantInfo nvidiaSMIInfo
	}{
		{
			name:   "rtx 4070 single gpu",
			raw:    "NVIDIA GeForce RTX 4070, 12282, 8.9, 560.94, GPU-11111111-2222-3333-4444-555555555555\n",
			wantOK: true,
			wantInfo: nvidiaSMIInfo{
				Name:          "NVIDIA GeForce RTX 4070",
				MemoryMiB:     12282,
				ComputeCap:    "8.9",
				DriverVersion: "560.94",
				UUID:          "GPU-11111111-2222-3333-4444-555555555555",
			},
		},
		{
			name:   "multi gpu selects first",
			raw:    "\nNVIDIA RTX 5080, 16384, 12.0, 570.12, GPU-aaaa\nNVIDIA GeForce RTX 4070, 12282, 8.9, 570.12, GPU-bbbb\n",
			wantOK: true,
			wantInfo: nvidiaSMIInfo{
				Name:          "NVIDIA RTX 5080",
				MemoryMiB:     16384,
				ComputeCap:    "12.0",
				DriverVersion: "570.12",
				UUID:          "GPU-aaaa",
			},
		},
		{
			name:   "empty output",
			raw:    "   \n\n",
			wantOK: false,
		},
		{
			name:   "malformed too few columns",
			raw:    "NVIDIA GeForce RTX 4070, 12282\n",
			wantOK: false,
		},
		{
			name:   "na device name rejected",
			raw:    "[N/A], [N/A], [N/A], [N/A], [N/A]\n",
			wantOK: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := parseNVIDIASMICSV(tc.raw)
			if ok != tc.wantOK {
				t.Fatalf("parseNVIDIASMICSV() ok = %t, want %t (got=%+v)", ok, tc.wantOK, got)
			}
			if ok && got != tc.wantInfo {
				t.Fatalf("parseNVIDIASMICSV() = %+v, want %+v", got, tc.wantInfo)
			}
		})
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestFormatComputeCapSM(t *testing.T) {
	tests := []struct {
		in   string
		want string
	}{
		{in: "8.9", want: "sm_89"},
		{in: " 8.6 ", want: "sm_86"},
		{in: "10.0", want: "sm_100"},
		{in: "7.5", want: "sm_75"},
		{in: "[N/A]", want: ""},
		{in: "", want: ""},
		{in: "8", want: ""},
		{in: "bad.cap", want: ""},
	}
	for _, tc := range tests {
		if got := formatComputeCapSM(tc.in); got != tc.want {
			t.Errorf("formatComputeCapSM(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestProbeCUDAFallbackWhenUnavailable(t *testing.T) {
	orig := runNVIDIASMIQuery
	runNVIDIASMIQuery = func(context.Context) (string, error) {
		return "", errors.New("nvidia-smi not found")
	}
	t.Cleanup(func() { runNVIDIASMIQuery = orig })

	if _, ok := probeCUDAHardware(); ok {
		t.Fatal("probeCUDAHardware() returned ok=true when nvidia-smi failed")
	}

	hw := probePlatformHardware()
	if hw.Kind != HardwareCPUSIMD || hw.PhysicalAvailable {
		t.Fatalf("expected honest CPU fallback when nvidia-smi unavailable, got %+v", hw)
	}
	if hw.Details["execution_mode"] != "host_cpu_reference" {
		t.Errorf("expected execution_mode=host_cpu_reference, got %q", hw.Details["execution_mode"])
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestCUDADriverFailureDoesNotFallbackToCPU(t *testing.T) {
	origOpen := openCUDADriverFn
	openCUDADriverFn = func() (cudaDriver, error) {
		return nil, errors.New("simulated nvcuda.dll load failure")
	}
	t.Cleanup(func() { openCUDADriverFn = origOpen })

	hw := HardwareInfo{
		Kind:              HardwareCUDA,
		DeviceName:        "NVIDIA GeForce RTX 4070",
		Architecture:      "sm_89",
		PhysicalAvailable: true,
		Details:           map[string]string{"execution_mode": "cuda_physical"},
	}

	for _, kind := range DefaultMicroDoses() {
		res := runPlatformMicroDose(kind, hw)
		if res.Passed || res.OutputVerified {
			t.Fatalf("dose %s passed despite driver failure: %+v", kind, res)
		}
		if !res.Hardware.PhysicalAvailable || res.Hardware.Kind != HardwareCUDA {
			t.Fatalf("dose %s silently fell back to non-CUDA hardware: %+v", kind, res.Hardware)
		}
		if !strings.Contains(res.Detail, "CUDA physical execution failed") {
			t.Errorf("dose %s detail missing honest failure message: %q", kind, res.Detail)
		}
	}
}

// fak-test:runtime fast est=500ms lane=default
func TestCUDALivePhysicalExecution(t *testing.T) {
	hw, ok := probeCUDAHardware()
	if !ok {
		t.Skip("no physical NVIDIA GPU detected on local host")
	}
	if !hw.PhysicalAvailable || hw.Kind != HardwareCUDA {
		t.Fatalf("probeCUDAHardware() returned invalid hardware: %+v", hw)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	report := RunMicroDoses(ctx)
	if report.Hardware.Kind != HardwareCUDA || !report.Hardware.PhysicalAvailable {
		t.Fatalf("expected physical CUDA report hardware, got %+v", report.Hardware)
	}
	if !report.BiasTowardHardware {
		t.Error("expected BiasTowardHardware == true on physical CUDA GPU")
	}
	if !report.AllPassed {
		t.Fatalf("expected AllPassed == true on physical CUDA GPU; guidance=%s", report.Guidance)
	}
	for _, dose := range report.MicroDoses {
		if !dose.Passed || !dose.OutputVerified {
			t.Errorf("CUDA dose %s failed: %+v", dose.Kind, dose)
		}
		if !dose.Hardware.PhysicalAvailable || dose.Hardware.Kind != HardwareCUDA {
			t.Errorf("CUDA dose %s missing physical CUDA identity: %+v", dose.Kind, dose.Hardware)
		}
		if dose.DurationMicros >= 500000 {
			t.Errorf("CUDA dose %s exceeded 500ms budget: %d us", dose.Kind, dose.DurationMicros)
		}
	}
}
