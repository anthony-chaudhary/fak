package main

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=1s lane=default

type b300MockCUDABackend struct {
	compute.Backend
	tier       string
	deviceName string
	freeBytes  int64
}

func (b b300MockCUDABackend) Name() string { return "cuda" }
func (b b300MockCUDABackend) Caps() compute.Caps {
	return compute.Caps{DeviceMemory: true, FusedAttn: true, CapacityProbe: true}
}
func (b b300MockCUDABackend) CUDADeviceReceipt() compute.CUDADeviceReceipt {
	return compute.CUDADeviceReceipt{
		DeviceName: b.deviceName,
		Tier:       b.tier,
	}
}
func (b b300MockCUDABackend) DeviceMemoryInfo() (int64, int64, bool) {
	return b.freeBytes, b.freeBytes, true
}
func (b b300MockCUDABackend) GraphBegin() bool { return false }
func (b b300MockCUDABackend) GraphEndLaunch()  {}
func (b b300MockCUDABackend) GraphAbort()      {}

func newB300MockBackend() b300MockCUDABackend {
	return b300MockCUDABackend{
		Backend:    compute.Pick("cpu-ref"),
		tier:       "sm_103",
		deviceName: "NVIDIA B300",
		freeBytes:  int64(268) << 30,
	}
}

func TestResolveUpCUDASOTADefaultsB300(t *testing.T) {
	be := newB300MockBackend()
	sota := resolveUpCUDASOTADefaults(be, func(string) (string, bool) { return "", false })
	if !sota.Enabled || sota.SM != 103 || !sota.Blackwell || sota.Q4KPrefillArm != "mmq" || !sota.PagedFP8Prefill || !sota.AutoCUDAGraph || !sota.SupportsFP8KV || !sota.NVFP4Eligible {
		t.Fatalf("unexpected B300 SOTA defaults: %+v", sota)
	}
	for _, want := range []string{"sm_103 (Blackwell)", "q4k_arm=mmq", "paged_prefill=fp8", "cuda_graph=true", "fp8_kv=true", "nvfp4=true"} {
		if !strings.Contains(sota.Summary, want) {
			t.Fatalf("B300 SOTA summary %q missing %q", sota.Summary, want)
		}
	}

	off := resolveUpCUDASOTADefaults(be, func(k string) (string, bool) {
		if k == "FAK_CUDA_SOTA_DEFAULTS" {
			return "0", true
		}
		return "", false
	})
	if off.Enabled {
		t.Fatalf("expected FAK_CUDA_SOTA_DEFAULTS=0 to disable SOTA defaults: %+v", off)
	}

	graphOff := resolveUpCUDASOTADefaults(be, func(k string) (string, bool) {
		if k == "FAK_CUDA_GRAPH" {
			return "0", true
		}
		return "", false
	})
	if !graphOff.Enabled || graphOff.AutoCUDAGraph {
		t.Fatalf("expected FAK_CUDA_GRAPH=0 to disable AutoCUDAGraph while keeping SOTA defaults: %+v", graphOff)
	}
}

func TestUpConfigureCUDAGraphAndMMQB300(t *testing.T) {
	t.Setenv("FAK_CUDA_GRAPH", "")
	t.Setenv("FAK_CUDA_MMQ", "")
	t.Setenv("FAK_CUDA_SOTA_DEFAULTS", "")

	be := newB300MockBackend()
	m := &fakmodel.Model{
		Cfg: fakmodel.Config{
			NumLayers:  32,
			NumHeads:   32,
			NumKVHeads: 8,
			HeadDim:    128,
		},
	}

	graphActive, graphReason, mmqArm, mmqActive, mmqReason := upConfigureCUDAGraphAndMMQ(be, m, true, 32768, int64(268)<<30)
	if !graphActive {
		t.Fatalf("expected CUDA graph active on B300 sm_103, got false (%s)", graphReason)
	}
	if !mmqActive || mmqArm != "mmq" {
		t.Fatalf("expected Q4_K MMQ active with arm=mmq on B300 sm_103, got active=%v arm=%q (%s)", mmqActive, mmqArm, mmqReason)
	}
	if !strings.Contains(mmqReason, "sm_103 (Blackwell)") || !strings.Contains(mmqReason, "paged_prefill=fp8") {
		t.Fatalf("mmqReason %q missing B300 SOTA capability summary", mmqReason)
	}

	t.Setenv("FAK_CUDA_GRAPH", "0")
	graphOff, graphOffReason, _, mmqStillOn, _ := upConfigureCUDAGraphAndMMQ(be, m, true, 32768, int64(268)<<30)
	if graphOff || !strings.Contains(graphOffReason, "FAK_CUDA_GRAPH=0") {
		t.Fatalf("expected FAK_CUDA_GRAPH=0 to disable graph, got active=%v reason=%q", graphOff, graphOffReason)
	}
	if !mmqStillOn {
		t.Fatal("expected MMQ to remain active when only FAK_CUDA_GRAPH=0 is set")
	}
}

func TestServeCUDAGraphKVB300AutoDefault(t *testing.T) {
	be := newB300MockBackend()
	dense := fakmodel.Config{
		NumLayers:        2,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		HiddenSize:       32,
		IntermediateSize: 64,
		VocabSize:        64,
	}

	capOn, msgOn, on := serveCUDAGraphKV(false, func(string) string { return "" }, be, &dense, 32768)
	if !on || capOn != 32768 || !strings.Contains(msgOn, "sm_103 SOTA default") {
		t.Fatalf("expected sm_103 auto CUDA graph, got on=%v cap=%d msg=%q", on, capOn, msgOn)
	}

	_, _, off := serveCUDAGraphKV(false, func(k string) string {
		if k == "FAK_CUDA_GRAPH" {
			return "0"
		}
		return ""
	}, be, &dense, 32768)
	if off {
		t.Fatal("expected FAK_CUDA_GRAPH=0 to disable auto CUDA graph on B300")
	}
}
