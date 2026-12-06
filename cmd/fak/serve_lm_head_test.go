package main

import (
	"encoding/binary"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func TestServeLMHeadReadyLineAbsentWithoutModel(t *testing.T) {
	if got := serveLMHeadReadyLine(nil); got != "" {
		t.Fatalf("no model must emit no lm_head line, got %q", got)
	}
	if got := residentWeightsLiveView(nil, &fakmodel.ResidentReport{TotalResidentBytes: 1}); got != nil {
		t.Fatalf("no model must omit resident_weights, got %+v", got)
	}
}

func TestServeLMHeadReadyLineEmptyModel(t *testing.T) {
	m := &fakmodel.Model{}
	line := serveLMHeadReadyLine(m)
	if !strings.HasPrefix(line, "lm_head=") || !strings.Contains(line, "resident_total=") {
		t.Fatalf("ready line = %q, want lm_head=<route> ... resident_total=", line)
	}
	if got := residentWeightsLiveView(m, nil); got != nil {
		t.Fatalf("missing startup snapshot must omit resident_weights (no fake zeros), got %+v", got)
	}
	if got := residentWeightsLiveView(m, m.ResidentReport()); got != nil {
		t.Fatalf("empty model must omit resident_weights (no fake zeros), got %+v", got)
	}
}

func TestResidentWeightsLiveViewUsesStartupBytesAndLiveRoute(t *testing.T) {
	m := &fakmodel.Model{}
	startup := &fakmodel.ResidentReport{TotalResidentBytes: 42, Q6KEmbedBytes: 7, LMHead: "stale-route"}
	got := residentWeightsLiveView(m, startup)
	if got == nil || got.TotalResidentBytes != 42 || got.Q6KEmbedBytes != 7 {
		t.Fatalf("resident_weights = %+v, want the startup byte split", got)
	}
	if got.LMHead != m.LMHeadRoute() {
		t.Fatalf("lm_head = %q, want the live route %q", got.LMHead, m.LMHeadRoute())
	}
}

type serveLMHeadCUDABackend struct {
	compute.Backend
	maxBuf int64
}

func (b serveLMHeadCUDABackend) Name() string { return "cuda" }

func (b serveLMHeadCUDABackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	c.UploadDtype = true
	return c
}

func (b serveLMHeadCUDABackend) SupportsDeviceWeightDtype(dt compute.Dtype) bool {
	return dt == compute.Q6_K
}

func (b serveLMHeadCUDABackend) MaxWeightBufferBytes() int64 { return b.maxBuf }

func TestServeLMHeadReadyLineCUDAQ6K(t *testing.T) {
	const vocab, hidden = 4, 256
	raw := make([]byte, vocab*(hidden/256)*210)
	for blk := 0; blk < vocab; blk++ {
		binary.LittleEndian.PutUint16(raw[(blk+1)*210-2:], 0x3c00)
	}
	b := fakmodel.NewQuantBuilder(fakmodel.Config{VocabSize: vocab, HiddenSize: hidden}, false)
	if err := b.AddResidentQ6K("lm_head.weight", []int{vocab, hidden}, raw); err != nil {
		t.Fatalf("AddResidentQ6K: %v", err)
	}
	m, err := b.Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if line := serveLMHeadReadyLine(m); !strings.HasPrefix(line, "lm_head=cpu-q6k ") {
		t.Fatalf("unbound ready line = %q, want lm_head=cpu-q6k", line)
	}
	cudaOK := serveLMHeadCUDABackend{Backend: compute.Default(), maxBuf: int64(len(raw)) * 2}
	m.BindHALLMHeadBackend(cudaOK)
	if line := serveLMHeadReadyLine(m); !strings.HasPrefix(line, "lm_head=cuda-q6k ") {
		t.Fatalf("bound CUDA ready line = %q, want lm_head=cuda-q6k", line)
	}
	cudaSmall := serveLMHeadCUDABackend{Backend: compute.Default(), maxBuf: int64(len(raw)) - 1}
	m.BindHALLMHeadBackend(cudaSmall)
	if line := serveLMHeadReadyLine(m); !strings.HasPrefix(line, "lm_head=cpu-q6k ") {
		t.Fatalf("capped CUDA ready line = %q, want lm_head=cpu-q6k", line)
	}
}
