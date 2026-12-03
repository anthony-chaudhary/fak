package model

import (
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type stubPagedKVBackend struct {
	compute.Backend
	name       string
	pagedKV    compute.KVStore
	pagedOK    bool
	pagedCalls int
	lastCfg    compute.KVConfig
}

func (b *stubPagedKVBackend) Name() string { return b.name }

func (b *stubPagedKVBackend) NewPagedKV(cfg compute.KVConfig) (compute.KVStore, bool) {
	b.pagedCalls++
	b.lastCfg = cfg
	return b.pagedKV, b.pagedOK
}

type stubNonPagedBackend struct {
	compute.Backend
	name string
}

func (b *stubNonPagedBackend) Name() string { return b.name }

func TestHALPagedKVUsesPagedKVBackend(t *testing.T) {
	t.Setenv("FAK_PAGED_KV", "1")
	cfg := Config{
		HiddenSize: 64,
		NumLayers:  2,
		NumHeads:   2,
		NumKVHeads: 2,
		HeadDim:    32,
	}
	cpu := compute.Pick("cpu-ref")
	want := cpu.NewKV(halKVConfig(cfg))
	defer want.Free()

	be := &stubPagedKVBackend{
		Backend: cpu,
		name:    "cuda",
		pagedKV: want,
		pagedOK: true,
	}
	got := newHALKVStoreAt(be, cfg, compute.KVPrecisionF32)
	if got != want {
		t.Fatalf("newHALKVStoreAt returned %T, want stubbed paged store", got)
	}
	if be.pagedCalls != 1 {
		t.Fatalf("NewPagedKV calls = %d, want 1", be.pagedCalls)
	}
	if be.lastCfg.Precision != compute.KVPrecisionF32 || be.lastCfg.HeadDim != 32 {
		t.Fatalf("NewPagedKV cfg = %+v, want f32 hd=32", be.lastCfg)
	}
}

func TestHALPagedKVRejectsIneligiblePagedKVBackend(t *testing.T) {
	t.Setenv("FAK_PAGED_KV", "1")
	cfg := Config{
		HiddenSize: 144,
		NumLayers:  1,
		NumHeads:   2,
		NumKVHeads: 2,
		HeadDim:    72,
	}
	be := &stubPagedKVBackend{
		Backend: compute.Pick("cpu-ref"),
		name:    "cuda",
		pagedOK: false,
	}
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected panic for ineligible PagedKVBackend geometry")
		}
		if !strings.Contains(r.(string), "not supported") {
			t.Fatalf("unexpected panic: %v", r)
		}
	}()
	_ = newHALKVStoreAt(be, cfg, compute.KVPrecisionF32)
}

func TestHALPagedKVRejectsUnsupportedNonCPUBackend(t *testing.T) {
	t.Setenv("FAK_PAGED_KV", "1")
	cfg := Config{
		HiddenSize: 64,
		NumLayers:  1,
		NumHeads:   2,
		NumKVHeads: 2,
		HeadDim:    32,
	}
	be := &stubNonPagedBackend{
		Backend: compute.Pick("cpu-ref"),
		name:    "other-device",
	}
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected panic for non-cpu-ref backend without PagedKVBackend")
		}
		if !strings.Contains(r.(string), "cpu-ref and CUDA") {
			t.Fatalf("unexpected panic: %v", r)
		}
	}()
	_ = newHALKVStoreAt(be, cfg, compute.KVPrecisionF32)
}
