package compute

import (
	"encoding/base64"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCUDAHotReloadSlotParsingAndDefaults(t *testing.T) {
	cases := []struct {
		in       string
		wantIdx  int
		wantName string
		wantErr  bool
	}{
		{"rmsnorm", cudaHRSlotRMSNorm, "rmsnorm", false},
		{"RMSNORM", cudaHRSlotRMSNorm, "rmsnorm", false},
		{"swiglu", cudaHRSlotSwiGLU, "swiglu", false},
		{"add", cudaHRSlotAdd, "add", false},
		{"unknown", -1, "", true},
	}
	for _, tc := range cases {
		idx, name, err := parseCUDAHotReloadSlot(tc.in)
		if (err != nil) != tc.wantErr {
			t.Fatalf("parseCUDAHotReloadSlot(%q) err=%v wantErr=%v", tc.in, err, tc.wantErr)
		}
		if idx != tc.wantIdx || name != tc.wantName {
			t.Fatalf("parseCUDAHotReloadSlot(%q) = (%d,%q), want (%d,%q)", tc.in, idx, name, tc.wantIdx, tc.wantName)
		}
	}

	var req CUDAHotReloadRequest
	if !req.parityEnabled() {
		t.Fatal("expected parityEnabled() to default to true")
	}
	if req.parityTolerance() != 1e-4 {
		t.Fatalf("parityTolerance() = %g, want 1e-4", req.parityTolerance())
	}
	if req.blockDimOrDefault() != 256 {
		t.Fatalf("blockDimOrDefault() = %d, want 256", req.blockDimOrDefault())
	}
	if req.benchmarkItersOrDefault() != 50 {
		t.Fatalf("benchmarkItersOrDefault() = %d, want 50", req.benchmarkItersOrDefault())
	}
	if got := defaultCUDAHotReloadSymbol("rmsnorm"); got != "k_rmsnorm" {
		t.Fatalf("defaultCUDAHotReloadSymbol(rmsnorm) = %q, want k_rmsnorm", got)
	}
}

func TestCUDAHotReloadPTXBase64Decode(t *testing.T) {
	raw := []byte(".version 8.0\n.target sm_120\n")
	enc := base64.StdEncoding.EncodeToString(raw)
	got, err := decodeCUDAHotReloadPTX(enc)
	if err != nil {
		t.Fatalf("decodeCUDAHotReloadPTX: %v", err)
	}
	if string(got) != string(raw) {
		t.Fatalf("decoded %q, want %q", string(got), string(raw))
	}
	if _, err := decodeCUDAHotReloadPTX("not-base64!!!"); err == nil {
		t.Fatal("expected error for invalid base64")
	}
}

func TestCUDAHotReloadABIDeclarationsMatchDefinitions(t *testing.T) {
	hdr, err := os.ReadFile("cuda_backend.h")
	if err != nil {
		t.Fatalf("read cuda_backend.h: %v", err)
	}
	cuh, err := os.ReadFile(filepath.Join("cuda", "hotreload_ptx.cuh"))
	if err != nil {
		t.Fatalf("read cuda/hotreload_ptx.cuh: %v", err)
	}
	fns := []string{
		"fcuda_hotreload_available",
		"fcuda_hotreload_load_ptx",
		"fcuda_hotreload_unload",
		"fcuda_hotreload_launches",
		"fcuda_hotreload_active",
	}
	for _, fn := range fns {
		if !strings.Contains(string(hdr), fn) {
			t.Fatalf("cuda_backend.h missing %s", fn)
		}
		if !strings.Contains(string(cuh), fn) {
			t.Fatalf("cuda/hotreload_ptx.cuh missing %s", fn)
		}
	}
}

func TestCUDAHotReloadPTXCacheKeyDeterminism(t *testing.T) {
	src := []byte(`extern "C" __global__ void k_add(float *d, const float *s, int n) {}`)
	k1 := ptxCacheKey("sm_120", src)
	k2 := ptxCacheKey(" sm_120 ", src)
	k3 := ptxCacheKey("sm_89", src)
	if k1 != k2 {
		t.Fatalf("expected trimmed arch keys to match: %s vs %s", k1, k2)
	}
	if k1 == k3 {
		t.Fatalf("expected different arch keys to differ: %s", k1)
	}
}
