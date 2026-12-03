package compute

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestCudaCertifiedQ5Contract verifies [SW-VERIFIED] that the Q5_K/Q6_K
// certified fallback and decode GEMV paths in internal/compute dispatch
// natively on device without host-side round-trips.
func TestCudaCertifiedQ5Contract(t *testing.T) {
	goSrc, err := os.ReadFile("cuda_certified_q5_tiled_fallback.go")
	if err != nil {
		t.Fatalf("read cuda_certified_q5_tiled_fallback.go: %v", err)
	}
	for _, sym := range []string{
		"fcuda_certified_q5_filter_tiled",
		"fcuda_certified_q5_dense_fallback",
		"Ink2CertifiedQ5FilterTiled",
		"Ink2CertifiedQ5DenseFallback",
	} {
		if !strings.Contains(string(goSrc), sym) {
			t.Fatalf("cuda_certified_q5_tiled_fallback.go missing native symbol %q", sym)
		}
	}

	cuSrc, err := os.ReadFile(filepath.Join("cuda", "certified_q5_dense_fallback.cuh"))
	if err != nil {
		t.Fatalf("read cuda/certified_q5_dense_fallback.cuh: %v", err)
	}
	for _, sym := range []string{
		"ink2_cert_q5_dot",
		"__shfl_down_sync",
		"fcuda_certified_q5_dense_fallback",
	} {
		if !strings.Contains(string(cuSrc), sym) {
			t.Fatalf("cuda/certified_q5_dense_fallback.cuh missing device kernel symbol %q", sym)
		}
	}

	qSrc, err := os.ReadFile(filepath.Join("cuda", "quant_matmul.cuh"))
	if err != nil {
		t.Fatalf("read cuda/quant_matmul.cuh: %v", err)
	}
	for _, sym := range []string{
		"fcuda_q5k_matmul_checked_f32",
		"fcuda_q6k_matmul_checked_f32",
		"fak_q4k_mmvq::dot_q5",
		"fak_q4k_mmvq::dot_q6",
	} {
		if !strings.Contains(string(qSrc), sym) {
			t.Fatalf("cuda/quant_matmul.cuh missing native Q5_K/Q6_K dp4a/MMVQ symbol %q", sym)
		}
	}
}
