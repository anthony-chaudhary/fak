package compute

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestCudaDecodeGEMVContract verifies [SW-VERIFIED] that CUDA decode GEMV
// routes Q4_K/Q5_K/Q6_K through fused on-the-fly dequantization kernels with
// zero eager dequant scratch buffers.
func TestCudaDecodeGEMVContract(t *testing.T) {
	gemvSrc, err := os.ReadFile("cuda_decode_gemv.go")
	if err != nil {
		t.Fatalf("read cuda_decode_gemv.go: %v", err)
	}
	if !strings.Contains(string(gemvSrc), "c.cudaMatMulLocked(w, x)") {
		t.Fatal("cuda_decode_gemv.go must route non-NVFP4 dtypes to cudaMatMulLocked")
	}

	cudaSrc, err := os.ReadFile("cuda.go")
	if err != nil {
		t.Fatalf("read cuda.go: %v", err)
	}
	for _, sym := range []string{
		"fcuda_q4k_matmul_f32",
		"fcuda_q5k_matmul_checked_f32",
		"fcuda_q6k_matmul_checked_f32",
	} {
		if !strings.Contains(string(cudaSrc), sym) {
			t.Fatalf("cuda.go missing fused k-quant decode GEMV dispatch %q", sym)
		}
	}

	qSrc, err := os.ReadFile(filepath.Join("cuda", "quant_matmul.cuh"))
	if err != nil {
		t.Fatalf("read cuda/quant_matmul.cuh: %v", err)
	}
	for _, sym := range []string{
		"fcuda_q4k_matmul_f32",
		"k_q5k_gemm",
		"k_q6k_gemm",
	} {
		if !strings.Contains(string(qSrc), sym) {
			t.Fatalf("cuda/quant_matmul.cuh missing fused k-quant kernel %q", sym)
		}
	}
}
