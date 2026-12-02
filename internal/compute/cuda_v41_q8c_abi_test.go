package compute

import (
	"os"
	"regexp"
	"strings"
	"testing"
)

// TestV41Q8CExportsDeclaredInBinding pins the q8-contract CUDA seam: every extern "C"
// fcuda_v41q8c_* export in cuda/v41_q8c_mmid.cuh has a prototype in the cuda_v41_q8c.go
// CGo preamble, the binding tools/cuda_abi_parity.py enrolls. An export without one is a
// HARD parity mismatch that reds the CUDA check in ci-fast (run 46786693648).
func TestV41Q8CExportsDeclaredInBinding(t *testing.T) {
	src, err := os.ReadFile("cuda/v41_q8c_mmid.cuh")
	if err != nil {
		t.Fatalf("read kernel source: %v", err)
	}
	binding, err := os.ReadFile("cuda_v41_q8c.go")
	if err != nil {
		t.Fatalf("read binding: %v", err)
	}
	exports := regexp.MustCompile(`extern "C" int (fcuda_v41q8c_\w+)\(`).FindAllStringSubmatch(string(src), -1)
	if len(exports) == 0 {
		t.Fatal("no fcuda_v41q8c_* exports found in cuda/v41_q8c_mmid.cuh")
	}
	for _, m := range exports {
		if !strings.Contains(string(binding), "extern int "+m[1]+"(") {
			t.Errorf("%s is exported by cuda/v41_q8c_mmid.cuh but has no prototype in the cuda_v41_q8c.go preamble", m[1])
		}
	}
}
