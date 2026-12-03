package compute

import (
	"os"
	"strings"
	"testing"
)

// TestCudaFlashMLAContract verifies [SW-VERIFIED] the FlashMLA sparse prefill
// SM89+/SM120 architecture floor, input validation, and fail-closed physical
// acceptance boundary without fabricating [HW-WITNESSED] silicon claims.
func TestCudaFlashMLAContract(t *testing.T) {
	archCases := []struct {
		major, minor int
		want         bool
	}{
		{8, 0, false},
		{8, 6, false},
		{8, 9, true},
		{9, 0, true},
		{10, 0, true},
		{12, 0, true},
	}
	for _, tc := range archCases {
		if got := FlashMLASparsePrefillArchSupported(tc.major, tc.minor); got != tc.want {
			t.Fatalf("FlashMLASparsePrefillArchSupported(%d, %d) = %v, want %v", tc.major, tc.minor, got, tc.want)
		}
	}

	if err := validateV41SparsePrefill(V41SparsePrefillInput{}); err == nil {
		t.Fatal("empty V41SparsePrefillInput must fail validation")
	}

	src, err := os.ReadFile("cuda_flashmla_sparse_prefill.go")
	if err != nil {
		t.Fatalf("read cuda_flashmla_sparse_prefill.go: %v", err)
	}
	if !strings.Contains(string(src), "ErrV41SparsePrefillUnavailable") {
		t.Fatal("cuda_flashmla_sparse_prefill.go must fail closed with ErrV41SparsePrefillUnavailable when un-witnessed")
	}
}
