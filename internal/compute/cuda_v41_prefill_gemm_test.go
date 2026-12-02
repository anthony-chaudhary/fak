//go:build cuda && cgo

package compute

import "testing"

// TestCUDAV41PrefillGemmMinRowsEnv pins the FAK_V41_PREFILL_GEMM_MIN_ROWS parse: unset, empty,
// non-numeric, and non-positive values keep the default threshold of 8 rows.
func TestCUDAV41PrefillGemmMinRowsEnv(t *testing.T) {
	cases := map[string]int{"": 8, "0": 8, "-3": 8, "abc": 8, "8": 8, "16": 16, "2": 2}
	for val, want := range cases {
		t.Setenv("FAK_V41_PREFILL_GEMM_MIN_ROWS", val)
		if got := cudaV41PrefillGemmMinRows(); got != want {
			t.Fatalf("FAK_V41_PREFILL_GEMM_MIN_ROWS=%q: got %d want %d", val, got, want)
		}
	}
}

// TestCUDAV41PrefillGemmSelectedNeedsPanelFlag keeps the GEMM arm off unless the panel flag is set.
func TestCUDAV41PrefillGemmSelectedNeedsPanelFlag(t *testing.T) {
	t.Setenv("FAK_V41_PREFILL_EXPERT_PANEL", "")
	t.Setenv("FAK_V41_PREFILL_GEMM_MIN_ROWS", "")
	if cudaV41PrefillGemmSelected(64) {
		t.Fatal("GEMM arm selected without FAK_V41_PREFILL_EXPERT_PANEL=1")
	}
	t.Setenv("FAK_V41_PREFILL_EXPERT_PANEL", "1")
	if !cudaV41PrefillGemmSelected(8) || cudaV41PrefillGemmSelected(7) {
		t.Fatal("GEMM arm threshold wrong with panel flag set (want >=8 selected, 7 not)")
	}
}
