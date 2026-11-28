package compute

import (
	"os"
	"strings"
	"testing"
)

// fak-test:runtime fast est=25ms lane=default
func TestCUDAInk2VQ8MMQSourceAndABIContracts(t *testing.T) {
	t.Parallel()

	header, err := os.ReadFile("cuda_inkling2_prefill_dense.h")
	if err != nil {
		t.Fatalf("read cuda_inkling2_prefill_dense.h: %v", err)
	}
	if !strings.Contains(string(header), "fcuda_ink2p_dense_mmq_q8_cached(") {
		t.Fatal("cuda_inkling2_prefill_dense.h missing fcuda_ink2p_dense_mmq_q8_cached declaration")
	}

	cuhBytes, err := os.ReadFile("cuda/inkling2_prefill_dense.cuh")
	if err != nil {
		t.Fatalf("read cuda/inkling2_prefill_dense.cuh: %v", err)
	}
	cuh := string(cuhBytes)
	for _, want := range []string{
		"fcuda_ink2p_dense_mmq_q8_cached(",
		"k_ink2p_dense_quant",
		"k_ink2d_mmq<ink2d::Q8_0, 128>",
		"k_ink2d_mmq<ink2d::Q8_0, 64>",
		"cudaGetLastError()",
	} {
		if !strings.Contains(cuh, want) {
			t.Fatalf("cuda/inkling2_prefill_dense.cuh missing %q", want)
		}
	}

	goBytes, err := os.ReadFile("cuda_inkling2_prefill.go")
	if err != nil {
		t.Fatalf("read cuda_inkling2_prefill.go: %v", err)
	}
	goSrc := string(goBytes)
	for _, want := range []string{
		"func (c *cudaBackend) Ink2VQ8MMQ(",
		"w.Dtype != Q8_0",
		"in < 128 || in%128 != 0",
		"tpad * (in/4 + in/16)",
		"C.fcuda_ink2p_dense_mmq_q8_cached(",
		"if rc == 1 {",
	} {
		if !strings.Contains(goSrc, want) {
			t.Fatalf("cuda_inkling2_prefill.go missing %q", want)
		}
	}
}
