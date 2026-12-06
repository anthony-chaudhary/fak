package compute

import (
	"os"
	"strings"
	"testing"
)

func TestCUDAArgmaxNonFiniteSourceAndWrapperContract(t *testing.T) {
	cuh, err := os.ReadFile("cuda/spec_graph.cuh")
	if err != nil {
		t.Fatalf("read cuda/spec_graph.cuh: %v", err)
	}
	cuhText := string(cuh)
	for _, want := range []string{
		"__shared__ int   invalid[256];",
		"if (isnan(v) || (isinf(v) && v > 0.0f))",
		"else if (isfinite(v))",
		"(n <= 0 || invalid[0] || ibest[0] < 0) ? -2 : ibest[0]",
		"if (!ensure_argmax_idx()) return -1;",
		"if (!dLogits || n <= 0) return -2;",
	} {
		if !strings.Contains(cuhText, want) {
			t.Fatalf("cuda/spec_graph.cuh missing %q", want)
		}
	}

	goSrc, err := os.ReadFile("cuda_specialized.go")
	if err != nil {
		t.Fatalf("read cuda_specialized.go: %v", err)
	}
	goText := string(goSrc)
	for _, want := range []string{
		"const cudaArgmaxInvalidRowSentinel = -2",
		"type CUDAArgmaxNonFiniteError struct",
		"if id == cudaArgmaxInvalidRowSentinel {",
		"panic(&CUDAArgmaxNonFiniteError{",
	} {
		if !strings.Contains(goText, want) {
			t.Fatalf("cuda_specialized.go missing %q", want)
		}
	}
}
