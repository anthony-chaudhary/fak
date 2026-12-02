package compute

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1s
func TestInkling2CopyExpertAsyncUsesMemcpyDefault(t *testing.T) {
	path := filepath.Join("cuda", "inkling2_loop.cuh")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	src := string(raw)

	const sig = `extern "C" int fcuda_ink2_copy_expert_async(`
	start := strings.Index(src, sig)
	if start < 0 {
		t.Fatalf("%s: %s not found", path, sig)
	}
	rest := src[start:]
	open := strings.IndexByte(rest, '{')
	if open < 0 {
		t.Fatalf("%s: opening brace for fcuda_ink2_copy_expert_async not found", path)
	}
	depth := 0
	end := -1
	for i := open; i < len(rest); i++ {
		switch rest[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				end = i + 1
			}
		}
		if end >= 0 {
			break
		}
	}
	if end < 0 {
		t.Fatalf("%s: closing brace for fcuda_ink2_copy_expert_async not found", path)
	}
	body := rest[:end]

	if !strings.Contains(body, "cudaMemcpyDefault") {
		t.Fatalf("%s: fcuda_ink2_copy_expert_async must use cudaMemcpyDefault for UVA/P2P expert refill:\n%s", path, body)
	}
	// Strip single-line comments before checking for cudaMemcpyHostToDevice so an
	// explanatory comment mentioning the rejected flag does not trip the guard.
	var codeOnly strings.Builder
	for _, line := range strings.Split(body, "\n") {
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = line[:idx]
		}
		codeOnly.WriteString(line)
		codeOnly.WriteByte('\n')
	}
	if strings.Contains(codeOnly.String(), "cudaMemcpyHostToDevice") {
		t.Fatalf("%s: fcuda_ink2_copy_expert_async must NOT use cudaMemcpyHostToDevice:\n%s", path, body)
	}
}
