package compute

import (
	"fmt"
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

	copyBody, err := extractInkling2CFunctionBody(src, "fcuda_ink2_copy_expert_async")
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	if !strings.Contains(copyBody, "cudaMemcpyDefault") {
		t.Fatalf("%s: fcuda_ink2_copy_expert_async must use cudaMemcpyDefault for UVA/P2P expert refill:\n%s", path, copyBody)
	}
	if strings.Contains(stripLineComments(copyBody), "cudaMemcpyHostToDevice") {
		t.Fatalf("%s: fcuda_ink2_copy_expert_async must NOT use cudaMemcpyHostToDevice:\n%s", path, copyBody)
	}

	ptrBody, err := extractInkling2CFunctionBody(src, "fcuda_ink2_ptr_table_write")
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	if !strings.Contains(ptrBody, "cudaMemcpyDefault") {
		t.Fatalf("%s: fcuda_ink2_ptr_table_write must use cudaMemcpyDefault for CUDA 13 UVA safety:\n%s", path, ptrBody)
	}
	if strings.Contains(stripLineComments(ptrBody), "cudaMemcpyHostToDevice") {
		t.Fatalf("%s: fcuda_ink2_ptr_table_write must NOT use cudaMemcpyHostToDevice:\n%s", path, ptrBody)
	}

	if strings.Contains(stripLineComments(src), "cudaMemcpyHostToDevice") {
		t.Fatalf("%s: must NOT use cudaMemcpyHostToDevice anywhere in non-comment code", path)
	}
}

func extractInkling2CFunctionBody(src, fn string) (string, error) {
	sig := `extern "C" int ` + fn + `(`
	start := strings.Index(src, sig)
	if start < 0 {
		return "", fmt.Errorf("%s not found", sig)
	}
	rest := src[start:]
	open := strings.IndexByte(rest, '{')
	if open < 0 {
		return "", fmt.Errorf("opening brace for %s not found", fn)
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
		return "", fmt.Errorf("closing brace for %s not found", fn)
	}
	return rest[:end], nil
}

// stripLineComments removes single-line comments so an explanatory comment
// mentioning a rejected flag does not trip the guard.
func stripLineComments(s string) string {
	var b strings.Builder
	for _, line := range strings.Split(s, "\n") {
		if idx := strings.Index(line, "//"); idx >= 0 {
			line = line[:idx]
		}
		b.WriteString(line)
		b.WriteByte('\n')
	}
	return b.String()
}
