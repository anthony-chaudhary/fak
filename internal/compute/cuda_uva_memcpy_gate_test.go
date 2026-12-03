package compute

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

// auditedPinnedHostStagingFiles lists internal/compute/cuda/*.cuh|.cu files
// that have been audited and confirmed to pass only local pinned-host or
// malloc-owned staging buffers (never UVA/mapped-host pointers) to
// cudaMemcpyHostToDevice inside functions touching expert/staging paths.
var auditedPinnedHostStagingFiles = map[string]string{
	"async_upload.cuh":               "fcuda_offload_refill_copy stages into cudaHostAllocPortable buffer g_offload_refill_hold.host before H2D",
	"v41_prefill_routed_grouped.cuh": "fcuda_v41_prefill_routed_layer_grouped copies malloc-owned g_v41g.hExp and g_v41g.hSrc host mirrors",
}

type uvaMemcpyViolation struct {
	File     string
	Function string
	Line     int
	Reason   string
}

func (v uvaMemcpyViolation) String() string {
	return fmt.Sprintf("%s:%d (%s): %s", v.File, v.Line, v.Function, v.Reason)
}

// fak-test:runtime fast est=1s
func TestCUDAUVAMemcpyDefaultGate(t *testing.T) {
	cudaDir := "cuda"

	// Verify every allowlisted file exists in the real tree and still uses
	// cudaMemcpyHostToDevice so the allowlist cannot silently go stale.
	var allowNames []string
	for name := range auditedPinnedHostStagingFiles {
		allowNames = append(allowNames, name)
	}
	sort.Strings(allowNames)
	for _, name := range allowNames {
		p := filepath.Join(cudaDir, name)
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("allowlisted staging file %s missing from tree: %v", p, err)
		}
		if !strings.Contains(stripCCommentsPreserveLines(string(raw)), "cudaMemcpyHostToDevice") {
			t.Fatalf("allowlisted staging file %s no longer contains non-comment cudaMemcpyHostToDevice; remove it from auditedPinnedHostStagingFiles", p)
		}
	}

	scanned, violations, err := scanCUDAUVAMemcpyDir(cudaDir, auditedPinnedHostStagingFiles)
	if err != nil {
		t.Fatalf("scan %s: %v", cudaDir, err)
	}
	if scanned == 0 {
		t.Fatalf("expected non-zero .cuh/.cu files in %s", cudaDir)
	}
	if len(violations) > 0 {
		var lines []string
		for _, v := range violations {
			lines = append(lines, "  - "+v.String())
		}
		t.Fatalf("found %d UVA/mapped-host/expert/ptr-table function(s) using cudaMemcpyHostToDevice instead of cudaMemcpyDefault:\n%s",
			len(violations), strings.Join(lines, "\n"))
	}

	t.Run("NegativeSyntheticUVAFunctionFails", func(t *testing.T) {
		tmpDir := t.TempDir()
		synthetic := `
#include <cuda_runtime.h>
extern "C" int fcuda_synthetic_uva_refill(void *dst, const void *uva_mapped_host_src, size_t bytes, cudaStream_t stream) {
  cudaError_t e = cudaMemcpyAsync(dst, uva_mapped_host_src, bytes, cudaMemcpyHostToDevice, stream);
  return (int)e;
}
`
		if err := os.WriteFile(filepath.Join(tmpDir, "synthetic_uva.cuh"), []byte(synthetic), 0o600); err != nil {
			t.Fatalf("write synthetic_uva.cuh: %v", err)
		}
		n, got, err := scanCUDAUVAMemcpyDir(tmpDir, auditedPinnedHostStagingFiles)
		if err != nil {
			t.Fatalf("scan synthetic dir: %v", err)
		}
		if n != 1 {
			t.Fatalf("expected 1 scanned file, got %d", n)
		}
		if len(got) != 1 {
			t.Fatalf("expected synthetic UVA function to fail the gate with 1 violation, got %d: %v", len(got), got)
		}
		if got[0].File != "synthetic_uva.cuh" || got[0].Function != "fcuda_synthetic_uva_refill" {
			t.Fatalf("unexpected violation metadata: %+v", got[0])
		}
	})

	t.Run("PositiveSyntheticMemcpyDefaultAndCommentPass", func(t *testing.T) {
		tmpDir := t.TempDir()
		clean := `
extern "C" int fcuda_synthetic_uva_safe(void *dst, const void *uva_mapped_host_src, size_t bytes, cudaStream_t stream) {
  // CUDA 13 rejects cudaMemcpyHostToDevice on UVA mapped-host pointers; use cudaMemcpyDefault.
  cudaError_t e = cudaMemcpyAsync(dst, uva_mapped_host_src, bytes, cudaMemcpyDefault, stream);
  return (int)e;
}
`
		if err := os.WriteFile(filepath.Join(tmpDir, "synthetic_safe.cu"), []byte(clean), 0o600); err != nil {
			t.Fatalf("write synthetic_safe.cu: %v", err)
		}
		_, got, err := scanCUDAUVAMemcpyDir(tmpDir, auditedPinnedHostStagingFiles)
		if err != nil {
			t.Fatalf("scan synthetic safe dir: %v", err)
		}
		if len(got) != 0 {
			t.Fatalf("expected 0 violations for cudaMemcpyDefault + comment, got %v", got)
		}
	})
}

func scanCUDAUVAMemcpyDir(dir string, allowlist map[string]string) (int, []uvaMemcpyViolation, error) {
	cuhFiles, err := filepath.Glob(filepath.Join(dir, "*.cuh"))
	if err != nil {
		return 0, nil, err
	}
	cuFiles, err := filepath.Glob(filepath.Join(dir, "*.cu"))
	if err != nil {
		return 0, nil, err
	}
	files := append(cuhFiles, cuFiles...)
	sort.Strings(files)

	var violations []uvaMemcpyViolation
	for _, path := range files {
		base := filepath.Base(path)
		if _, allowed := allowlist[base]; allowed {
			continue
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return 0, nil, fmt.Errorf("read %s: %w", path, err)
		}
		violations = append(violations, scanCUDASourceForUVAMemcpy(base, string(raw))...)
	}
	return len(files), violations, nil
}

var uvaPathTokens = []string{
	"uva",
	"mapped_host",
	"mappedhost",
	"host_mapped",
	"hostmapped",
	"cudahostgetdevicepointer",
	"cudahostallocmapped",
	"ptr_table",
	"ptrtable",
	"expert",
}

func scanCUDASourceForUVAMemcpy(file, src string) []uvaMemcpyViolation {
	cleaned := stripCCommentsPreserveLines(src)
	if !strings.Contains(cleaned, "cudaMemcpyHostToDevice") {
		return nil
	}

	var violations []uvaMemcpyViolation
	for _, fn := range extractCUDATopLevelFunctions(cleaned) {
		if !strings.Contains(fn.body, "cudaMemcpyHostToDevice") {
			continue
		}
		lower := strings.ToLower(fn.sig + "\n" + fn.body)
		matched := ""
		for _, tok := range uvaPathTokens {
			if strings.Contains(lower, tok) {
				matched = tok
				break
			}
		}
		if matched == "" {
			continue
		}
		violations = append(violations, uvaMemcpyViolation{
			File:     file,
			Function: fn.name,
			Line:     fn.line,
			Reason:   fmt.Sprintf("uses cudaMemcpyHostToDevice in function touching %q path (must use cudaMemcpyDefault)", matched),
		})
	}
	return violations
}

type cudaFuncSpan struct {
	name string
	sig  string
	body string
	line int
}

// extractCUDATopLevelFunctions extracts top-level C/C++ function definitions
// (depth 0 -> 1 -> 0) from comment-stripped CUDA source.
func extractCUDATopLevelFunctions(src string) []cudaFuncSpan {
	var funcs []cudaFuncSpan
	n := len(src)
	depth := 0
	stmtStart := 0
	inStr := false
	inChar := false
	escaped := false

	for i := 0; i < n; i++ {
		c := src[i]
		if inStr {
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if inChar {
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '\'' {
				inChar = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			continue
		}
		if c == '\'' {
			inChar = true
			continue
		}

		switch c {
		case ';':
			if depth == 0 {
				stmtStart = i + 1
			}
		case '{':
			if depth == 0 {
				sig := strings.TrimSpace(src[stmtStart:i])
				// Skip struct/class/namespace/enum/extern blocks that are not function definitions.
				if isFunctionSignature(sig) {
					openIdx := i
					funcDepth := 1
					j := i + 1
					sInStr, sInChar, sEsc := false, false, false
					for j < n && funcDepth > 0 {
						ch := src[j]
						if sInStr {
							if sEsc {
								sEsc = false
							} else if ch == '\\' {
								sEsc = true
							} else if ch == '"' {
								sInStr = false
							}
						} else if sInChar {
							if sEsc {
								sEsc = false
							} else if ch == '\\' {
								sEsc = true
							} else if ch == '\'' {
								sInChar = false
							}
						} else {
							switch ch {
							case '"':
								sInStr = true
							case '\'':
								sInChar = true
							case '{':
								funcDepth++
							case '}':
								funcDepth--
							}
						}
						j++
					}
					if funcDepth == 0 {
						body := src[openIdx:j]
						line := 1 + strings.Count(src[:openIdx], "\n")
						funcs = append(funcs, cudaFuncSpan{
							name: parseFunctionName(sig),
							sig:  sig,
							body: body,
							line: line,
						})
						i = j - 1
						stmtStart = j
						continue
					}
				}
			}
			depth++
		case '}':
			if depth > 0 {
				depth--
				if depth == 0 {
					stmtStart = i + 1
				}
			}
		}
	}
	return funcs
}

func isFunctionSignature(sig string) bool {
	if sig == "" || !strings.Contains(sig, "(") || !strings.Contains(sig, ")") {
		return false
	}
	trimmed := strings.TrimSpace(sig)
	for _, kw := range []string{"struct ", "class ", "enum ", "union ", "namespace "} {
		if strings.HasPrefix(trimmed, kw) {
			return false
		}
	}
	return true
}

func parseFunctionName(sig string) string {
	paren := strings.LastIndexByte(sig, '(')
	if paren <= 0 {
		return "<unknown>"
	}
	prefix := strings.TrimSpace(sig[:paren])
	fields := strings.Fields(prefix)
	if len(fields) == 0 {
		return "<unknown>"
	}
	name := strings.TrimLeft(fields[len(fields)-1], "*&")
	if name == "" {
		return "<unknown>"
	}
	return name
}

// stripCCommentsPreserveLines replaces // and /* ... */ comments with spaces
// while preserving newline characters so reported line numbers stay exact.
func stripCCommentsPreserveLines(src string) string {
	var b strings.Builder
	b.Grow(len(src))
	n := len(src)
	inStr := false
	inChar := false
	escaped := false

	for i := 0; i < n; i++ {
		c := src[i]
		if inStr {
			b.WriteByte(c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				inStr = false
			}
			continue
		}
		if inChar {
			b.WriteByte(c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '\'' {
				inChar = false
			}
			continue
		}
		if c == '"' {
			inStr = true
			b.WriteByte(c)
			continue
		}
		if c == '\'' {
			inChar = true
			b.WriteByte(c)
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\n' {
				i++
			}
			if i < n {
				b.WriteByte('\n')
			}
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i < n {
				if src[i] == '\n' {
					b.WriteByte('\n')
				} else if src[i] == '*' && i+1 < n && src[i+1] == '/' {
					i++
					break
				}
				i++
			}
			continue
		}
		b.WriteByte(c)
	}
	return b.String()
}
