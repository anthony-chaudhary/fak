package compute

// scaffold_test.go — the golden witness for the `fak backend scaffold` generator (#1685). It
// proves two things without ever committing a generated file into the tree:
//
//  1. Generate's output has the SAME STRUCTURAL SHAPE as the hand-written C-series backends
//     (rocm_arch.go et al.): the taxonomy file declares a Family enum, an Arch struct, a
//     Lookup*Arch/*Token normalizer pair, and a Known*Arches enumerator — the pattern
//     ROCM-C002-NOTES.md / TPU-C004-NOTES.md / OPENVINO-C006-NOTES.md all document.
//  2. The generated taxonomy ACTUALLY BUILDS AND PASSES as real Go: the arch + arch_test files
//     are handed to the toolchain through a build overlay under a disposable, collision-proof
//     name, and `go build`/`go test -run <Name>Arch` are run as real subprocesses against it — so
//     the acceptance bullet ("go build ./... clean, go test -run <Name>Arch green immediately
//     after generation") is witnessed, not asserted. The overlay is what keeps that witness from
//     costing anything: the generated file is never written into the package directory, so a
//     module-wide build racing this test in the same checkout can never observe it half-there.
//
// A throwaway name (not "mychip") avoids colliding with anything a human might type by hand
// while trying the tool interactively in this same checkout.

import (
	"os"

	"path/filepath"
	"strings"
	"testing"
)

func mustContain(t *testing.T, label, haystack string, needles []string) {
	t.Helper()
	for _, n := range needles {
		if !strings.Contains(haystack, n) {
			t.Errorf("%s: missing expected fragment %q", label, n)
		}
	}
}

// findRepoRootForTest walks up from the compute package directory to the module root (the
// directory containing go.mod), so the subprocess `go build`/`go test` invocations run with the
// same working directory convention AGENTS.md requires (commands from the module root).
func findRepoRootForTest(t *testing.T, start string) string {
	t.Helper()
	dir := start
	for i := 0; i < 8; i++ {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	t.Fatalf("could not find go.mod walking up from %s", start)
	return ""
}
