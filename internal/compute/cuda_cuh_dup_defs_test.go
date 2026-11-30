package compute

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// fcudaDefRE matches a top-level extern "C" definition header such as
// `extern "C" int fcuda_ink2p_dense_mmq(...) {` (the name is group 1).
var fcudaDefRE = regexp.MustCompile(`^extern "C" [\w\s\*]+?\b(fcuda_\w+)\s*\(`)

// fcudaDupDefs returns the fcuda_ entry points defined more than once at preprocessor depth 0.
// Definitions inside #if/#ifdef/#ifndef blocks are alternatives (for example #if/#else
// fallbacks) and are deliberately skipped, so the check has no false positives on them.
func fcudaDupDefs(src string) []string {
	depth := 0
	seen := map[string]int{}
	var dups []string
	for _, line := range strings.Split(src, "\n") {
		t := strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(t, "#if"):
			depth++
		case strings.HasPrefix(t, "#endif"):
			depth--
		case depth == 0:
			if m := fcudaDefRE.FindStringSubmatch(line); m != nil {
				seen[m[1]]++
				if seen[m[1]] == 2 {
					dups = append(dups, m[1])
				}
			}
		}
	}
	return dups
}

// fak-test:runtime fast est=25ms lane=default
func TestCUDACuhNoDuplicateFcudaDefinitions(t *testing.T) {
	t.Parallel()

	files, err := filepath.Glob(filepath.Join("cuda", "*.cuh"))
	if err != nil {
		t.Fatalf("glob cuda/*.cuh: %v", err)
	}
	if len(files) == 0 {
		t.Fatal("no cuda/*.cuh files found")
	}
	for _, f := range files {
		src, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		for _, name := range fcudaDupDefs(string(src)) {
			t.Errorf("%s defines %s more than once; each fcuda_ entry point needs exactly one definition", filepath.ToSlash(f), name)
		}
	}
}
