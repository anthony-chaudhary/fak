package compute

import (
	"regexp"
	"strings"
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
