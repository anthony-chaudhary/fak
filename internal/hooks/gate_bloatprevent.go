package hooks

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	bloatPreventGate      = "BLOAT_PREVENT"
	bloatBlobMaxBytes     = 512 * 1024
	bloatBlobAllowlistEnv = "FAK_BLOAT_BLOB_ALLOWLIST"
)

var defaultBloatBlobAllowlist = map[string]bool{}

var bloatBlobExts = map[string]bool{
	".json":  true,
	".jsonl": true,
	".mp4":   true,
	".m4a":   true,
	".gz":    true,
}

var testAssertionPrimitives = []string{
	"t.Error",
	"t.Fatal",
	"t.Fail",
	"assert.",
	"require.",
	"cmp.Diff",
	"reflect.DeepEqual",
}

func CheckBloatPrevent(d *StagedDiff) ([]Finding, error) {
	return checkBloatPrevent(d, effectiveBloatBlobAllowlist())
}

func effectiveBloatBlobAllowlist() map[string]bool {
	allow := make(map[string]bool, len(defaultBloatBlobAllowlist))
	for k, v := range defaultBloatBlobAllowlist {
		if v {
			allow[filepath.ToSlash(k)] = true
		}
	}
	raw := strings.TrimSpace(os.Getenv(bloatBlobAllowlistEnv))
	if raw == "" {
		return allow
	}
	for _, part := range strings.Split(raw, ",") {
		p := filepath.ToSlash(strings.TrimSpace(part))
		if p != "" {
			allow[p] = true
		}
	}
	return allow
}

func checkBloatPrevent(d *StagedDiff, blobAllowlist map[string]bool) ([]Finding, error) {
	if d == nil {
		return nil, nil
	}
	added := normalizedUniquePaths(d.AddedPaths)
	d.NoteCandidates(bloatPreventGate, len(added), "newly added files")
	if len(added) == 0 {
		return nil, nil
	}

	addedSet := make(map[string]bool, len(added))
	hasNewDoc := false
	for _, rel := range added {
		addedSet[rel] = true
		if strings.HasPrefix(rel, "docs/") {
			hasNewDoc = true
		}
	}

	var existingDocsByHash map[string]string
	if hasNewDoc {
		existingDocsByHash = indexExistingDocsSHA256(d, addedSet)
	}

	var findings []Finding
	for _, rel := range added {
		if f, bad := checkBloatBlob(d, rel, blobAllowlist); bad {
			findings = append(findings, f)
		}
		if strings.HasPrefix(rel, "docs/") && len(existingDocsByHash) > 0 {
			if f, bad := checkDuplicateDoc(d, rel, existingDocsByHash); bad {
				findings = append(findings, f)
			}
		}
		if strings.HasSuffix(rel, "_test.go") {
			if f, bad := checkVacuousNewTest(d, rel); bad {
				findings = append(findings, f)
			}
		}
		if isStandaloneScoreWrapper(rel) {
			findings = append(findings, Finding{
				Gate:   bloatPreventGate,
				File:   rel,
				Detail: "standalone cmd/fak/*score*.go wrapper is forbidden; register the scorecard in cmd/fak/score.go standardScorecardSpecs",
			})
		}
	}
	return findings, nil
}

func normalizedUniquePaths(paths []string) []string {
	seen := make(map[string]bool, len(paths))
	out := make([]string, 0, len(paths))
	for _, raw := range paths {
		rel := filepath.ToSlash(strings.TrimSpace(raw))
		if rel == "" || seen[rel] {
			continue
		}
		seen[rel] = true
		out = append(out, rel)
	}
	sort.Strings(out)
	return out
}

func checkBloatBlob(d *StagedDiff, rel string, allowlist map[string]bool) (Finding, bool) {
	if !strings.HasPrefix(rel, "docs/") && !strings.HasPrefix(rel, "experiments/") {
		return Finding{}, false
	}
	ext := strings.ToLower(filepath.Ext(rel))
	if !bloatBlobExts[ext] {
		return Finding{}, false
	}
	if allowlist[rel] {
		return Finding{}, false
	}
	size, ok := stagedFileSize(d, rel)
	if !ok || size <= bloatBlobMaxBytes {
		return Finding{}, false
	}
	return Finding{
		Gate:   bloatPreventGate,
		File:   rel,
		Detail: fmt.Sprintf("newly added %s blob under docs/ or experiments/ is %d bytes (> %d bytes); remove it or add to allowlist", ext, size, bloatBlobMaxBytes),
	}, true
}

func stagedFileSize(d *StagedDiff, rel string) (int64, bool) {
	if b, ok := d.FileBytes(rel); ok {
		return int64(len(b)), true
	}
	return d.Size(rel)
}

func indexExistingDocsSHA256(d *StagedDiff, addedSet map[string]bool) map[string]string {
	index := make(map[string]string)
	paths := normalizedUniquePaths(d.IndexPaths)
	for _, rel := range paths {
		if addedSet[rel] || !strings.HasPrefix(rel, "docs/") {
			continue
		}
		b, ok := d.FileBytes(rel)
		if !ok {
			continue
		}
		sum := sha256Hex(b)
		if _, exists := index[sum]; !exists {
			index[sum] = rel
		}
	}
	return index
}

func checkDuplicateDoc(d *StagedDiff, rel string, existingByHash map[string]string) (Finding, bool) {
	b, ok := d.FileBytes(rel)
	if !ok {
		return Finding{}, false
	}
	sum := sha256Hex(b)
	orig, dup := existingByHash[sum]
	if !dup {
		return Finding{}, false
	}
	return Finding{
		Gate:   bloatPreventGate,
		File:   rel,
		Detail: fmt.Sprintf("newly added doc is an exact SHA-256 duplicate of existing tracked file %s", orig),
	}, true
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func checkVacuousNewTest(d *StagedDiff, rel string) (Finding, bool) {
	b, ok := d.FileBytes(rel)
	if !ok {
		return Finding{}, false
	}
	if hasAssertionPrimitive(string(b)) {
		return Finding{}, false
	}
	return Finding{
		Gate:   bloatPreventGate,
		File:   rel,
		Detail: "newly added *_test.go file lacks assertion primitives (t.Error, t.Fatal, t.Fail, assert., require., cmp.Diff, reflect.DeepEqual)",
	}, true
}

func hasAssertionPrimitive(src string) bool {
	for _, prim := range testAssertionPrimitives {
		if strings.Contains(src, prim) {
			return true
		}
	}
	return false
}

func isStandaloneScoreWrapper(rel string) bool {
	if !strings.HasPrefix(rel, "cmd/fak/") || rel == "cmd/fak/score.go" {
		return false
	}
	rest := strings.TrimPrefix(rel, "cmd/fak/")
	if strings.Contains(rest, "/") {
		return false
	}
	if !strings.HasSuffix(rest, ".go") || strings.HasSuffix(rest, "_test.go") {
		return false
	}
	return strings.Contains(strings.ToLower(rest), "score")
}
