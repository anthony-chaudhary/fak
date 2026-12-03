package quantmatrix

import (
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// Wiring audit (debt lane internal/quantmatrix, recorded 2026-11-02):
//
// Method. The debt-lanes reader marks a lane `integrated` when it sits on the running
// binary's transitive import graph: it text-scans every .go file under cmd/** for
// github.com/anthony-chaudhary/{fak,fak-private}/{internal,pkg,platform,tools,cmd}/<pkg>
// paths, builds the internal->internal edge map over internal/, pkg/, and platform/,
// and BFS-closes from the cmd seed (internal/debtlane/scan.go: BuildInternalImportGraph
// + scanReachableFromCmd). This test asserts the topology-independent SUPERSET of that
// predicate for production importers: NO non-test .go file anywhere in the module
// (cmd/, internal/, pkg/, platform/) imports this package's path. That is strictly
// stronger than the reader's reachability: the moment ANY real caller lands - through
// cmd/** directly or any intermediate package - this test fails and forces the ABSENT
// record to be reconciled instead of quietly claiming a gap that no longer
// exists. (A test-only import elsewhere could still flip the reader, which does not
// filter _test.go; that is not production wiring and is out of scope here.)
//
// Why we assert absence here. Every other maturity fact for this leaf is already maxed
// (tests, benchmark, dogfood proof, clean comments, no modularity deficit); the ONLY
// lever left to raise its maturity off the 5.0 non-integrated cap is integrated=true,
// which needs a cross-package import. Pinning the "no production importer" fact as a
// re-runnable check keeps the ABSENT record from silently rotting.
//
// Full ABSENT-with-reason record (finding, disposition, next checkable step):
// WIRING-AUDIT.md in this directory.

const wiringAuditImportPath = "github.com/anthony-chaudhary/fak/internal/quantmatrix"

// fak-test:runtime medium est=7s lane=default
func TestWiringAuditAbsentWithReason(t *testing.T) {
	t.Parallel()

	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	root := filepath.Clean(filepath.Join(filepath.Dir(file), "..", ".."))
	if _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil {
		t.Fatalf("repo root resolution failed (no go.mod at %s): %v", root, err)
	}

	var hits []string
	for _, rel := range []string{"cmd", "internal", "pkg", "platform"} {
		dir := filepath.Clean(filepath.Join(root, rel))
		info, statErr := os.Stat(dir)
		switch {
		case statErr != nil:
			// Mirror the reader: pkg/ and platform/ bases are walked only when present.
			// cmd/ and internal/ are load-bearing for this audit; their absence means the
			// premise collapsed, not that no importer exists.
			if rel == "cmd" || rel == "internal" {
				t.Fatalf("audit root %s missing: %v", dir, statErr)
			}
			continue
		case !info.IsDir():
			continue
		}
		skipped := 0 // unreadable entries count as no evidence but are logged so a masked importer cannot hide silently
		walkErr := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				skipped++
				return nil // unreadable subtree: treat as no evidence, don't fail the audit
			}
			if d.IsDir() {
				if relPath, err := filepath.Rel(root, p); err == nil && filepath.ToSlash(relPath) == "internal/quantmatrix" {
					return filepath.SkipDir // this package's own files cannot import itself
				}
				return nil
			}
			name := d.Name()
			if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				return nil
			}
			content, readErr := os.ReadFile(p)
			if readErr != nil {
				skipped++
				return nil
			}
			// Quoted form: every import spelling (plain, aliased, dot, blank) carries the
			// path in quotes, while prose mentions usually do not.
			if strings.Contains(string(content), "\""+wiringAuditImportPath+"\"") {
				if r, err := filepath.Rel(root, p); err == nil {
					hits = append(hits, filepath.ToSlash(r))
				}
			}
			return nil
		})
		if walkErr != nil {
			t.Fatalf("walk %s: %v", rel, walkErr)
		}
		if skipped > 0 {
			t.Logf("wiring audit: %d unreadable entries skipped in %s (treated as no evidence)", skipped, rel)
		}
	}

	if len(hits) > 0 {
		t.Fatalf("quantmatrix now has a production importer (%s); update/remove the "+
			"ABSENT-with-reason wiring-audit record (WIRING-AUDIT.md)", strings.Join(hits, ", "))
	}
}
