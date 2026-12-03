package providerjobaccounting

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// wiringAuditImportPath is this package's module path. A non-test .go file
// containing it anywhere else in the root module is a production importer.
const wiringAuditImportPath = "github.com/anthony-chaudhary/fak/internal/providerjobaccounting"

// wiringAuditControlImport is a known production import used as a positive
// control: if the scan cannot find it, the walk scope is broken and the
// presence finding below would be unverifiable.
const wiringAuditControlImport = "github.com/anthony-chaudhary/fak/internal/modver"

// wiringAuditEnv opts the audit into a run. The scan reads every non-test .go
// file under the module's Go source roots, a multi-second I/O cost on a
// loaded host, so it stays off the default test lane.
const wiringAuditEnv = "FAK_PROVIDER_JOB_ACCOUNTING_WIRING_AUDIT"

// TestWiringAuditRecordsProductionCallPath pins the 2026-11-03 wiring outcome
// for debt lane internal/providerjobaccounting (flow ticket
// debtwave2-internal-providerjobaccounting, work item 1): the `fak
// providerjobaccounting` verb validates ledger JSONL against the docs/standards
// #9575 contract through this package's exported API. The debt-lanes reader
// reports integrated=true because cmd/fak/providerjobaccounting.go carries the
// import edge reachable from the binary's dispatch switch.
//
// The test fails on purpose if the importer set drifts: removing the caller
// silently re-orphans the lane, and adding one requires updating the pinned
// set here with the reason recorded above.
//
// Any I/O failure during the walk fails the test instead of silently
// narrowing scope: an unreadable subtree could hide exactly the importer
// that would falsify the pinned finding (this host has documented Defender
// file-access interference), and the positive control alone only detects
// total scope breakage.
//
// fak-test:runtime medium est=10s lane=optin
// Runtime justification: full read of every non-test .go file under cmd/,
// internal/, pkg/, tools/, examples/ (~8.4k files); roughly 4-15s depending
// on host load.
func TestWiringAuditRecordsProductionCallPath(t *testing.T) {
	if os.Getenv(wiringAuditEnv) != "1" {
		t.Skipf("set %s=1 to run the repository-wide wiring audit", wiringAuditEnv)
	}
	t.Parallel()

	root := filepath.Join("..", "..")
	selfDir := filepath.Join(root, "internal", "providerjobaccounting")
	var (
		importers  []string
		control    []string
		ioProblems []string
	)
	for _, relRoot := range []string{"cmd", "internal", "pkg", "tools", "examples"} {
		dir := filepath.Join(root, relRoot)
		err := filepath.WalkDir(dir, func(path string, d fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				ioProblems = append(ioProblems, fmt.Sprintf("walk %s: %v", path, walkErr))
				return nil
			}
			if d.IsDir() {
				switch d.Name() {
				case ".git", "testdata", "vendor", "node_modules", "_scratch":
					return filepath.SkipDir
				}
				if path == selfDir {
					return filepath.SkipDir // self-reference is not an import
				}
				if info, statErr := os.Stat(filepath.Join(path, "go.mod")); statErr == nil && !info.IsDir() {
					return filepath.SkipDir // nested Go module: separate claim space
				}
				return nil
			}
			name := d.Name()
			if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				return nil
			}
			data, readErr := os.ReadFile(path)
			if readErr != nil {
				ioProblems = append(ioProblems, fmt.Sprintf("read %s: %v", path, readErr))
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			if bytes.Contains(data, []byte(wiringAuditImportPath)) {
				importers = append(importers, rel)
			}
			if bytes.Contains(data, []byte(wiringAuditControlImport)) {
				control = append(control, rel)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk %s: %v", relRoot, err)
		}
	}
	if len(ioProblems) > 0 {
		t.Fatalf("wiring audit incomplete (%d I/O problem(s)); finding not provable: %v", len(ioProblems), ioProblems)
	}

	if len(control) == 0 {
		t.Fatal("positive control failed: no non-test .go file imports internal/modver; the scan scope is broken and the finding is vacuous")
	}
	slices.Sort(importers)
	want := []string{"cmd/fak/providerjobaccounting.go"}
	if !slices.Equal(importers, want) {
		t.Fatalf("production importers = %v, want %v; update the pinned wiring record in this test", importers, want)
	}

	// The pinned caller must invoke the exported API, not just link the package.
	caller, err := os.ReadFile(filepath.Join(root, "cmd", "fak", "providerjobaccounting.go"))
	if err != nil {
		t.Fatalf("read pinned caller cmd/fak/providerjobaccounting.go: %v", err)
	}
	for _, call := range []string{"providerjobaccounting.ReadLedger(", "providerjobaccounting.ValidateLedger("} {
		if !bytes.Contains(caller, []byte(call)) {
			t.Fatalf("pinned caller no longer invokes %s; update the wiring record", call)
		}
	}
}
