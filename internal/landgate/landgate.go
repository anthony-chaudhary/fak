// Package landgate is the pre-CAS gate a public worker land runs over the exact
// prospective commit (HEAD, parent HEAD^). It closes the four holes that let
// main turn red after a land that only compiled:
//
//   - gofmt: unformatted Go in the changed set is refused (go build never checks it).
//   - no-window exec: a changed non-test Go file that runs a bare exec.Command
//     without the windowgate config is refused.
//   - deleted-path refs: a deleted or renamed path still named by a surviving
//     non-doc file is refused (DELETED_PATH_REF, blocking at land).
//   - data readers: packages whose Go or test source names a changed or deleted
//     non-Go path (tools/*.py, docs/*.md, *.json fixtures) are tested before
//     the land, because a compile-only check never runs them.
//
// The gate is fail-closed: an unreadable diff or an unrunnable check refuses.
package landgate

import (
	"bytes"
	"fmt"
	"go/format"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/hooks"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

// Gate names, stable for receipts and tests.
const (
	GateGofmt             = "LAND_GOFMT"
	GateWindowExec        = "LAND_WINDOW_EXEC"
	GateDeletedPath       = "DELETED_PATH_REF"
	GateReaderTests       = "LAND_READER_TESTS"
	GateReaderPreexisting = "LAND_READER_PREEXISTING"
	GateReaderTimeout     = "LAND_READER_TESTS_TIMEOUT"
	GateReaderWhole       = "LAND_READER_WHOLE_PACKAGE"
	GateReaderUnchecked   = "LAND_READER_UNCHECKED"
	GateDiffUnread        = "LAND_DIFF_UNREADABLE"
	MaxReaderPackages     = 80
	minBasenameNeedle     = 8
)

// Refusal is one gate finding. An Advisory finding is reported in the land
// receipt but does not block (for example, a reader red already on base).
type Refusal struct {
	Gate     string
	Detail   string
	Advisory bool
}

// Blocking keeps only the findings that refuse the land.
func Blocking(rs []Refusal) []Refusal {
	var out []Refusal
	for _, r := range rs {
		if !r.Advisory {
			out = append(out, r)
		}
	}
	return out
}

// GoTestFunc runs `go test` over pkgs (import-relative, "./dir") inside dir with
// the -run selector run ("" runs every test) and returns pass/fail with the raw
// transcript. Injected so tests need no toolchain.
type GoTestFunc func(dir string, pkgs []string, run string) (ok bool, output string)

// Check runs every land gate over dir's HEAD^..HEAD. It returns all refusals;
// an empty slice means the candidate may proceed to the go build.
func Check(dir string, goTest GoTestFunc) []Refusal {
	d, err := hooks.ReadRangeDiff(dir, "HEAD^", "HEAD")
	if err != nil {
		return []Refusal{{Gate: GateDiffUnread, Detail: "cannot read HEAD^..HEAD diff: " + err.Error()}}
	}
	var out []Refusal
	out = append(out, gofmtRefusals(dir, d.StagedPaths)...)
	out = append(out, windowExecRefusals(dir, d.StagedPaths)...)
	out = append(out, deletedPathRefusals(d)...)
	out = append(out, readerTestRefusals(dir, d, goTest)...)
	return out
}

// Format renders refusals one per line for the land receipt.
func Format(rs []Refusal) string {
	parts := make([]string, 0, len(rs))
	for _, r := range rs {
		parts = append(parts, r.Gate+": "+r.Detail)
	}
	return strings.Join(parts, "; ")
}

// FormatSource reports whether src is gofmt-clean. CRLF is normalized first so a
// Windows checkout with CRLF endings is judged on its committed LF content.
func FormatSource(src []byte) (clean bool, err error) {
	norm := bytes.ReplaceAll(src, []byte("\r\n"), []byte("\n"))
	formatted, err := format.Source(norm)
	if err != nil {
		return false, err
	}
	return bytes.Equal(formatted, norm), nil
}

func gofmtRefusals(dir string, staged []string) []Refusal {
	var bad []string
	for _, p := range staged {
		if !strings.HasSuffix(p, ".go") {
			continue
		}
		src, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(p)))
		if err != nil {
			return []Refusal{{Gate: GateGofmt, Detail: "cannot read " + p + ": " + err.Error()}}
		}
		clean, err := FormatSource(src)
		if err != nil {
			bad = append(bad, p+" (does not parse: "+err.Error()+")")
			continue
		}
		if !clean {
			bad = append(bad, p)
		}
	}
	if len(bad) == 0 {
		return nil
	}
	return []Refusal{{Gate: GateGofmt, Detail: fmt.Sprintf("%d unformatted Go file(s), run gofmt -w: %s", len(bad), strings.Join(bad, ", "))}}
}

func windowExecRefusals(dir string, staged []string) []Refusal {
	var hits []string
	for _, p := range staged {
		if !strings.HasSuffix(p, ".go") || strings.HasSuffix(p, "_test.go") {
			continue
		}
		src, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(p)))
		if err != nil {
			continue // a deleted or unreadable path cannot run exec; go build owns that
		}
		hits = append(hits, windowgate.GoExecViolations(p, string(src))...)
	}
	if len(hits) == 0 {
		return nil
	}
	return []Refusal{{Gate: GateWindowExec, Detail: fmt.Sprintf("%d unsuppressed exec without windowgate.ConfigureBackgroundCommand: %s", len(hits), strings.Join(hits, "; "))}}
}

func deletedPathRefusals(d *hooks.StagedDiff) []Refusal {
	findings, err := hooks.CheckDeletedPathRef(d)
	if err != nil {
		return []Refusal{{Gate: GateDeletedPath, Detail: "deleted-path scan could not run: " + err.Error()}}
	}
	var out []Refusal
	for _, f := range findings {
		out = append(out, Refusal{Gate: GateDeletedPath, Detail: f.Detail})
	}
	return out
}

func readerTestRefusals(dir string, d *hooks.StagedDiff, goTest GoTestFunc) []Refusal {
	nonGo := nonGoPaths(d)
	if len(nonGo) == 0 {
		return nil
	}
	pkgs, err := ReaderPackages(dir, nonGo)
	if err != nil {
		return []Refusal{{Gate: GateReaderTests, Detail: "cannot map data readers: " + err.Error()}}
	}
	if len(pkgs) == 0 {
		return nil
	}
	if goTest == nil {
		return []Refusal{{Gate: GateReaderTests, Detail: "no test runner configured; refusing (fail closed)"}}
	}
	plan, err := ReaderRuns(dir, nonGo, pkgs)
	if err != nil {
		return []Refusal{{Gate: GateReaderTests, Detail: "cannot select reader tests: " + err.Error()}}
	}
	// Over budget never refuses: whole-package runs drop first, then the tail.
	plan, unchecked := budgetPlan(plan, MaxReaderPackages)
	var out []Refusal
	for _, r := range plan {
		if r.Why != "" {
			out = append(out, Refusal{Gate: GateReaderWhole, Detail: r.Pkg + " runs whole: " + r.Why, Advisory: true})
		}
	}
	if len(unchecked) > 0 {
		out = append(out, Refusal{Gate: GateReaderUnchecked, Detail: fmt.Sprintf("%d reader package(s) past the %d-package budget were not run (unchecked, not red): %s", len(unchecked), MaxReaderPackages, boundedList(unchecked, 20)), Advisory: true})
	}
	if len(plan) == 0 {
		return out
	}
	ok, output := runReaders(goTest, dir, plan)
	if ok {
		return out
	}
	if TimedOut(output) {
		return append(out, timeoutRefusal(planPkgs(plan), "candidate"))
	}
	return append(out, classifyReaderRed(dir, plan, output, goTest)...)
}

// nonGoPaths is the changed or deleted or renamed-from set that is not Go source:
// the data a test may read (docs, JSON fixtures, python tools, CI files).
func nonGoPaths(d *hooks.StagedDiff) []string {
	seen := map[string]bool{}
	var out []string
	for _, group := range [][]string{d.StagedPaths, d.DeletedPaths, d.RenamedFromPaths} {
		for _, p := range group {
			p = filepath.ToSlash(p)
			if p == "" || strings.HasSuffix(p, ".go") || seen[p] {
				continue
			}
			seen[p] = true
			out = append(out, p)
		}
	}
	sort.Strings(out)
	return out
}

// ReaderPackages returns the "./dir" package list of every Go file (test or not)
// in dir whose text names one of paths: the full path, or its basename when the
// basename is distinctive enough to avoid noise. Uses git grep on the candidate.
func ReaderPackages(dir string, paths []string) ([]string, error) {
	needles := map[string]bool{}
	for _, p := range paths {
		needles[p] = true
		if b := path.Base(p); len(b) >= minBasenameNeedle && path.Ext(b) != "" {
			needles[b] = true
		}
	}
	list := make([]string, 0, len(needles))
	for n := range needles {
		list = append(list, n)
	}
	sort.Strings(list)
	pat, err := os.CreateTemp("", "landgate-needles-*.txt")
	if err != nil {
		return nil, err
	}
	defer os.Remove(pat.Name())
	if _, err := pat.WriteString(strings.Join(list, "\n") + "\n"); err != nil {
		pat.Close()
		return nil, err
	}
	if err := pat.Close(); err != nil {
		return nil, err
	}
	cmd := exec.Command("git", "grep", "-l", "-I", "-F", "-f", pat.Name(), "--", "*.go")
	cmd.Dir = dir
	out, err := cmd.Output()
	if err != nil {
		// git grep exits 1 when nothing matches: no readers, not a failure.
		if ee, ok := err.(*exec.ExitError); ok && ee.ExitCode() == 1 {
			return nil, nil
		}
		return nil, err
	}
	dirs := map[string]bool{}
	for _, f := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f = strings.TrimSpace(f)
		if f == "" {
			continue
		}
		d := path.Dir(filepath.ToSlash(f))
		if d == "." {
			dirs["./"] = true
			continue
		}
		dirs["./"+d] = true
	}
	pkgs := make([]string, 0, len(dirs))
	for d := range dirs {
		pkgs = append(pkgs, d)
	}
	sort.Strings(pkgs)
	return pkgs, nil
}

// TouchedPackages returns the "./dir" list of every package the candidate
// touches: each directory holding a changed Go file (test or not) at HEAD. It
// replaces the whole-module `go build ./...` on the land path, which measured
// 4m28s on a warm lane; the full build stays in ci-fast. Empty means no Go
// package changed, so no compile is needed.
func TouchedPackages(dir string) ([]string, error) {
	d, err := hooks.ReadRangeDiff(dir, "HEAD^", "HEAD")
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var out []string
	for _, p := range d.StagedPaths {
		p = filepath.ToSlash(p)
		if !strings.HasSuffix(p, ".go") {
			continue
		}
		pkg := "./" + path.Dir(p)
		if path.Dir(p) == "." {
			pkg = "./"
		}
		if !seen[pkg] {
			seen[pkg] = true
			out = append(out, pkg)
		}
	}
	sort.Strings(out)
	return out, nil
}
