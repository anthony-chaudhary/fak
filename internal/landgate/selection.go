package landgate

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
)

// ReaderRun is one reader package and the -run selector it is tested under. An
// empty Run means every test in the package. A narrowed Run names only the
// top-level tests whose bodies name a changed non-Go path, so a reader run stays
// inside the 5-minute unit instead of running a whole large package.
type ReaderRun struct {
	Pkg string
	Run string
}

// testFuncRe matches a top-level Test function declaration at column 0.
var testFuncRe = regexp.MustCompile(`^func (Test[A-Za-z0-9_]*)\(`)

// ReaderRuns narrows each reader package in pkgs to the tests that name a path in
// paths. A package falls back to the whole package (Run "") when any needle hit
// sits outside a top-level Test function (package-level const, helper, non-test
// file), because that hit can be read by every test in the package.
func ReaderRuns(dir string, paths []string, pkgs []string) ([]ReaderRun, error) {
	needles := readerNeedles(paths)
	runs := make([]ReaderRun, 0, len(pkgs))
	for _, pkg := range pkgs {
		names, whole, err := packageSelection(dir, pkg, needles)
		if err != nil {
			return nil, err
		}
		run := ""
		if !whole && len(names) > 0 {
			run = runPattern(names)
		}
		runs = append(runs, ReaderRun{Pkg: pkg, Run: run})
	}
	return runs, nil
}

// readerNeedles is the full path plus a distinctive basename for each path.
func readerNeedles(paths []string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(s string) {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	for _, p := range paths {
		add(p)
		if b := path.Base(p); len(b) >= minBasenameNeedle && path.Ext(b) != "" {
			add(b)
		}
	}
	return out
}

// packageSelection scans one package directory. It returns the Test names whose
// bodies name a needle, and whole=true when any hit cannot be pinned to one.
func packageSelection(dir, pkg string, needles []string) ([]string, bool, error) {
	pkgDir := filepath.Join(dir, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
	entries, err := os.ReadDir(pkgDir)
	if err != nil {
		return nil, false, fmt.Errorf("read reader package %s: %w", pkg, err)
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(pkgDir, e.Name()))
		if err != nil {
			return nil, false, fmt.Errorf("read %s/%s: %w", pkg, e.Name(), err)
		}
		src := string(raw)
		if !containsAny(src, needles) {
			continue
		}
		if !strings.HasSuffix(e.Name(), "_test.go") {
			return nil, true, nil
		}
		fileNames, whole := selectTests(src, needles)
		if whole {
			return nil, true, nil
		}
		names = append(names, fileNames...)
	}
	return uniqueStrings(names), false, nil
}

// selectTests walks one test file's top-level declarations. A needle line inside
// a top-level Test function selects that test; any needle line outside one (a
// package-level declaration or a helper) makes the whole package a reader.
func selectTests(src string, needles []string) ([]string, bool) {
	var names []string
	current := ""
	for _, line := range strings.Split(src, "\n") {
		if startsTopLevel(line) {
			current = ""
			if m := testFuncRe.FindStringSubmatch(line); m != nil {
				current = m[1]
			}
		}
		if !containsAny(line, needles) {
			continue
		}
		if current == "" {
			return nil, true
		}
		names = append(names, current)
	}
	return uniqueStrings(names), false
}

// startsTopLevel reports whether a line opens a new column-0 declaration.
func startsTopLevel(line string) bool {
	if line == "" {
		return false
	}
	switch line[0] {
	case ' ', '\t', '}', ')', '/':
		return false
	}
	return true
}

func containsAny(s string, needles []string) bool {
	for _, n := range needles {
		if strings.Contains(s, n) {
			return true
		}
	}
	return false
}

// runPattern is an anchored -run regexp naming exactly the given tests.
func runPattern(names []string) string {
	quoted := make([]string, 0, len(names))
	for _, n := range names {
		quoted = append(quoted, regexp.QuoteMeta(n))
	}
	return "^(?:" + strings.Join(quoted, "|") + ")$"
}

// runReaders runs every planned package. Whole-package runs share one go test
// call; each narrowed package runs under its own -run. The transcripts are
// concatenated so classification sees every failing package.
func runReaders(goTest GoTestFunc, dir string, plan []ReaderRun) (bool, string) {
	ok := true
	var transcript strings.Builder
	var whole []string
	for _, r := range plan {
		if r.Run == "" {
			whole = append(whole, r.Pkg)
			continue
		}
		pass, out := goTest(dir, []string{r.Pkg}, r.Run)
		ok = ok && pass
		transcript.WriteString(out)
	}
	if len(whole) > 0 {
		pass, out := goTest(dir, whole, "")
		ok = ok && pass
		transcript.WriteString(out)
	}
	return ok, transcript.String()
}

// planPkgs lists the packages of a plan in plan order.
func planPkgs(plan []ReaderRun) []string {
	out := make([]string, 0, len(plan))
	for _, r := range plan {
		out = append(out, r.Pkg)
	}
	return out
}
