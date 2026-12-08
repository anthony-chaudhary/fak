package witness

import (
	"context"
	"encoding/json"
	"errors"
	"path"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

const (
	SymptomModeExistingTest = "existing_test"
	SymptomModeChangedTest  = "changed_test"
)

var existingSelectorPattern = regexp.MustCompile(`^\^(?:[A-Za-z_][A-Za-z0-9_]*|\([A-Za-z_][A-Za-z0-9_]*(?:\|[A-Za-z_][A-Za-z0-9_]*)*\))\$$`)

func (r *Resolver) WithSymptomExistingPackages(pkgs []string) *Resolver {
	r.symptomExistingPkgs = normalizeTags(pkgs)
	return r
}

func (r *Resolver) WithSymptomExistingBase(base string) *Resolver {
	r.symptomExistingBase = strings.TrimSpace(base)
	return r
}

func (r *Resolver) SymptomWitnessMode() string {
	return r.symptomMode
}

func ValidateSymptomExistingPackage(pkg string) error {
	switch {
	case pkg == "":
		return errors.New("empty existing package")
	case strings.Contains(pkg, "\\"):
		return errors.New("existing package must use forward slashes")
	case filepath.IsAbs(pkg) || strings.HasPrefix(pkg, "/") || (len(pkg) >= 2 && pkg[1] == ':'):
		return errors.New("existing package must be relative")
	case !strings.HasPrefix(pkg, "./"):
		return errors.New("existing package must start with ./")
	case strings.Contains(pkg, "//"):
		return errors.New("existing package must not contain empty segments")
	case strings.HasSuffix(pkg, "/"):
		return errors.New("existing package must not end with a slash")
	case strings.ContainsAny(pkg, "*?[]") || strings.Contains(pkg, "..."):
		return errors.New("existing package must not contain wildcards")
	}
	rest := strings.TrimPrefix(pkg, "./")
	if rest == "" || rest == "." {
		return errors.New("existing package must name a package directory")
	}
	for _, seg := range strings.Split(rest, "/") {
		if seg == ".." {
			return errors.New("existing package must not contain parent segments")
		}
	}
	if "./"+path.Clean(rest) != pkg {
		return errors.New("existing package must be in canonical form")
	}
	return nil
}

func existingSelectorAnchored(selector string) bool {
	if !existingSelectorPattern.MatchString(selector) {
		return false
	}
	body := strings.TrimSuffix(strings.TrimPrefix(selector, "^"), "$")
	body = strings.TrimSuffix(strings.TrimPrefix(body, "("), ")")
	for _, name := range strings.Split(body, "|") {
		if !strings.HasPrefix(name, "Test") && !strings.HasPrefix(name, "Example") && !strings.HasPrefix(name, "Fuzz") {
			return false
		}
	}
	return true
}

func (r *Resolver) symptomExistingEligible(mandatoryExec bool) bool {
	return len(r.symptomExistingPkgs) > 0 && len(r.symptomTests) > 0 && (mandatoryExec || SymptomExecEnabled())
}

type existEvent struct {
	run, pass, fail, skip bool
}

func existingTopLevel(out string) ([]string, map[string]*existEvent) {
	events := map[string]*existEvent{}
	var order []string
	for _, line := range strings.Split(out, "\n") {
		var event goTestJSONEvent
		if json.Unmarshal([]byte(line), &event) != nil || event.Test == "" || strings.Contains(event.Test, "/") {
			continue
		}
		e := events[event.Test]
		if e == nil {
			e = &existEvent{}
			events[event.Test] = e
		}
		switch event.Action {
		case "run":
			if !e.run {
				order = append(order, event.Test)
			}
			e.run = true
		case "pass":
			e.pass = true
		case "fail":
			e.fail = true
		case "skip":
			e.skip = true
		}
	}
	return order, events
}

func (r *Resolver) resolveSymptomExisting(ctx context.Context, ref, nameOnly string) (abi.WitnessOutcome, string) {
	r.symptomMode = SymptomModeExistingTest
	for _, pkg := range r.symptomExistingPkgs {
		if err := ValidateSymptomExistingPackage(pkg); err != nil {
			return abi.WitnessRefuted, "existing test witness: " + err.Error()
		}
	}
	for _, selector := range r.symptomTests {
		if _, err := regexp.Compile(selector); err != nil {
			return abi.WitnessAbstain, "existing test witness: invalid symptom test selector"
		}
		if strings.Contains(selector, "/") {
			return abi.WitnessRefuted, "existing test witness: subtest selector not supported (top-level tests only)"
		}
		if !existingSelectorAnchored(selector) {
			return abi.WitnessRefuted, "existing test witness: selector must be an anchored exact test name (^Name$ or ^(A|B)$ with Test, Example or Fuzz names)"
		}
	}
	if existingPathsTouchTestdata(nameOnly) {
		return abi.WitnessRefuted, "existing test witness: commit touches testdata fixtures"
	}
	if existingChangesExpectations(nameOnly, r.symptomExistingPkgs) {
		return abi.WitnessRefuted, existingExpectationDetail
	}
	if r.symptomExistingBase == "" {
		return abi.WitnessRefuted, "existing test witness: land base not given (pass --base-sha)"
	}

	exec := r.execRun
	if exec == nil {
		exec = commandRunner
	}
	git := r.run
	if git == nil {
		git = gitRunner
	}
	v := NewExecutionVerifierWithRunners(r.run, exec, r.dir)
	commit, ok := v.revParse(ctx, ref+"^{commit}")
	if !ok {
		return abi.WitnessAbstain, "candidate commit not found"
	}
	parent, ok := v.revParse(ctx, commit+"^")
	if !ok {
		return abi.WitnessAbstain, "parent commit not found"
	}
	base, ok := v.revParse(ctx, r.symptomExistingBase+"^{commit}")
	if !ok {
		return abi.WitnessAbstain, "land base commit not found"
	}
	// The candidate is built on the CURRENT trunk tip, which may have advanced past the
	// pinned base while the worker was in flight. The red-then-green proof runs at that
	// parent, so a parent descending from the base is sound; only a parent off the
	// base's line is a real mismatch.
	if parent != base {
		if _, code, err := git(ctx, r.dir, "merge-base", "--is-ancestor", base, parent); err != nil || code != 0 {
			return abi.WitnessRefuted, "existing test witness: candidate parent is not the land base or a descendant of it"
		}
	}
	for _, pkg := range r.symptomExistingPkgs {
		dir := strings.TrimPrefix(pkg, "./")
		out, code, err := git(ctx, r.dir, "cat-file", "-t", commit+":"+dir)
		if err != nil || code != 0 || strings.TrimSpace(out) != "tree" {
			return abi.WitnessRefuted, "existing test witness: selected package directory not found in candidate tree"
		}
	}
	if detail, refused := existingGeneratedRefusal(ctx, git, r.dir, commit, nameOnly, r.symptomExistingPkgs); refused {
		return abi.WitnessRefuted, detail
	}

	commitDir, cleanupCommit, err := v.scratchWorktree(ctx, commit)
	if err != nil {
		return abi.WitnessAbstain, "candidate scratch worktree failed"
	}
	defer cleanupCommit()
	parentDir, cleanupParent, err := v.scratchWorktree(ctx, parent)
	if err != nil {
		return abi.WitnessAbstain, "parent scratch worktree failed"
	}
	defer cleanupParent()
	tags := mergeTags(nil, r.symptomTags)

	expected := make(map[string][]string, len(r.symptomExistingPkgs))
	// One selector set serves every package. A package a selector does not name is
	// skipped, not refused; the proof is that each selector names a test somewhere.
	selectorSeen := make([]bool, len(r.symptomTests))
	for _, pkg := range r.symptomExistingPkgs {
		res := runSelectedGoTestsScoped(ctx, exec, commitDir, []string{pkg}, tags, r.symptomTests, true)
		switch {
		case res.timedOut:
			return abi.WitnessAbstain, "existing test witness: candidate selected symptom test timed out"
		case res.runErr != nil:
			return abi.WitnessAbstain, "existing test witness: candidate selected test execution failed"
		case res.workspaceBroken:
			return abi.WitnessAbstain, "existing test witness: candidate could not load go.work"
		case res.buildFailure:
			r.symptomExcerpt = symptomFailureExcerpt(res.output)
			return abi.WitnessRefuted, "existing test witness: candidate selected symptom test did not build"
		case !res.matched:
			continue
		case !res.passed:
			r.symptomExcerpt = symptomFailureExcerpt(res.output)
			return abi.WitnessRefuted, "existing test witness: candidate selected symptom test failed"
		}
		order, events := existingTopLevel(res.raw)
		if len(order) == 0 {
			return abi.WitnessRefuted, "existing test witness: candidate symptom selector matched no executed test"
		}
		for _, name := range order {
			if !events[name].pass {
				return abi.WitnessRefuted, "existing test witness: candidate selected symptom test failed: " + name + " has no pass event"
			}
		}
		for i, seen := range res.seenSel {
			selectorSeen[i] = selectorSeen[i] || seen
		}
		expected[pkg] = order
	}
	if len(expected) == 0 {
		return abi.WitnessRefuted, "existing test witness: candidate symptom selector matched no executed test"
	}
	for _, seen := range selectorSeen {
		if !seen {
			return abi.WitnessRefuted, "existing test witness: candidate symptom selector matched no executed test"
		}
	}

	for _, pkg := range r.symptomExistingPkgs {
		names := expected[pkg]
		if len(names) == 0 {
			continue
		}
		res := runSelectedGoTestsScoped(ctx, exec, parentDir, []string{pkg}, tags, r.symptomTests, true)
		switch {
		case res.timedOut:
			return abi.WitnessAbstain, "existing test witness: parent selected symptom test timed out"
		case res.runErr != nil:
			return abi.WitnessAbstain, "existing test witness: parent selected test execution failed"
		case res.workspaceBroken:
			return abi.WitnessAbstain, "existing test witness: parent could not load go.work"
		case res.buildFailure:
			r.symptomExcerpt = symptomFailureExcerpt(res.output)
			return abi.WitnessRefuted, "existing test witness: parent selected symptom test did not build"
		case !res.matched:
			return abi.WitnessRefuted, "existing test witness: parent symptom selector matched no executed test"
		}
		_, events := existingTopLevel(res.raw)
		var missing []string
		for _, name := range names {
			e := events[name]
			if e != nil && e.pass {
				return abi.WitnessRefuted, "existing test witness: selected test passed at parent: " + name
			}
			if e != nil && e.skip {
				return abi.WitnessRefuted, "existing test witness: not reproducible at parent: " + name + " was skipped at parent"
			}
			if e == nil || !e.run || !e.fail {
				missing = append(missing, name)
			}
		}
		for _, name := range missing {
			iso := runSelectedGoTests(ctx, exec, parentDir, []string{pkg}, tags, exactTestSelectors([]string{name}))
			switch {
			case iso.timedOut || iso.runErr != nil || iso.workspaceBroken:
				return abi.WitnessAbstain, "existing test witness: parent isolation rerun could not finish"
			case iso.buildFailure:
				r.symptomExcerpt = symptomFailureExcerpt(iso.output)
				return abi.WitnessRefuted, "existing test witness: parent isolation rerun did not build"
			case !iso.matched:
				return abi.WitnessRefuted, "existing test witness: parent isolation rerun matched no executed test"
			}
			_, ie := existingTopLevel(iso.raw)
			if e := ie[name]; e == nil || e.pass || e.skip || !e.run || !e.fail {
				return abi.WitnessRefuted, "existing test witness: not reproducible at parent: " + name + " did not fail in isolation"
			}
		}
		again := runSelectedGoTests(ctx, exec, parentDir, []string{pkg}, tags, exactTestSelectors(names))
		switch {
		case again.timedOut:
			return abi.WitnessAbstain, "existing test witness: parent rerun timed out"
		case again.runErr != nil:
			return abi.WitnessAbstain, "existing test witness: parent rerun execution failed"
		case again.workspaceBroken:
			return abi.WitnessAbstain, "existing test witness: parent rerun could not load go.work"
		case again.buildFailure:
			r.symptomExcerpt = symptomFailureExcerpt(again.output)
			return abi.WitnessRefuted, "existing test witness: parent rerun did not build"
		case !again.matched:
			return abi.WitnessRefuted, "existing test witness: parent rerun matched no executed test"
		}
		_, re := existingTopLevel(again.raw)
		for _, name := range names {
			if e := re[name]; e == nil || e.pass || e.skip || !e.run || !e.fail {
				return abi.WitnessRefuted, "existing test witness: not reproducible at parent: " + name + " did not fail again on rerun"
			}
		}
	}

	var confirmed []string
	for _, pkg := range r.symptomExistingPkgs {
		names := expected[pkg]
		if len(names) == 0 {
			continue
		}
		res := runSelectedGoTests(ctx, exec, commitDir, []string{pkg}, tags, exactTestSelectors(names))
		switch {
		case res.timedOut:
			return abi.WitnessAbstain, "existing test witness: candidate per-test rerun timed out"
		case res.runErr != nil:
			return abi.WitnessAbstain, "existing test witness: candidate per-test rerun execution failed"
		case res.workspaceBroken:
			return abi.WitnessAbstain, "existing test witness: candidate could not load go.work"
		case res.buildFailure:
			r.symptomExcerpt = symptomFailureExcerpt(res.output)
			return abi.WitnessRefuted, "existing test witness: candidate selected symptom test did not build"
		case !res.matched:
			return abi.WitnessRefuted, "existing test witness: candidate per-test rerun matched no executed test"
		}
		passed := namesByState(names, res, symptomTestPassed)
		if len(passed) != len(names) {
			r.symptomExcerpt = symptomFailureExcerpt(res.output)
			return abi.WitnessRefuted, "existing test witness: candidate did not pass " + symptomNameList(namesNotIn(names, passed)) + ", which failed at parent"
		}
		confirmed = append(confirmed, names...)
	}
	return abi.WitnessConfirmed, "existing test witness: " + symptomNameList(confirmed) + " failed at parent and passed at candidate"
}

const existingExpectationDetail = "existing test witness: commit changes expectation files (go.mod, go.sum, go.work, a non-Go file in a selected package, or generated-data .go; generated-data is refused by name or Code generated header only)"

func existingGeneratedRefusal(ctx context.Context, git Runner, dir, commit, nameOnly string, pkgs []string) (string, bool) {
	for _, p := range existingChangedPaths(nameOnly) {
		if !strings.HasSuffix(p, ".go") || !existingInSelectedDir(p, pkgs) {
			continue
		}
		out, code, err := git(ctx, dir, "show", commit+":"+p)
		if err != nil || code != 0 {
			return existingExpectationDetail, true
		}
		if existingGeneratedHeader(out) {
			return existingExpectationDetail, true
		}
	}
	return "", false
}

func existingGeneratedHeader(src string) bool {
	for _, line := range strings.Split(src, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "// Code generated ") && strings.Contains(line, "DO NOT EDIT") {
			return true
		}
	}
	return false
}

func existingInSelectedDir(p string, pkgs []string) bool {
	for _, pkg := range pkgs {
		if path.Dir(p) == path.Clean(strings.TrimPrefix(pkg, "./")) {
			return true
		}
	}
	return false
}

func existingChangedPaths(nameOnly string) []string {
	var out []string
	for _, line := range strings.Split(nameOnly, "\n") {
		if p := strings.ReplaceAll(strings.TrimRight(line, "\r"), "\\", "/"); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func namesNotIn(names, have []string) []string {
	in := make(map[string]bool, len(have))
	for _, h := range have {
		in[h] = true
	}
	var out []string
	for _, n := range names {
		if !in[n] {
			out = append(out, n)
		}
	}
	return out
}

func existingPathsTouchTestdata(nameOnly string) bool {
	for _, p := range existingChangedPaths(nameOnly) {
		if isUnderTestdata(p) {
			return true
		}
	}
	return false
}

func existingChangesExpectations(nameOnly string, pkgs []string) bool {
	for _, p := range existingChangedPaths(nameOnly) {
		switch path.Base(p) {
		case "go.mod", "go.sum", "go.work":
			return true
		}
		if strings.HasSuffix(p, ".go") {
			base := path.Base(p)
			if strings.HasSuffix(base, "_gen.go") || strings.HasSuffix(base, "_generated.go") || strings.HasPrefix(base, "zz_generated") {
				if existingInSelectedDir(p, pkgs) {
					return true
				}
			}
			continue
		}
		for _, pkg := range pkgs {
			dir := path.Clean(strings.TrimPrefix(pkg, "./"))
			if dir == "." || strings.HasPrefix(p, dir+"/") {
				return true
			}
		}
	}
	return false
}
