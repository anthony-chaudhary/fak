package main

// `fak affected` -- the fast inner-loop test gate. It runs `go test` for ONLY the
// packages your working-tree change can affect -- the changed packages plus every
// package that (transitively, test imports included) imports one -- instead of the full
// `go test ./...`. For a fleet editing one leaf at a time, that turns the multi-minute
// green gate into a seconds-long pre-commit check you can afford to run on every change,
// without dropping coverage on what you touched.
//
//	fak affected                 run go test on the affected packages (working tree vs HEAD)
//	fak affected --list          print the affected import paths and exit (no tests run)
//	fak affected --json          print the selection plan as JSON and exit
//	fak affected --base origin/main   select everything changed since a base ref
//	fak affected --budget 30s --report .fak/verify-loop-affected.json
//	fak affected --file internal/foo/foo.go   test a representative one-file change
//	fak affected --short -- -run TestX   pass-through flags to go test (after --)
//	fak affected --blame --mine internal/foo/foo.go   attribute each red package
//	     mine | peer-wip | peer-preexisting (#2138); exit reflects only 'mine' reds
//	fak affected --rerun-fail 2   on a red run, rerun the failing packages up to 2×;
//	     a package that fails then passes is FLAKY_PASSED_ON_RETRY — non-deterministic,
//	     not your diff — exonerated for the loop, fail-closed on harness errors
//
// It is the impure shell over internal/affectedtests: it gathers the changed files
// (`git diff`), the import graph (`go list -json ./...`), folds them through the pure
// affectedtests.Select, and execs `go test`. `make ci` still runs the full `go test
// ./...` as the authoritative oracle -- this is the fast inner loop, not a replacement
// (see the package doc's stated limit).

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/affectedtests"
	"github.com/anthony-chaudhary/fak/internal/computebuild/goenv"
	"github.com/anthony-chaudhary/fak/internal/procguard"
	"github.com/anthony-chaudhary/fak/internal/windowgate"
	"github.com/anthony-chaudhary/fak/internal/worktreeprune"
)

func cmdAffected(argv []string) { os.Exit(runAffected(os.Stdout, os.Stderr, argv)) }

var (
	affectedChangedFiles = gitChangedFiles
	affectedListGraph    = goListGraph
	affectedRunGoTest    = runAffectedGoTest
	affectedBaselineRed  = runAffectedBaselineRed
	affectedRerunFailed  = runAffectedRerunFailed
	affectedDiffLines    = gitDiffChangedLines
	affectedReadPkgFiles = readPackageGoFiles
	affectedNow          = time.Now
)

// affectedPlan is the JSON view (-json): the deterministic selection the shell derived
// before running any test, so a peer can reproduce it from the same tree.
type affectedPlan struct {
	Base             string                                `json:"base"`
	ChangedFiles     []string                              `json:"changed_files"`
	ChangedPackages  []string                              `json:"changed_packages"`
	SelectedPackages []string                              `json:"selected_packages"`
	TotalPackages    int                                   `json:"total_packages"`
	Narrowed         map[string]affectedtests.NarrowResult `json:"narrowed,omitempty"`
	Batches          []affectedtests.ExecutionBatch        `json:"batches,omitempty"`
}

type affectedRunReport struct {
	Schema           string   `json:"schema"`
	Mode             string   `json:"mode"`
	Base             string   `json:"base,omitempty"`
	ChangedFiles     []string `json:"changed_files"`
	ChangedPackages  []string `json:"changed_packages"`
	SelectedPackages []string `json:"selected_packages"`
	TotalPackages    int      `json:"total_packages"`
	Command          []string `json:"command,omitempty"`
	BudgetMS         int64    `json:"budget_ms,omitempty"`
	ElapsedMS        int64    `json:"elapsed_ms"`
	Verdict          string   `json:"verdict"`
	Reason           string   `json:"reason,omitempty"`
	// BaselineRef + Blame are the #2138 attribution evidence (--blame): each failing
	// package tagged mine | peer-wip | peer-preexisting against the clean baseline.
	BaselineRef string                `json:"baseline_ref,omitempty"`
	Blame       []affectedtests.Blame `json:"blame,omitempty"`
	// RerunAttempts + FlakyPackages are the --rerun-fail evidence: how many same-tree
	// reruns were allowed and which failing packages passed on one (flaky, exonerated).
	RerunAttempts int      `json:"rerun_attempts,omitempty"`
	FlakyPackages []string `json:"flaky_packages,omitempty"`
}

func runAffected(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak affected", flag.ContinueOnError)
	fs.SetOutput(stderr)
	verbFlagUsage(fs, "affected")
	base := fs.String("base", "", "git ref to diff against (default: working tree vs HEAD). e.g. --base origin/main selects everything changed since the base")
	var explicitFiles pathList
	fs.Var(&explicitFiles, "file", "repo-relative changed file to test as the representative change (repeatable; bypasses git diff)")
	list := fs.Bool("list", false, "print the affected package import paths and exit without running tests")
	asJSON := fs.Bool("json", false, "print the selection plan as JSON and exit without running tests")
	short := fs.Bool("short", false, "pass -short to go test")
	verbose := fs.Bool("v", false, "pass -v to go test")
	failfast := fs.Bool("failfast", false, "pass -failfast to go test and stop on the first failing batch")
	narrow := fs.Bool("narrow", true, "narrow touched packages via AST symbol analysis to a -run regex (use --narrow=false to disable)")
	run := fs.String("run", "", "pass -run <regexp> to go test")
	count := fs.Int("count", 0, "pass -count <n> to go test (0 = omit; -count=1 bypasses the test cache)")
	timeout := fs.String("timeout", "", "pass -timeout <dur> to go test (e.g. 120s)")
	budget := fs.Duration("budget", 0, "fail with GATE_LATENCY_REGRESSION if the affected go test run exceeds this duration (e.g. 30s)")
	reportPath := fs.String("report", "", "write a measured verify-loop report JSON after running tests")
	blame := fs.Bool("blame", false, "on a red run, attribute each failing package mine | peer-wip | peer-preexisting (clean-baseline rerun + --mine closure, #2138); the exit code then reflects only 'mine' reds")
	var mineFiles pathList
	fs.Var(&mineFiles, "mine", "repo-relative file YOU changed (repeatable; implies --blame — a red package outside these files' affected closure is attributed peer-wip)")
	rerunFail := fs.Int("rerun-fail", 0, "on a red run, rerun the failing packages up to N× on the same tree; a package that fails then passes is FLAKY_PASSED_ON_RETRY (non-deterministic, not your diff) — exonerated for the loop, fail-closed on harness errors")
	if !parseFlags(fs, argv) {
		return 2
	}
	if *budget < 0 {
		fmt.Fprintln(stderr, "fak affected: --budget must be non-negative")
		return 2
	}
	if *rerunFail < 0 {
		fmt.Fprintln(stderr, "fak affected: --rerun-fail must be non-negative")
		return 2
	}
	passthrough := fs.Args() // anything after -- (flag stops at the first non-flag/--)
	if len(mineFiles) > 0 {
		*blame = true // declaring your own files only means anything through the attribution rung
	}

	root := repoRoot()
	start := affectedNow()

	changedFiles := append([]string(nil), explicitFiles...)
	if len(changedFiles) == 0 {
		var err error
		changedFiles, err = affectedChangedFiles(root, *base)
		if err != nil {
			fmt.Fprintf(stderr, "fak affected: discovering changed files: %v\n", err)
			return 1
		}
	}
	for i := range changedFiles {
		changedFiles[i] = repoSlash(changedFiles[i])
	}
	sort.Strings(changedFiles)

	fileToPkg, edges, total, err := affectedListGraph(root)
	if err != nil {
		fmt.Fprintf(stderr, "fak affected: %v\n", err)
		return 1
	}

	changedPkgs := affectedtests.ChangedPackages(fileToPkg, changedFiles)
	selected := affectedtests.Select(edges, changedPkgs)

	var narrowed map[string]affectedtests.NarrowResult
	if *narrow && *run == "" && len(changedPkgs) > 0 {
		narrowed = computeAffectedNarrowing(root, *base, changedFiles, changedPkgs, fileToPkg)
	}
	steps := affectedtests.PlanExecution(selected, narrowed)
	batches := affectedtests.GroupExecutionBatches(steps)

	if *asJSON {
		plan := affectedPlan{
			Base:             *base,
			ChangedFiles:     changedFiles,
			ChangedPackages:  changedPkgs,
			SelectedPackages: selected,
			TotalPackages:    total,
		}
		if len(narrowed) > 0 {
			plan.Narrowed = narrowed
			plan.Batches = batches
		}
		_ = writeIndentedJSONNoEscape(stdout, plan)
		return 0
	}

	if *list {
		for _, p := range selected {
			fmt.Fprintln(stdout, p)
		}
		return 0
	}

	if len(selected) == 0 {
		fmt.Fprintf(stderr, "fak affected: no Go packages affected by the change (%d changed file(s)) -- nothing to test\n", len(changedFiles))
		if *reportPath != "" {
			rep := newAffectedRunReport(*base, changedFiles, changedPkgs, selected, total, nil, *budget, affectedNow().Sub(start), "NOOP", "no Go packages affected")
			if err := writeAffectedRunReport(*reportPath, rep); err != nil {
				fmt.Fprintf(stderr, "fak affected: write report: %v\n", err)
				return 1
			}
		}
		return 0
	}

	fmt.Fprintf(stderr, "fak affected: testing %d/%d package(s) affected by %d changed file(s)%s\n",
		len(selected), total, len(changedFiles), baseNote(*base))
	for _, st := range steps {
		if st.Narrowed {
			fmt.Fprintf(stderr, "fak affected: narrowed %s -run %s (%d/%d tests)\n",
				st.Pkg, st.RunRegex, st.EstimatedTests, narrowed[st.Pkg].TotalTests)
		}
	}

	// With --blame or --rerun-fail the test stream is additionally teed into a buffer so
	// the per-package FAIL verdict lines can be parsed (for attribution / rerun); the
	// operator still sees the full output live either way.
	testOut := stdout
	var teed bytes.Buffer
	if *blame || *rerunFail > 0 {
		testOut = io.MultiWriter(stdout, &teed)
	}
	var args, goTestFlags []string
	code := 0
	var runErr error
	for _, b := range batches {
		runRegex := *run
		if runRegex == "" {
			runRegex = b.RunRegex
		}
		bArgs, bFlags := affectedGoTestArgs(*short, *verbose, *failfast, runRegex, *count, *timeout, passthrough, b.Packages)
		if len(args) == 0 {
			args = bArgs
			goTestFlags = bFlags
		}
		bCode, bErr := affectedRunGoTest(root, bArgs, testOut, stderr)
		if bErr != nil && runErr == nil {
			runErr = bErr
		}
		if bCode != 0 && code == 0 {
			code = bCode
		}
		if *failfast && (bErr != nil || bCode != 0) {
			break
		}
	}
	elapsed := affectedNow().Sub(start)
	verdict, reason := affectedInitialVerdict(code, runErr, elapsed, *budget)

	exitCode := code
	var blames []affectedtests.Blame
	var flaky []string
	baselineRef := *base
	if baselineRef == "" {
		baselineRef = "HEAD"
	}
	if verdict == "TEST_FAILED" && (*rerunFail > 0 || *blame) {
		failing := affectedtests.FailedPackages(teed.String())
		if len(failing) == 0 {
			fmt.Fprintln(stderr, "fak affected: could not parse per-package FAIL lines from the test output; keeping the red exit unattributed")
		} else {
			// --rerun-fail runs FIRST: a package that is not even reproducibly red on the
			// same tree is flaky, and there is nothing for --blame to attribute. Only the
			// packages that stay red after every rerun reach the attribution rung.
			stillFailing := failing
			if *rerunFail > 0 {
				flaky, stillFailing = rerunAffectedFlaky(stderr, root, goTestFlags, failing, *rerunFail)
			}
			switch {
			case len(stillFailing) == 0:
				// Every failing package passed on a same-tree rerun: non-deterministic,
				// not a deterministic regression from this diff. Green for the loop —
				// recorded and loud; make ci on the merged tree stays the oracle.
				verdict = affectedtests.FlakyPassedOnRetry
				reason = fmt.Sprintf("all %d failing package(s) passed on rerun (flaky); green for your diff — make ci on the merged tree stays the oracle", len(flaky))
				fmt.Fprintf(stderr, "fak affected: %s\n", reason)
				exitCode = 0
			case *blame:
				blames = attributeAffectedFailures(stderr, root, baselineRef, goTestFlags, stillFailing, mineFiles, changedFiles, fileToPkg, edges)
				mineCount := 0
				for _, b := range blames {
					if b.Class == affectedtests.BlameMine {
						mineCount++
					}
					fmt.Fprintf(stderr, "fak affected blame: %s — %s: %s\n", b.Package, b.Class, b.Evidence)
				}
				if len(blames) > 0 && mineCount == 0 {
					// Every remaining red is positively a peer's: green for THIS diff. The
					// witness the issue asked for — no stash-and-rerun cycle to prove it.
					verdict = "PEER_RED_ONLY"
					reason = fmt.Sprintf("all %d failing package(s) attributed to peers (peer-wip / peer-preexisting); green for your diff — make ci on the merged tree stays the oracle", len(blames))
					fmt.Fprintf(stderr, "fak affected: %s\n", reason)
					exitCode = 0
				} else if len(blames) > 0 {
					reason = fmt.Sprintf("go test exited %d; %d/%d failing package(s) attributed mine", code, mineCount, len(blames))
				}
			}
			// Exoneration (flaky or peer-attributed) clears the red, not the clock: a
			// budget breach the TEST_FAILED verdict pre-empted still fails the gate.
			if exitCode == 0 && *budget > 0 && elapsed > *budget {
				verdict = "GATE_LATENCY_REGRESSION"
				reason = fmt.Sprintf("elapsed %s exceeded budget %s (reds exonerated)", roundDuration(elapsed), *budget)
			}
		}
	}

	if *reportPath != "" {
		rep := newAffectedRunReport(*base, changedFiles, changedPkgs, selected, total, append([]string{"go"}, args...), *budget, elapsed, verdict, reason)
		if len(blames) > 0 {
			rep.BaselineRef = baselineRef
			rep.Blame = blames
		}
		if *rerunFail > 0 {
			rep.RerunAttempts = *rerunFail
			rep.FlakyPackages = flaky
		}
		if err := writeAffectedRunReport(*reportPath, rep); err != nil {
			fmt.Fprintf(stderr, "fak affected: write report: %v\n", err)
			return 1
		}
	}
	if runErr != nil {
		fmt.Fprintf(stderr, "fak affected: running go test: %v\n", runErr)
		return 1
	}
	if exitCode != 0 {
		return exitCode
	}
	if verdict == "GATE_LATENCY_REGRESSION" {
		fmt.Fprintf(stderr, "GATE_LATENCY_REGRESSION: affected test run took %s over budget %s\n", roundDuration(elapsed), *budget)
		return 1
	}
	return 0
}

// affectedGoTestArgs builds the `go test …` argv for the affected run and the goTestFlags
// slice replayed verbatim on a flaky rerun. goTestFlags is everything between the "test" verb
// and the selected packages — the -short/-v/-run/… flags plus post-`--` passthrough — so a
// rerun re-tests exactly what failed under the same filters.
func affectedGoTestArgs(short, verbose, failfast bool, run string, count int, timeout string, passthrough, selected []string) (args, goTestFlags []string) {
	args = []string{"test"}
	if short {
		args = append(args, "-short")
	}
	if verbose {
		args = append(args, "-v")
	}
	if failfast {
		args = append(args, "-failfast")
	}
	if run != "" {
		args = append(args, "-run", run)
	}
	if count != 0 {
		args = append(args, fmt.Sprintf("-count=%d", count))
	}
	if timeout != "" {
		args = append(args, "-timeout", timeout)
	}
	args = append(args, passthrough...)
	args = append(args, selected...)
	goTestFlags = append([]string(nil), args[1:len(args)-len(selected)]...)
	return args, goTestFlags
}

func computeAffectedNarrowing(root, baseRef string, changedFiles, changedPkgs []string, fileToPkg map[string]string) map[string]affectedtests.NarrowResult {
	diffByFile, err := affectedDiffLines(root, baseRef, changedFiles)
	if err != nil {
		out := make(map[string]affectedtests.NarrowResult, len(changedPkgs))
		for _, pkg := range changedPkgs {
			out[pkg] = affectedtests.NarrowResult{FallbackReason: err.Error()}
		}
		return out
	}
	out := make(map[string]affectedtests.NarrowResult, len(changedPkgs))
	for _, pkg := range changedPkgs {
		pkgDir := pkgDirFromFiles(fileToPkg, pkg)
		if pkgDir == "" {
			out[pkg] = affectedtests.NarrowResult{FallbackReason: "package directory unknown"}
			continue
		}
		srcFiles, rerr := affectedReadPkgFiles(root, pkgDir)
		if rerr != nil {
			out[pkg] = affectedtests.NarrowResult{FallbackReason: rerr.Error()}
			continue
		}
		out[pkg] = affectedtests.NarrowPackage(pkgDir, srcFiles, changedFiles, diffByFile)
	}
	return out
}

func pkgDirFromFiles(fileToPkg map[string]string, pkg string) string {
	var best string
	for f, p := range fileToPkg {
		if p != pkg {
			continue
		}
		d := path.Dir(f)
		if best == "" || d < best {
			best = d
		}
	}
	return best
}

func gitDiffChangedLines(root, baseRef string, files []string) (map[string]map[int]bool, error) {
	if baseRef == "" {
		baseRef = "HEAD"
	}
	out := make(map[string]map[int]bool, len(files))
	if len(files) == 0 {
		return out, nil
	}
	args := append([]string{"diff", "--unified=0", "--no-color", baseRef, "--"}, files...)
	if diffOut, err := gitOut(root, args...); err == nil && diffOut != "" {
		for k, v := range affectedtests.ParseUnifiedDiffLines([]byte(diffOut)) {
			out[k] = v
		}
	}
	var missing []string
	for _, rel := range files {
		if len(out[rel]) == 0 {
			missing = append(missing, rel)
		}
	}
	if len(missing) > 0 {
		lsArgs := append([]string{"ls-files", "--others", "--exclude-standard", "--"}, missing...)
		if lsOut, err := gitOut(root, lsArgs...); err == nil {
			for _, ln := range strings.Split(lsOut, "\n") {
				rel := strings.TrimSpace(strings.ReplaceAll(ln, "\\", "/"))
				if rel == "" {
					continue
				}
				if data, rerr := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel))); rerr == nil {
					lines := make(map[int]bool)
					total := bytes.Count(data, []byte("\n")) + 1
					for i := 1; i <= total; i++ {
						lines[i] = true
					}
					out[rel] = lines
				}
			}
		}
	}
	return out, nil
}

func readPackageGoFiles(root, pkgDir string) ([]affectedtests.SourceFile, error) {
	absDir := filepath.Join(root, filepath.FromSlash(pkgDir))
	entries, err := os.ReadDir(absDir)
	if err != nil {
		return nil, fmt.Errorf("read package dir: %w", err)
	}
	var out []affectedtests.SourceFile
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
			continue
		}
		rel := e.Name()
		if pkgDir != "." && pkgDir != "" {
			rel = pkgDir + "/" + e.Name()
		}
		data, rerr := os.ReadFile(filepath.Join(absDir, e.Name()))
		if rerr != nil {
			return nil, fmt.Errorf("read %s: %w", rel, rerr)
		}
		out = append(out, affectedtests.SourceFile{RelPath: rel, Src: data})
	}
	return out, nil
}

// affectedInitialVerdict classifies the raw go test outcome before any flaky-rerun or blame
// exoneration: a run error, a non-zero exit, or an over-budget green.
func affectedInitialVerdict(code int, runErr error, elapsed, budget time.Duration) (verdict, reason string) {
	verdict = "OK"
	if runErr != nil {
		verdict = "TEST_RUN_ERROR"
		reason = runErr.Error()
	} else if code != 0 {
		verdict = "TEST_FAILED"
		reason = fmt.Sprintf("go test exited %d", code)
	} else if budget > 0 && elapsed > budget {
		verdict = "GATE_LATENCY_REGRESSION"
		reason = fmt.Sprintf("elapsed %s exceeded budget %s", roundDuration(elapsed), budget)
	}
	return verdict, reason
}

// attributeAffectedFailures gathers the two evidence rungs the pure Attribute fold
// consumes (#2138): the caller-supplied set of still-failing packages (parsed from the
// teed test output, and already reduced by any --rerun-fail flaky exoneration), the
// affected-set closure of the caller's declared --mine files, and the clean-baseline
// rerun via the affectedBaselineRed seam. Every degradation fails CLOSED and is
// narrated: an unavailable baseline exonerates nothing, and a --mine file that is not
// among the changed files (a typo'd path would otherwise shrink the closure and
// exonerate everything as peer-wip) voids the closure rung entirely.
func attributeAffectedFailures(stderr io.Writer, root, baselineRef string, flags, failing, mineFiles, changedFiles []string, fileToPkg map[string]string, edges map[string][]string) []affectedtests.Blame {
	var mineClosure map[string]bool
	if len(mineFiles) > 0 {
		changed := make(map[string]bool, len(changedFiles))
		for _, f := range changedFiles {
			changed[f] = true
		}
		mine := make([]string, len(mineFiles))
		valid := true
		for i, f := range mineFiles {
			mine[i] = repoSlash(f)
			if !changed[mine[i]] {
				fmt.Fprintf(stderr, "fak affected: --mine %s is not among the changed files; the closure rung is voided (fail-closed — a mistyped declaration must not exonerate)\n", mine[i])
				valid = false
			}
		}
		if valid {
			mineClosure = map[string]bool{}
			for _, p := range affectedtests.Select(edges, affectedtests.ChangedPackages(fileToPkg, mine)) {
				mineClosure[p] = true
			}
		}
	}
	baselineRed, baselineSeen, err := affectedBaselineRed(root, baselineRef, flags, failing)
	if err != nil {
		fmt.Fprintf(stderr, "fak affected: baseline rerun at %s unavailable (%v); no baseline exoneration — fail-closed\n", baselineRef, err)
		baselineRed, baselineSeen = nil, nil
	}
	return affectedtests.Attribute(failing, mineClosure, baselineRed, baselineSeen, baselineRef)
}

// runAffectedBaselineRed answers "was this package ALREADY red before any working-tree
// change?" by testing pkgs at a CLEAN checkout of ref in a throwaway DETACHED worktree
// (no branch is created, nothing is committed, the worktree is removed before
// returning — the trunk stays untouched). The rerun invokes `go test` directly rather
// than through the test.ps1/WSL routing: that routing mirrors the MAIN working tree, so
// it would re-test the very tree the baseline must exclude.
// The original test flags must survive: a failure outside the selected tests or build
// configuration is not evidence that the candidate's selected failure pre-existed.
//
// It returns (red, seen): the packages whose baseline verdict was FAIL, and every
// package that produced a verdict at all (FAIL or ok) — the coverage evidence that
// keeps a mine row's sentence honest for a package that does not exist at the base
// ref. FAIL-CLOSED on every degraded outcome: a go binary that cannot run, output
// carrying a harness-execution-failure marker (a blocked/unexecutable test binary
// prints FAIL lines indistinguishable from real reds — they must not exonerate), or a
// run that produced NO verdict at all (a module-load abort) each return an error, and
// the caller exonerates nothing. A plain non-zero test exit is the signal being
// measured, not an error.
func runAffectedBaselineRed(root, ref string, flags, pkgs []string) (red, seen map[string]bool, err error) {
	tmp, err := os.MkdirTemp("", "fak-affected-baseline-")
	if err != nil {
		return nil, nil, fmt.Errorf("temp dir: %w", err)
	}
	wt := filepath.Join(tmp, "wt")
	if _, err := gitOut(root, "worktree", "add", "--detach", wt, ref); err != nil {
		os.RemoveAll(tmp)
		return nil, nil, fmt.Errorf("worktree add %s: %w", ref, err)
	}
	defer func() {
		if _, rerr := gitOut(root, "worktree", "remove", "--force", wt); rerr != nil {
			// A locked test binary can hold the dir on Windows. Drop only this
			// baseline's registration: a repository-wide prune also deletes every
			// registration git cannot stat, including lanes created from the other OS.
			if outcome, cerr := worktreeprune.CleanupOwn(root, wt); cerr != nil {
				fmt.Fprintf(os.Stderr, "fak affected: baseline worktree %s left registered (%s): %v\n", wt, outcome, cerr)
			}
		}
		os.RemoveAll(tmp)
	}()

	args := append([]string{"test"}, flags...)
	args = append(args, pkgs...)
	cmd := exec.Command("go", args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Dir = wt
	cmd.Env = goenv.Environ(nil)
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	if err := cmd.Run(); err != nil {
		if _, ok := err.(*exec.ExitError); !ok {
			return nil, nil, fmt.Errorf("baseline go test: %w", err)
		}
	}
	if marker := baselineHarnessFailure(out.String()); marker != "" {
		return nil, nil, fmt.Errorf("baseline go test could not execute test binaries (%q in output) — its FAIL lines are harness failures, not evidence", marker)
	}
	red = map[string]bool{}
	seen = map[string]bool{}
	for _, p := range affectedtests.FailedPackages(out.String()) {
		red[p] = true
		seen[p] = true
	}
	for _, p := range affectedtests.PassedPackages(out.String()) {
		seen[p] = true
	}
	if len(seen) == 0 {
		return nil, nil, fmt.Errorf("baseline go test produced no package verdicts (module-load failure?)")
	}
	return red, seen, nil
}

// baselineHarnessFailure scans baseline go-test output for the markers of a test BINARY
// that could not run at all (OS exec policy, wrong arch, missing loader). go test still
// prints a package-level FAIL for these, so without this guard a broken harness would
// masquerade as "everything was already red" and wrongly exonerate. Returns the matched
// marker, or "" when none is present.
func baselineHarnessFailure(output string) string {
	low := strings.ToLower(output)
	for _, marker := range []string{
		"could not execute",
		"fork/exec",
		"exec format error",
		"permission denied",
		"access is denied",
		"blocked by group policy",
		"operation not permitted",
	} {
		if strings.Contains(low, marker) {
			return marker
		}
	}
	return ""
}

// rerunAffectedFlaky reruns the failing packages (affectedRerunFailed seam) up to
// `attempts` times and folds the outcome into the FLAKY set and the set still failing,
// narrating each. A rerun that is unavailable or harness-broken exonerates nothing
// (fail-closed): ClassifyReruns leaves every package it never saw pass in stillFailing.
func rerunAffectedFlaky(stderr io.Writer, root string, flags, failing []string, attempts int) (flaky, stillFailing []string) {
	fmt.Fprintf(stderr, "fak affected: rerunning %d failing package(s) up to %d× to detect flakiness\n", len(failing), attempts)
	passed, err := affectedRerunFailed(root, flags, failing, attempts)
	if err != nil {
		fmt.Fprintf(stderr, "fak affected: rerun unavailable (%v); no flaky classification — fail-closed\n", err)
	}
	flaky, stillFailing = affectedtests.ClassifyReruns(failing, passed)
	for _, p := range flaky {
		fmt.Fprintf(stderr, "fak affected flaky: %s — %s: failed then passed on a same-tree rerun (non-deterministic, not your diff); make ci stays the oracle\n", p, affectedtests.FlakyPassedOnRetry)
	}
	return flaky, stillFailing
}

// runAffectedRerunFailed reruns the initially-failing packages up to `attempts` times on
// the CURRENT working tree (the same tree the red came from — NOT a clean baseline; the
// question is whether the SAME code is non-deterministic) and returns the set that
// produced a passing `ok` verdict on some rerun. Each round runs only the packages still
// failing, forcing a real re-execution with -count=1 (bypassing the test cache) and
// carrying the same host routing + go-test flags as the original run so the rerun tests
// exactly what failed. FAIL-CLOSED: a round whose output carries a harness-execution
// marker (a blocked/unrunnable binary prints FAIL lines indistinguishable from real reds)
// contributes no exoneration and stops the reruns, and a package is called passed only on
// positive `ok` evidence — never the mere absence of a repeated FAIL.
func runAffectedRerunFailed(root string, flags, pkgs []string, attempts int) (map[string]bool, error) {
	passed := map[string]bool{}
	remaining := append([]string(nil), pkgs...)
	for i := 0; i < attempts && len(remaining) > 0; i++ {
		args := append([]string{"test"}, flags...)
		args = append(args, "-count=1")
		args = append(args, remaining...)
		name, cmdArgs := affectedTestCommand(runtime.GOOS, args)
		cmd := exec.Command(name, cmdArgs...)
		windowgate.ConfigureBackgroundCommand(cmd)
		cmd.Dir = root
		cmd.Env = goenv.Environ(nil)
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		if err := cmd.Run(); err != nil {
			if _, ok := err.(*exec.ExitError); !ok {
				return passed, fmt.Errorf("rerun go test: %w", err)
			}
		}
		if marker := baselineHarnessFailure(out.String()); marker != "" {
			return passed, fmt.Errorf("rerun go test could not execute test binaries (%q) — its FAIL lines are harness failures, not flakiness evidence", marker)
		}
		stillFailed := map[string]bool{}
		for _, p := range affectedtests.FailedPackages(out.String()) {
			stillFailed[p] = true
		}
		okd := map[string]bool{}
		for _, p := range affectedtests.PassedPackages(out.String()) {
			okd[p] = true
		}
		var next []string
		for _, p := range remaining {
			if okd[p] && !stillFailed[p] {
				passed[p] = true // positive green evidence this round -> flaky
				continue
			}
			next = append(next, p) // still red, or produced no verdict — keep trying
		}
		remaining = next
	}
	return passed, nil
}

func runAffectedGoTest(root string, args []string, stdout, stderr io.Writer) (int, error) {
	name, cmdArgs := affectedTestCommand(runtime.GOOS, args)
	cmd := exec.Command(name, cmdArgs...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Dir = root
	cmd.Env = goenv.Environ(nil)
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	if err := cmd.Run(); err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			return ee.ExitCode(), nil
		}
		return 1, err
	}
	return 0, nil
}

// affectedTestCommand resolves how to run `go <args>` (args[0] == "test") on the host:
// directly on non-Windows, or routed through the repo-root test.ps1 -> WSL on Windows,
// where native `go test` is OS-policy-blocked (the SAME host knowledge `fak test`
// encodes). Without this, the fast inner-loop gate execs a `go test` that the OS blocks
// on the primary dev platform, so it never ran where agents actually edit. test.ps1
// forwards its args verbatim to `go test` inside WSL, so the leading "test" verb is
// dropped (test.ps1 re-adds it). Pure so the routing is unit-testable.
func affectedTestCommand(goos string, args []string) (name string, cmdArgs []string) {
	if goos == "windows" {
		goArgs := args
		if len(goArgs) > 0 && goArgs[0] == "test" {
			goArgs = goArgs[1:]
		}
		return "powershell", append([]string{"-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "test.ps1"}, goArgs...)
	}
	return "go", args
}

func newAffectedRunReport(base string, changedFiles, changedPkgs, selected []string, total int, command []string, budget, elapsed time.Duration, verdict, reason string) affectedRunReport {
	rep := affectedRunReport{
		Schema:           "fak.verify_loop.v1",
		Mode:             "incremental",
		Base:             base,
		ChangedFiles:     append([]string(nil), changedFiles...),
		ChangedPackages:  append([]string(nil), changedPkgs...),
		SelectedPackages: append([]string(nil), selected...),
		TotalPackages:    total,
		Command:          append([]string(nil), command...),
		ElapsedMS:        elapsed.Milliseconds(),
		Verdict:          verdict,
		Reason:           reason,
	}
	if budget > 0 {
		rep.BudgetMS = budget.Milliseconds()
	}
	return rep
}

func writeAffectedRunReport(path string, rep affectedRunReport) error {
	return writeIndentedJSONFile(path, rep)
}

func roundDuration(d time.Duration) time.Duration {
	if d < time.Millisecond {
		return d
	}
	return d.Round(time.Millisecond)
}

func repoSlash(path string) string {
	return strings.ReplaceAll(filepath.ToSlash(path), "\\", "/")
}

func baseNote(base string) string {
	if base == "" {
		return " (working tree vs HEAD)"
	}
	return " (since " + base + ")"
}

// gitChangedFiles returns the repo-relative, slash-separated paths changed relative to
// the base. With base == "" it is the working tree vs HEAD (staged + unstaged tracked
// changes) plus untracked files; with a base ref it is everything in the working tree
// that differs from that ref. Git already emits forward-slash paths on every platform,
// so the result keys directly into the go-list file index.
func gitChangedFiles(root, base string) ([]string, error) {
	set := map[string]bool{}
	add := func(out string) {
		for _, line := range strings.Split(out, "\n") {
			line = strings.TrimSpace(line)
			if line != "" {
				set[filepath.ToSlash(line)] = true
			}
		}
	}

	ref := base
	if ref == "" {
		ref = "HEAD"
	}
	// `git diff --name-only <ref>` compares <ref> to the WORKING TREE, so it covers both
	// committed and uncommitted differences from the ref -- "everything I'd be
	// introducing", which is what the affected set should cover.
	diff, err := gitOut(root, "diff", "--name-only", ref)
	if err != nil {
		return nil, err
	}
	add(diff)
	// Untracked-but-not-ignored files (a brand-new package the diff misses). New
	// relative to ANY ref, so include them whether diffing HEAD or an explicit base.
	others, err := gitOut(root, "ls-files", "--others", "--exclude-standard")
	if err != nil {
		return nil, err
	}
	add(others)

	out := make([]string, 0, len(set))
	for f := range set {
		out = append(out, f)
	}
	sort.Strings(out)
	return out, nil
}

// parseGitNULPaths preserves Git's repository-relative path bytes, including whitespace
// and literal backslashes. Git already uses slash separators; no normalization is needed.
func parseGitNULPaths(out string) ([]string, error) {
	if out == "" {
		return nil, nil
	}
	if !strings.HasSuffix(out, "\x00") {
		return nil, fmt.Errorf("git path output is not NUL-terminated")
	}
	paths := strings.Split(strings.TrimSuffix(out, "\x00"), "\x00")
	for _, path := range paths {
		if path == "" {
			return nil, fmt.Errorf("git path output contains an empty path")
		}
	}
	return paths, nil
}

func gitOut(root string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", append([]string{"-C", root}, args...)...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.WaitDelay = 5 * time.Second
	cmd.Cancel = func() error {
		if cmd.Process != nil && cmd.Process.Pid > 0 {
			procguard.KillPID(cmd.Process.Pid)
		}
		return nil
	}
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = io.Discard
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("git %s: %w", strings.Join(args, " "), err)
	}
	return buf.String(), nil
}

// goPkg is the subset of `go list -json` fields the selector needs. The file-list
// fields (relative base names within Dir) are what map a changed FILE to its package;
// the import lists build the dependency edges.
type goPkg struct {
	ImportPath string
	Name       string
	Dir        string
	Module     *struct{ Path, Dir string }

	GoFiles           []string
	CgoFiles          []string
	CFiles            []string
	CXXFiles          []string
	MFiles            []string
	HFiles            []string
	FFiles            []string
	SFiles            []string
	SwigFiles         []string
	SwigCXXFiles      []string
	SysoFiles         []string
	TestGoFiles       []string
	XTestGoFiles      []string
	EmbedFiles        []string
	TestEmbedFiles    []string
	XTestEmbedFiles   []string
	IgnoredGoFiles    []string // files excluded by build constraints -- still belong to the package
	IgnoredOtherFiles []string

	Imports      []string
	TestImports  []string
	XTestImports []string
}

// goListGraph runs `go list -e -json ./...` and folds it into (fileToPkg, edges, total):
//   - fileToPkg maps each package's repo-relative slash SOURCE/EMBED file to its import path.
//   - edges maps each import path to the intra-module packages it imports, INCLUDING
//     test imports (so a package whose _test.go imports the changed one is selected).
//   - total is the package count (for the "N/M selected" saving line).
//
// `-e` tolerates a package that does not compile (a peer's mid-edit tree) so the gate
// still selects sensibly instead of erroring out.
func goListGraph(root string) (fileToPkg map[string]string, edges map[string][]string, total int, err error) {
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "go", "list", "-e", "-json", "./...")
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Dir = root
	cmd.WaitDelay = 5 * time.Second
	cmd.Cancel = func() error {
		if cmd.Process != nil && cmd.Process.Pid > 0 {
			procguard.KillPID(cmd.Process.Pid)
		}
		return nil
	}
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = io.Discard
	// A non-zero exit with `-e` still emits valid JSON for the packages it could load;
	// only treat it as fatal if we parsed nothing.
	runErr := cmd.Run()

	fileToPkg, edges, total, err = parseGoList(&out)
	if err != nil {
		return nil, nil, 0, err
	}
	if total == 0 {
		if runErr != nil {
			return nil, nil, 0, fmt.Errorf("go list produced no packages: %w", runErr)
		}
		return nil, nil, 0, fmt.Errorf("go list produced no packages")
	}
	return fileToPkg, edges, total, nil
}

// parseGoList folds a `go list -json` object stream into (fileToPkg, edges, total). It is
// the pure half of goListGraph (no exec), so the fold is unit-testable against a fixture
// stream. The first package carrying a Module fixes the module path/dir used to make
// file paths repo-relative and to keep only intra-module import edges. Every category of
// a package's files (incl. build-constrained ones) is indexed so a change to any of them
// selects the package; a file that belongs to no package (a doc, a top-level Makefile) is
// simply absent from the index and selects nothing.
func parseGoList(r io.Reader) (fileToPkg map[string]string, edges map[string][]string, total int, err error) {
	fileToPkg = map[string]string{}
	edges = map[string][]string{}
	var modPath, modDir string

	dec := json.NewDecoder(r)
	for {
		var p goPkg
		if decErr := dec.Decode(&p); decErr != nil {
			if decErr == io.EOF {
				break
			}
			return nil, nil, 0, fmt.Errorf("parsing go list json: %w", decErr)
		}
		if p.Module != nil && modPath == "" {
			modPath, modDir = p.Module.Path, p.Module.Dir
		}
		total++
		if p.Dir != "" && modDir != "" {
			if rel, relErr := filepath.Rel(modDir, p.Dir); relErr == nil {
				relSlash := filepath.ToSlash(rel)
				for _, group := range [][]string{
					p.GoFiles, p.CgoFiles, p.CFiles, p.CXXFiles, p.MFiles, p.HFiles,
					p.FFiles, p.SFiles, p.SwigFiles, p.SwigCXXFiles, p.SysoFiles,
					p.TestGoFiles, p.XTestGoFiles,
					p.EmbedFiles, p.TestEmbedFiles, p.XTestEmbedFiles,
					p.IgnoredGoFiles, p.IgnoredOtherFiles,
				} {
					for _, f := range group {
						key := f
						if relSlash != "." {
							key = relSlash + "/" + f
						}
						fileToPkg[key] = p.ImportPath
					}
				}
			}
		}
		var deps []string
		for _, group := range [][]string{p.Imports, p.TestImports, p.XTestImports} {
			for _, imp := range group {
				if modPath != "" && strings.HasPrefix(imp, modPath) {
					deps = append(deps, imp)
				}
			}
		}
		if len(deps) > 0 {
			edges[p.ImportPath] = deps
		}
	}
	return fileToPkg, edges, total, nil
}
