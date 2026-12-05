package main

// `cifastshard local` runs the same package set, shard and bucket split, and
// `go test` argv that the ci-fast workflow runs, on this machine. It reads every
// CI_FAST_* value and the GOFLAGS/GOMAXPROCS/GOTOOLCHAIN env from
// .github/workflows/ci-fast.yml at runtime, so it cannot drift from the workflow,
// and it refuses to run when a tool the workflow's test steps need is missing:
// the workflow's provenance tests skip silently without jq, so a local run
// without it is a false green (see .agents/skills/ci-repair/SKILL.md).

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	ciFastWorkflowPath = ".github/workflows/ci-fast.yml"
	ciFastWeightsPath  = ".github/ci-fast-package-weights.json"
)

// ciFastTestRun matches the workflow's shard/bucket go test step, so the
// -timeout value is read from the yaml rather than copied into this file.
var ciFastTestRun = regexp.MustCompile(`go test (-timeout=\S+) -skip "\$CI_FAST_ADVISORY_TESTS"`)

// requiredCIFastKeys are the workflow env keys the local runner cannot run without.
var requiredCIFastKeys = []string{
	"CI_FAST_ADVISORY_TESTS", "CI_FAST_SPLIT_PACKAGES", "CI_FAST_SHARDS", "CI_FAST_BUCKETS",
	"GOFLAGS", "GOMAXPROCS", "GOTOOLCHAIN",
}

var envKeyLine = regexp.MustCompile(`^  ([A-Z][A-Z0-9_]*):\s*(.*?)\s*$`)

// parseWorkflowEnv returns the entries of the workflow's top-level env: block.
// It reads only two-space-indented KEY: value lines and stops at the next
// column-zero key, which is the shape ci-fast.yml uses.
func parseWorkflowEnv(text string) (map[string]string, error) {
	env := map[string]string{}
	found := false
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimRight(line, "\r")
		if !found {
			if line == "env:" {
				found = true
			}
			continue
		}
		if strings.TrimSpace(line) == "" {
			continue
		}
		if !strings.HasPrefix(line, " ") {
			break
		}
		m := envKeyLine.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		env[m[1]] = unquoteYAMLScalar(m[2])
	}
	if !found {
		return nil, errors.New("workflow has no top-level env: block")
	}
	return env, nil
}

func unquoteYAMLScalar(v string) string {
	if len(v) >= 2 && (v[0] == '"' && v[len(v)-1] == '"' || v[0] == '\'' && v[len(v)-1] == '\'') {
		return v[1 : len(v)-1]
	}
	if i := strings.Index(v, " #"); i >= 0 {
		v = strings.TrimSpace(v[:i])
	}
	return v
}

// localConfig is the workflow's env, typed for the local runner.
type localConfig struct {
	Env         map[string]string
	Advisory    string
	Splits      []string
	Shards      int
	Buckets     int
	TestTimeout string // the -timeout=... argument of the workflow's go test step
}

func loadLocalConfig(repo string) (localConfig, error) {
	var c localConfig
	data, err := os.ReadFile(filepath.Join(repo, filepath.FromSlash(ciFastWorkflowPath)))
	if err != nil {
		return c, err
	}
	env, err := parseWorkflowEnv(string(data))
	if err != nil {
		return c, fmt.Errorf("%s: %w", ciFastWorkflowPath, err)
	}
	for _, k := range requiredCIFastKeys {
		if _, ok := env[k]; !ok {
			return c, fmt.Errorf("%s: env key %s is missing", ciFastWorkflowPath, k)
		}
	}
	c.Env = env
	c.Advisory = env["CI_FAST_ADVISORY_TESTS"]
	c.Splits = strings.Fields(env["CI_FAST_SPLIT_PACKAGES"])
	if c.Shards, err = strconv.Atoi(env["CI_FAST_SHARDS"]); err != nil || c.Shards < 1 {
		return c, fmt.Errorf("%s: CI_FAST_SHARDS=%q is not a positive integer", ciFastWorkflowPath, env["CI_FAST_SHARDS"])
	}
	if c.Buckets, err = strconv.Atoi(env["CI_FAST_BUCKETS"]); err != nil || c.Buckets < 1 {
		return c, fmt.Errorf("%s: CI_FAST_BUCKETS=%q is not a positive integer", ciFastWorkflowPath, env["CI_FAST_BUCKETS"])
	}
	m := ciFastTestRun.FindStringSubmatch(string(data))
	if m == nil {
		return c, fmt.Errorf("%s: no `go test -timeout=... -skip \"$CI_FAST_ADVISORY_TESTS\"` step found", ciFastWorkflowPath)
	}
	c.TestTimeout = m[1]
	return c, nil
}

// toolEnv is every side effect the preflight touches, so it can be tested.
type toolEnv struct {
	goos        string
	getenv      func(string) string
	lookPath    func(string) (string, error)
	glob        func(string) ([]string, error)
	prependPath func(dir string)
	pyImports   func() error
}

func realToolEnv() toolEnv {
	return toolEnv{
		goos:     runtime.GOOS,
		getenv:   os.Getenv,
		lookPath: exec.LookPath,
		glob:     filepath.Glob,
		prependPath: func(dir string) {
			os.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
		},
		pyImports: pythonWorkflowModules,
	}
}

func pythonWorkflowModules() error {
	cmd := exec.Command("python", "-c", "import yaml, openapi_spec_validator")
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("%v: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

// toolCheck is one required tool's preflight verdict.
type toolCheck struct {
	Name   string
	OK     bool
	Detail string
	Hint   string
}

// checkLocalTools resolves every tool the workflow's build and test steps use.
// jq is special on Windows: a WinGet install is not on PATH by default, so the
// winget package dir is searched and, if found, prepended to PATH for children.
func checkLocalTools(t toolEnv) []toolCheck {
	var checks []toolCheck
	for _, name := range []string{"git", "bash"} {
		if p, err := t.lookPath(name); err == nil {
			checks = append(checks, toolCheck{Name: name, OK: true, Detail: p})
		} else {
			checks = append(checks, toolCheck{Name: name, Detail: err.Error(), Hint: installHint(name)})
		}
	}
	checks = append(checks, resolveJQ(t))
	if _, err := t.lookPath("python"); err != nil {
		checks = append(checks, toolCheck{Name: "python", Detail: err.Error(), Hint: installHint("python")})
	} else if err := t.pyImports(); err != nil {
		checks = append(checks, toolCheck{Name: "python modules yaml, openapi_spec_validator", Detail: err.Error(), Hint: installHint("pyyaml")})
	} else {
		checks = append(checks, toolCheck{Name: "python modules yaml, openapi_spec_validator", OK: true, Detail: "importable"})
	}
	return checks
}

func resolveJQ(t toolEnv) toolCheck {
	if p, err := t.lookPath("jq"); err == nil {
		return toolCheck{Name: "jq", OK: true, Detail: p}
	}
	if t.goos == "windows" {
		if local := t.getenv("LOCALAPPDATA"); local != "" {
			matches, _ := t.glob(filepath.Join(local, "Microsoft", "WinGet", "Packages", "jqlang.jq_*", "jq.exe"))
			if len(matches) > 0 {
				t.prependPath(filepath.Dir(matches[0]))
				return toolCheck{Name: "jq", OK: true, Detail: matches[0] + " (not on PATH; winget package dir prepended to PATH for child processes)"}
			}
		}
	}
	return toolCheck{Name: "jq", Detail: "not on PATH and no winget install found", Hint: installHint("jq")}
}

func installHint(tool string) string {
	switch tool {
	case "git":
		return "install Git for Windows (https://git-scm.com) or your package manager's git"
	case "bash":
		return "bash ships with Git for Windows; put its bin dir on PATH"
	case "jq":
		return "winget install jqlang.jq (open a new shell afterwards)"
	case "python":
		return "winget install Python.Python.3.12, then re-run"
	case "pyyaml":
		return "python -m pip install PyYAML==6.0.2 openapi-spec-validator==0.7.2"
	}
	return "install " + tool
}

// runLocalPreflight prints every verdict and reports whether all tools resolved.
func runLocalPreflight(t toolEnv, out io.Writer) (missing []toolCheck) {
	for _, c := range checkLocalTools(t) {
		if c.OK {
			fmt.Fprintf(out, "tool %-45s ok   %s\n", c.Name, c.Detail)
			continue
		}
		fmt.Fprintf(out, "tool %-45s MISSING  %s\n     install: %s\n", c.Name, c.Detail, c.Hint)
		missing = append(missing, c)
	}
	return missing
}

// localUnit is one matrix job: a shard (packages) or a split package's bucket.
type localUnit struct {
	Kind     string   // "shard" or "bucket"
	Index    int      // 1-based shard or bucket number
	Total    int      // shard or bucket count
	Split    string   // split spec, buckets only
	Packages []string // shard packages
	Pkg      string   // bucket package import path
	Tests    []string // bucket test names
	Argv     []string // go test argv; nil when the unit is skipped
	Note     string   // why a unit is empty or skipped
}

func (u localUnit) Label() string {
	if u.Kind == "bucket" {
		return fmt.Sprintf("%s bucket %d/%d", u.Split, u.Index, u.Total)
	}
	return fmt.Sprintf("shard %d/%d", u.Index, u.Total)
}

// ciFastResolver is the go-tool surface the planner needs; tests fake it.
type ciFastResolver interface {
	ListPackages(specs []string) ([]string, error)
	TestNames(pkg string) ([]string, error)
}

type goToolResolver struct{ repo string }

func (g goToolResolver) run(args ...string) ([]string, error) {
	cmd := exec.Command("go", args...)
	windowgate.ConfigureBackgroundCommand(cmd)
	cmd.Dir = g.repo
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("go %s: %w (%s)", strings.Join(args, " "), err, strings.TrimSpace(stderr.String()))
	}
	var lines []string
	for _, l := range strings.Split(string(out), "\n") {
		if l = strings.TrimSpace(l); l != "" {
			lines = append(lines, l)
		}
	}
	return lines, nil
}

func (g goToolResolver) ListPackages(specs []string) ([]string, error) {
	return g.run(append([]string{"list"}, specs...)...)
}

func (g goToolResolver) TestNames(pkg string) ([]string, error) {
	return g.run("test", "-list", ".*", pkg)
}

// localPlanInput is everything composition needs; no process is spawned here.
type localPlanInput struct {
	Scoped     []string
	Mode       string
	Cfg        localConfig
	Weights    Weights
	Res        ciFastResolver
	ShardSel   int // 1-based, 0 = all
	BucketSel  int // 1-based, 0 = all
	IncShards  bool
	IncBuckets bool
}

// strictTestName is the workflow's grep for bucketable names (no Benchmark: those
// run only under -bench). awkSelectable is the workflow's awk guard, which also
// admits Benchmark; a line that starts with a test prefix and fails it is refused.
var strictTestName = regexp.MustCompile(`^(Test|Example|Fuzz)[A-Za-z0-9_]*$`)
var awkSelectable = regexp.MustCompile(`^(Test|Benchmark|Example|Fuzz)[A-Za-z0-9_]*$`)
var anyTestPrefix = regexp.MustCompile(`^(Test|Benchmark|Example|Fuzz)`)

// composeLocalUnits mirrors ci-fast's "go test ./..." step: the shard split of the
// scoped packages minus the split packages, and each split package's disjoint
// -run buckets. The argv is the one the workflow builds.
func composeLocalUnits(in localPlanInput) ([]localUnit, error) {
	all := append([]string(nil), in.Scoped...)
	sort.Strings(all)
	configured, err := in.Res.ListPackages(in.Cfg.Splits)
	if err != nil {
		return nil, fmt.Errorf("cannot list split packages %v: %w", in.Cfg.Splits, err)
	}
	configuredSet := map[string]bool{}
	for _, p := range configured {
		configuredSet[p] = true
	}
	splitFile := map[string]bool{}
	for _, p := range all {
		if configuredSet[p] {
			splitFile[p] = true
		}
	}
	var units []localUnit
	if in.IncShards {
		var pkgs []string
		for _, p := range all {
			if !splitFile[p] {
				pkgs = append(pkgs, p)
			}
		}
		parts := Partition(pkgs, in.Weights, in.Cfg.Shards)
		for i := 1; i <= in.Cfg.Shards; i++ {
			if in.ShardSel != 0 && in.ShardSel != i {
				continue
			}
			u := localUnit{Kind: "shard", Index: i, Total: in.Cfg.Shards, Packages: parts[i-1]}
			if len(u.Packages) == 0 {
				if in.Mode != "scoped" {
					return nil, fmt.Errorf("%s selected no packages from go list ./...", u.Label())
				}
				u.Note = "skipped (0 scoped packages)"
			} else {
				u.Argv = append([]string{"go", "test", in.Cfg.TestTimeout, "-skip", in.Cfg.Advisory}, u.Packages...)
			}
			units = append(units, u)
		}
	}
	if in.IncBuckets {
		for _, spec := range in.Cfg.Splits {
			pkgs, err := in.Res.ListPackages([]string{spec})
			if err != nil || len(pkgs) != 1 {
				return nil, fmt.Errorf("cannot list split package %s: %v", spec, err)
			}
			pkg := pkgs[0]
			for j := 1; j <= in.Cfg.Buckets; j++ {
				if in.BucketSel != 0 && in.BucketSel != j {
					continue
				}
				u := localUnit{Kind: "bucket", Index: j, Total: in.Cfg.Buckets, Split: spec, Pkg: pkg}
				if !splitFile[pkg] {
					if in.Mode != "scoped" {
						return nil, fmt.Errorf("%s: %s missing from full package universe", u.Label(), pkg)
					}
					u.Note = "skipped (outside scoped closure)"
					units = append(units, u)
					continue
				}
				names, err := in.Res.TestNames(pkg)
				if err != nil {
					return nil, fmt.Errorf("%s: cannot list the tests of %s: %w", u.Label(), pkg, err)
				}
				tests, err := selectableTests(names)
				if err != nil {
					return nil, fmt.Errorf("%s: %w", u.Label(), err)
				}
				if len(tests) == 0 {
					return nil, fmt.Errorf("%s: zero test names match the test pattern in go test -list", u.Label())
				}
				u.Tests = Buckets(tests, in.Cfg.Buckets)[j-1]
				if len(u.Tests) == 0 {
					if in.Mode == "scoped" {
						u.Note = "skipped (empty scoped bucket)"
						units = append(units, u)
						continue
					}
					return nil, fmt.Errorf("%s selected no tests from go test -list", u.Label())
				}
				run := "^(" + strings.Join(u.Tests, "|") + ")$"
				if len(run) > 120000 {
					return nil, fmt.Errorf("%s -run pattern is %d bytes; raise the bucket count for %s", u.Label(), len(run), pkg)
				}
				u.Argv = []string{"go", "test", in.Cfg.TestTimeout, "-skip", in.Cfg.Advisory, "-run", run, pkg}
				units = append(units, u)
			}
		}
	}
	return units, nil
}

// selectableTests applies the workflow's two filters: a name that starts with a
// test prefix but does not match the strict pattern is an error (it would vanish
// from both buckets and the evidence universe); otherwise keep the strict matches.
func selectableTests(listed []string) ([]string, error) {
	var names []string
	for _, line := range listed {
		if anyTestPrefix.MatchString(line) && !awkSelectable.MatchString(line) {
			return nil, fmt.Errorf("unselectable test name: %s", line)
		}
		if strictTestName.MatchString(line) {
			names = append(names, line)
		}
	}
	sort.Strings(names)
	var uniq []string
	for i, n := range names {
		if i == 0 || n != names[i-1] {
			uniq = append(uniq, n)
		}
	}
	return uniq, nil
}

// localChangedPaths is the scope input: committed base..head changes, plus
// tracked uncommitted edits when head is the working HEAD (unless committedOnly).
func localChangedPaths(repo, base, head string, committedOnly bool) ([]string, bool, error) {
	changed, failClosed := gitChangedFiles(repo, base, head)
	if committedOnly || strings.TrimSpace(head) != "HEAD" {
		return changed, failClosed, nil
	}
	cmd := exec.Command("git", "-C", repo, "diff", "--name-only", "HEAD")
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return changed, true, nil
	}
	for _, line := range strings.Split(string(out), "\n") {
		if f := strings.TrimSpace(line); f != "" {
			changed = append(changed, filepath.ToSlash(f))
		}
	}
	return changed, failClosed, nil
}

func mergeBaseOriginMain(repo string) (string, error) {
	cmd := exec.Command("git", "-C", repo, "merge-base", "HEAD", "origin/main")
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("cannot compute -base (merge-base HEAD origin/main): %w; run git fetch origin or pass -base", err)
	}
	return strings.TrimSpace(string(out)), nil
}

// localOverrides are the env values the workflow sets for every test step.
func localEnv(cfg localConfig) []string {
	return append(os.Environ(),
		"GOFLAGS="+cfg.Env["GOFLAGS"],
		"GOMAXPROCS="+cfg.Env["GOMAXPROCS"],
		"GOTOOLCHAIN="+cfg.Env["GOTOOLCHAIN"],
		"FAK_REQUIRE_OPENAPI_VALIDATOR=1",
	)
}

var (
	failTestLine = regexp.MustCompile(`^\s*--- FAIL: (\S+)`)
	failPkgLine  = regexp.MustCompile(`^FAIL\s+(\S+)`)
)

// unitResult is one executed unit's verdict and the failures it printed.
type unitResult struct {
	Unit     localUnit
	Passed   bool
	Skipped  bool
	Err      string
	Failures []string
}

func summarizeFailures(log string) []string {
	var out []string
	seen := map[string]bool{}
	for _, line := range strings.Split(log, "\n") {
		var name string
		if m := failTestLine.FindStringSubmatch(line); m != nil {
			name = m[1]
		} else if m := failPkgLine.FindStringSubmatch(line); m != nil && m[1] != "" {
			name = m[1]
		}
		if name != "" && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	return out
}

func runLocalUnit(u localUnit, repo string, env []string, out io.Writer) unitResult {
	res := unitResult{Unit: u}
	if len(u.Argv) == 0 {
		res.Skipped = true
		fmt.Fprintf(out, "== %s: %s\n", u.Label(), u.Note)
		return res
	}
	fmt.Fprintf(out, "== %s: %s\n", u.Label(), shortPkgs(u))
	var buf bytes.Buffer
	cmd := exec.Command(u.Argv[0], u.Argv[1:]...)
	cmd.Dir = repo
	cmd.Env = env
	w := io.MultiWriter(out, &buf)
	cmd.Stdout = w
	cmd.Stderr = w
	if err := cmd.Run(); err != nil {
		res.Err = err.Error()
	} else {
		res.Passed = true
	}
	res.Failures = summarizeFailures(buf.String())
	if !res.Passed && len(res.Failures) == 0 && res.Err == "" {
		res.Err = "failed without a FAIL line"
	}
	return res
}

func shortPkgs(u localUnit) string {
	if u.Kind == "bucket" {
		return u.Pkg + " (bucket tests: " + strconv.Itoa(len(u.Tests)) + ")"
	}
	return strconv.Itoa(len(u.Packages)) + " packages"
}

func printUnitTable(units []localUnit, out io.Writer) {
	fmt.Fprintln(out, "PLAN (no tests run; go list / go test -list only)")
	for _, u := range units {
		if len(u.Argv) == 0 {
			fmt.Fprintf(out, "  %-28s %s\n", u.Label(), u.Note)
			continue
		}
		fmt.Fprintf(out, "  %-28s %s\n", u.Label(), shortPkgs(u))
		fmt.Fprintf(out, "    %s\n", strings.Join(u.Argv, " "))
	}
}

func runLocal(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("local", flag.ContinueOnError)
	fs.SetOutput(stderr)
	base := fs.String("base", "", "base commit (default: merge-base of HEAD and origin/main)")
	head := fs.String("head", "HEAD", "head commit")
	repoFlag := fs.String("repo", ".", "repository root")
	shard := fs.Int("shard", 0, "run only this 1-based shard (0 = all shards unless -bucket is set)")
	bucket := fs.Int("bucket", 0, "run only this 1-based bucket of each split package (0 = all buckets unless -shard is set)")
	full := fs.Bool("full", false, "ignore the change scope and use the full package set")
	plan := fs.Bool("plan", false, "print the shard/bucket table and exact commands; run no tests")
	keepGoing := fs.Bool("keep-going", false, "run every selected unit even after one is red")
	allowMissing := fs.Bool("allow-missing-tools", false, "run even when a required tool is missing (NOT ci-fast-equivalent)")
	committedOnly := fs.Bool("committed-only", false, "scope from committed changes only, ignoring uncommitted tracked edits")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	repo, err := filepath.Abs(*repoFlag)
	if err != nil {
		fmt.Fprintln(stderr, "cifastshard local:", err)
		return 2
	}

	t := realToolEnv()
	missing := runLocalPreflight(t, stdout)
	if len(missing) > 0 {
		if !*allowMissing && !*plan {
			fmt.Fprintf(stderr, "cifastshard local: %d required tool(s) missing; refusing to run (a missing jq makes provenance tests skip green). Install them or pass -allow-missing-tools.\n", len(missing))
			return 2
		}
		fmt.Fprintf(stdout, "WARNING: %d tool(s) missing; this run is NOT ci-fast-equivalent.\n", len(missing))
	}

	cfg, err := loadLocalConfig(repo)
	if err != nil {
		fmt.Fprintln(stderr, "cifastshard local:", err)
		return 2
	}
	if *shard < 0 || *shard > cfg.Shards || *bucket < 0 || *bucket > cfg.Buckets {
		fmt.Fprintf(stderr, "cifastshard local: -shard must be 0..%d and -bucket 0..%d (0 = all)\n", cfg.Shards, cfg.Buckets)
		return 2
	}
	b := *base
	if b == "" {
		if b, err = mergeBaseOriginMain(repo); err != nil {
			fmt.Fprintln(stderr, "cifastshard local:", err)
			return 2
		}
	}
	pkgs, err := loadGoPackages(nil, repo)
	if err != nil {
		fmt.Fprintln(stderr, "cifastshard local:", err)
		return 2
	}
	changed, failClosed, err := localChangedPaths(repo, b, *head, *committedOnly)
	if err != nil {
		fmt.Fprintln(stderr, "cifastshard local:", err)
		return 2
	}
	scoped, mode := ScopePackages(pkgs, repo, changed, failClosed || *full)
	fmt.Fprintf(stdout, "scope: %s (%d packages) base=%s head=%s changed=%d\n", mode, len(scoped), b, *head, len(changed))

	w, err := loadWeights(filepath.Join(repo, filepath.FromSlash(ciFastWeightsPath)))
	if err != nil {
		fmt.Fprintln(stderr, "cifastshard local:", err)
		return 2
	}
	units, err := composeLocalUnits(localPlanInput{
		Scoped: scoped, Mode: mode, Cfg: cfg, Weights: w, Res: goToolResolver{repo: repo},
		ShardSel: *shard, BucketSel: *bucket,
		IncShards: *bucket == 0 || *shard != 0, IncBuckets: *shard == 0 || *bucket != 0,
	})
	if err != nil {
		fmt.Fprintln(stderr, "cifastshard local:", err)
		return 1
	}
	if len(units) == 0 {
		fmt.Fprintln(stderr, "cifastshard local: the selection matched no shard or bucket; nothing to run")
		return 2
	}
	env := localEnv(cfg)
	if *plan {
		printUnitTable(units, stdout)
		return 0
	}

	var results []unitResult
	red := 0
	for _, u := range units {
		r := runLocalUnit(u, repo, env, stdout)
		results = append(results, r)
		if !r.Passed && !r.Skipped {
			red++
			if !*keepGoing {
				break
			}
		}
	}
	return printLocalSummary(results, *allowMissing && len(missing) > 0, stdout, red)
}

func printLocalSummary(results []unitResult, notEquivalent bool, out io.Writer, red int) int {
	fmt.Fprintln(out, "SUMMARY")
	for _, r := range results {
		switch {
		case r.Skipped:
			fmt.Fprintf(out, "  SKIP  %s (%s)\n", r.Unit.Label(), r.Unit.Note)
		case r.Passed:
			fmt.Fprintf(out, "  PASS  %s\n", r.Unit.Label())
		default:
			fmt.Fprintf(out, "  FAIL  %s: %s\n", r.Unit.Label(), r.Err)
			for _, f := range r.Failures {
				fmt.Fprintf(out, "        failing: %s\n", f)
			}
		}
	}
	if notEquivalent {
		fmt.Fprintln(out, "NOTE: -allow-missing-tools was set; this run is NOT ci-fast-equivalent.")
	}
	if red > 0 {
		fmt.Fprintf(out, "RESULT: RED (%d unit(s) failed)\n", red)
		return 1
	}
	fmt.Fprintln(out, "RESULT: GREEN")
	return 0
}
