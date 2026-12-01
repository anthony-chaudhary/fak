package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// localFakeResolver stands in for `go list` and `go test -list` in unit tests.
type localFakeResolver struct {
	splits map[string]string
	tests  map[string][]string
}

func (f localFakeResolver) ListPackages(specs []string) ([]string, error) {
	var out []string
	for _, s := range specs {
		p, ok := f.splits[s]
		if !ok {
			return nil, errors.New("no such package " + s)
		}
		out = append(out, p)
	}
	return out, nil
}

func (f localFakeResolver) TestNames(pkg string) ([]string, error) {
	return f.tests[pkg], nil
}

const localFixtureWorkflow = `name: ci-fast

env:
  GOTOOLCHAIN: auto
  GOMAXPROCS: "2"
  GOFLAGS: "-p=2"
  # a comment line inside the block
  CI_FAST_ADVISORY_TESTS: "^(TestAlpha|TestBeta)$"
  CI_FAST_SPLIT_PACKAGES: "./cmd/fak"
  CI_FAST_SHARDS: "2"
  CI_FAST_BUCKETS: "2"

jobs:
  candidate:
    env:
      NOT_TOP_LEVEL: "x"
`

func TestParseWorkflowEnvReadsTopLevelBlockOnly(t *testing.T) {
	env, err := parseWorkflowEnv(localFixtureWorkflow)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{
		"GOTOOLCHAIN": "auto", "GOMAXPROCS": "2", "GOFLAGS": "-p=2",
		"CI_FAST_ADVISORY_TESTS": "^(TestAlpha|TestBeta)$",
		"CI_FAST_SPLIT_PACKAGES": "./cmd/fak", "CI_FAST_SHARDS": "2", "CI_FAST_BUCKETS": "2",
	}
	if !reflect.DeepEqual(env, want) {
		t.Fatalf("env = %#v\nwant %#v", env, want)
	}
	if _, ok := env["NOT_TOP_LEVEL"]; ok {
		t.Fatal("parsed a key from a job-level env block")
	}
}

func TestLoadLocalConfigReadsRealWorkflow(t *testing.T) {
	cfg, err := loadLocalConfig(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Shards != 5 || cfg.Buckets != 4 {
		t.Fatalf("shards/buckets = %d/%d, want 5/4", cfg.Shards, cfg.Buckets)
	}
	if !reflect.DeepEqual(cfg.Splits, []string{"./cmd/fak"}) {
		t.Fatalf("splits = %v", cfg.Splits)
	}
	if cfg.Env["GOFLAGS"] != "-p=2" || cfg.Env["GOMAXPROCS"] != "2" || cfg.Env["GOTOOLCHAIN"] != "auto" {
		t.Fatalf("toolchain env = %#v", cfg.Env)
	}
	if !strings.HasPrefix(cfg.Advisory, "^(TestLiveTreeUnderCeiling|") {
		t.Fatalf("advisory skip = %q", cfg.Advisory)
	}
}

func TestLoadLocalConfigFailsOnMissingKey(t *testing.T) {
	dir := t.TempDir()
	wf := filepath.Join(dir, ".github", "workflows")
	if err := os.MkdirAll(wf, 0o755); err != nil {
		t.Fatal(err)
	}
	broken := strings.Replace(localFixtureWorkflow, "  CI_FAST_BUCKETS: \"2\"\n", "", 1)
	if err := os.WriteFile(filepath.Join(wf, "ci-fast.yml"), []byte(broken), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := loadLocalConfig(dir)
	if err == nil || !strings.Contains(err.Error(), "CI_FAST_BUCKETS") {
		t.Fatalf("err = %v, want a missing CI_FAST_BUCKETS error", err)
	}
}

func fixtureLocalConfig() localConfig {
	return localConfig{
		Advisory:    "^(TestAlpha|TestBeta)$",
		Splits:      []string{"./cmd/fak"},
		Shards:      2,
		Buckets:     2,
		TestTimeout: "-timeout=12m",
	}
}

func TestLoadLocalConfigReadsTestTimeoutFromWorkflow(t *testing.T) {
	cfg, err := loadLocalConfig(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.TestTimeout != "-timeout=12m" {
		t.Fatalf("TestTimeout = %q, want the workflow's -timeout=12m", cfg.TestTimeout)
	}
}

func TestLoadLocalConfigFailsWithoutTestStep(t *testing.T) {
	dir := t.TempDir()
	wf := filepath.Join(dir, ".github", "workflows")
	if err := os.MkdirAll(wf, 0o755); err != nil {
		t.Fatal(err)
	}
	noStep := localFixtureWorkflow + "\n      - run: echo no go test here\n"
	if err := os.WriteFile(filepath.Join(wf, "ci-fast.yml"), []byte(noStep), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := loadLocalConfig(dir)
	if err == nil || !strings.Contains(err.Error(), "no `go test -timeout=") {
		t.Fatalf("err = %v, want a missing go test step error", err)
	}
}

func TestComposeLocalUnitsSelectionOutOfRangeIsEmpty(t *testing.T) {
	units, err := composeLocalUnits(localPlanInput{
		Scoped: []string{"example.test/m/a"}, Mode: "scoped", Cfg: fixtureLocalConfig(), Weights: Weights{Default: 1},
		Res: fixtureResolver(), ShardSel: 9, IncShards: true,
	})
	if err != nil || len(units) != 0 {
		t.Fatalf("units = %+v, err = %v; want no units for an out-of-range shard", units, err)
	}
}

func fixtureResolver() localFakeResolver {
	return localFakeResolver{
		splits: map[string]string{"./cmd/fak": "example.test/m/cmd/fak"},
		tests: map[string][]string{
			"example.test/m/cmd/fak": {"TestZ", "ExampleB", "BenchmarkX", "FuzzC", "TestA", "TestA", "ok example.test 0.1s"},
		},
	}
}

func TestComposeLocalUnitsMatchesPartitionAndBuckets(t *testing.T) {
	scoped := []string{"example.test/m/a", "example.test/m/b", "example.test/m/c", "example.test/m/cmd/fak"}
	cfg := fixtureLocalConfig()
	w := Weights{Schema: weightsSchema, Default: 1}
	units, err := composeLocalUnits(localPlanInput{
		Scoped: scoped, Mode: "scoped", Cfg: cfg, Weights: w, Res: fixtureResolver(),
		IncShards: true, IncBuckets: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(units) != 4 {
		t.Fatalf("units = %d, want 2 shards + 2 buckets", len(units))
	}

	// Shard units hold exactly Partition over the non-split scoped packages.
	nonSplit := []string{"example.test/m/a", "example.test/m/b", "example.test/m/c"}
	parts := Partition(nonSplit, w, 2)
	for i := 0; i < 2; i++ {
		u := units[i]
		if u.Kind != "shard" || !reflect.DeepEqual(u.Packages, parts[i]) {
			t.Fatalf("shard %d packages = %v, want %v", i+1, u.Packages, parts[i])
		}
		wantArgv := append([]string{"go", "test", "-timeout=12m", "-skip", cfg.Advisory}, parts[i]...)
		if !reflect.DeepEqual(u.Argv, wantArgv) {
			t.Fatalf("shard %d argv = %q, want %q", i+1, u.Argv, wantArgv)
		}
	}

	// Bucket units hold Buckets over the sorted strict test names (benchmarks and
	// the `ok` line dropped, duplicates collapsed), with the workflow's -run form.
	names := []string{"ExampleB", "FuzzC", "TestA", "TestZ"}
	wantBuckets := Buckets(names, 2)
	for j := 0; j < 2; j++ {
		u := units[2+j]
		if u.Kind != "bucket" || !reflect.DeepEqual(u.Tests, wantBuckets[j]) {
			t.Fatalf("bucket %d tests = %v, want %v", j+1, u.Tests, wantBuckets[j])
		}
		run := "^(" + strings.Join(wantBuckets[j], "|") + ")$"
		wantArgv := []string{"go", "test", "-timeout=12m", "-skip", cfg.Advisory, "-run", run, "example.test/m/cmd/fak"}
		if !reflect.DeepEqual(u.Argv, wantArgv) {
			t.Fatalf("bucket %d argv = %q, want %q", j+1, u.Argv, wantArgv)
		}
	}
}

func TestComposeLocalUnitsSelectsOneShard(t *testing.T) {
	scoped := []string{"example.test/m/a", "example.test/m/b", "example.test/m/cmd/fak"}
	units, err := composeLocalUnits(localPlanInput{
		Scoped: scoped, Mode: "scoped", Cfg: fixtureLocalConfig(), Weights: Weights{Default: 1},
		Res: fixtureResolver(), ShardSel: 2, IncShards: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(units) != 1 || units[0].Index != 2 || units[0].Kind != "shard" {
		t.Fatalf("units = %+v, want only shard 2", units)
	}
}

func TestComposeLocalUnitsSkipsSplitOutsideScopedClosure(t *testing.T) {
	scoped := []string{"example.test/m/a"}
	units, err := composeLocalUnits(localPlanInput{
		Scoped: scoped, Mode: "scoped", Cfg: fixtureLocalConfig(), Weights: Weights{Default: 1},
		Res: fixtureResolver(), BucketSel: 1, IncBuckets: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(units) != 1 || units[0].Argv != nil || !strings.Contains(units[0].Note, "outside scoped closure") {
		t.Fatalf("units = %+v, want one skipped bucket", units)
	}
}

func TestComposeLocalUnitsFullModeMissingSplitIsAnError(t *testing.T) {
	_, err := composeLocalUnits(localPlanInput{
		Scoped: []string{"example.test/m/a"}, Mode: "full", Cfg: fixtureLocalConfig(), Weights: Weights{Default: 1},
		Res: fixtureResolver(), BucketSel: 1, IncBuckets: true,
	})
	if err == nil || !strings.Contains(err.Error(), "missing from full package universe") {
		t.Fatalf("err = %v", err)
	}
}

func TestSelectableTestsRefusesUnselectableName(t *testing.T) {
	_, err := selectableTests([]string{"TestOK", "TestBad name"})
	if err == nil || !strings.Contains(err.Error(), "unselectable test name") {
		t.Fatalf("err = %v, want unselectable test name", err)
	}
}

func TestSummarizeFailuresFindsTestAndPackageLines(t *testing.T) {
	log := "=== RUN   TestAlpha\n--- FAIL: TestAlpha (0.00s)\n    x_test.go:3: boom\n--- FAIL: TestAlpha (0.00s)\nFAIL\texample.test/m/a\t0.2s\nFAIL\n"
	got := summarizeFailures(log)
	want := []string{"TestAlpha", "example.test/m/a"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("failures = %v, want %v", got, want)
	}
}

// toolEnvFor builds a preflight environment: jq is on PATH only when jqOnPath is
// set, and the winget search finds jqWinget (nil = no winget install).
func toolEnvFor(goos string, present map[string]string, jqOnPath bool, jqWinget []string) (toolEnv, *string) {
	var prepended string
	return toolEnv{
		goos:   goos,
		getenv: func(k string) string { return present[k] },
		lookPath: func(name string) (string, error) {
			if name == "jq" && !jqOnPath {
				return "", errors.New(`exec: "jq": executable file not found in PATH`)
			}
			return "/usr/bin/" + name, nil
		},
		glob: func(pattern string) ([]string, error) {
			if strings.Contains(pattern, "jqlang.jq_*") {
				return jqWinget, nil
			}
			return nil, nil
		},
		prependPath: func(dir string) { prepended = dir },
		pyImports:   func() error { return nil },
	}, &prepended
}

func TestPreflightReportsMissingJq(t *testing.T) {
	env, _ := toolEnvFor("linux", map[string]string{}, false, nil)
	var out bytes.Buffer
	missing := runLocalPreflight(env, &out)
	if len(missing) != 1 || missing[0].Name != "jq" {
		t.Fatalf("missing = %+v, want only jq", missing)
	}
	if !strings.Contains(missing[0].Hint, "jqlang.jq") {
		t.Fatalf("jq hint = %q, want an install command", missing[0].Hint)
	}
	if !strings.Contains(out.String(), "MISSING") || !strings.Contains(out.String(), "winget install jqlang.jq") {
		t.Fatalf("report did not name jq and its install:\n%s", out.String())
	}
}

func TestPreflightFindsWingetJqOnWindows(t *testing.T) {
	jq := `C:\Users\u\AppData\Local\Microsoft\WinGet\Packages\jqlang.jq_Microsoft.Winget.Source_x\jq.exe`
	env, prepended := toolEnvFor("windows", map[string]string{"LOCALAPPDATA": `C:\Users\u\AppData\Local`}, false, []string{jq})
	var out bytes.Buffer
	if missing := runLocalPreflight(env, &out); len(missing) != 0 {
		t.Fatalf("missing = %+v, want none when the winget jq is found", missing)
	}
	if *prepended != filepath.Dir(jq) {
		t.Fatalf("prepended %q, want the winget package dir %q", *prepended, filepath.Dir(jq))
	}
}

func TestPreflightFlagsPythonModules(t *testing.T) {
	env, _ := toolEnvFor("linux", map[string]string{}, true, nil)
	env.pyImports = func() error { return errors.New("No module named 'yaml'") }
	var out bytes.Buffer
	missing := runLocalPreflight(env, &out)
	if len(missing) != 1 || !strings.HasPrefix(missing[0].Name, "python modules") {
		t.Fatalf("missing = %+v, want the python modules", missing)
	}
	if !strings.Contains(missing[0].Hint, "PyYAML==6.0.2") {
		t.Fatalf("python hint = %q", missing[0].Hint)
	}
}
