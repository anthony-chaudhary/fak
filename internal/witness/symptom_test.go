package witness

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// --- structural rung (fast, no real repo, no go test) -----------------------------------

// A fix commit that touched NO _test.go is REFUTED regardless of the execution flag — a fix
// with no symptom witness is exactly the gap the rung exists to catch.
func TestSymptomNoTestTouchedRefutes(t *testing.T) {
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "") // structural rung is flag-independent
	changed := "internal/x/x.go\ndocs/readme.md\n"
	if got := NewWithRunner((&fakeGit{out: changed, code: 0}).run, "").Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessRefuted {
		t.Fatalf("symptom with no test touch = %v, want refuted", got)
	}
}

// A fix that DID touch a test abstains when the execution rung is opted OUT (default): the
// structural half passes, but we never run the heavy red-then-green without the flag, and an
// abstain (not a CONFIRM) is the fail-closed answer.
func TestSymptomTestTouchedFlagOffAbstains(t *testing.T) {
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "")
	changed := "internal/x/x.go\ninternal/x/x_test.go\n"
	if got := NewWithRunner((&fakeGit{out: changed, code: 0}).run, "").Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessAbstain {
		t.Fatalf("symptom, test touched, flag off = %v, want abstain", got)
	}
}

// testdata fixtures named *_test.go are NOT gating tests — a fix touching only those is REFUTED.
func TestSymptomTestdataIsNotAWitness(t *testing.T) {
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")
	changed := "internal/x/x.go\ninternal/x/testdata/case_test.go\n"
	if got := NewWithRunner((&fakeGit{out: changed, code: 0}).run, "").Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessRefuted {
		t.Fatalf("symptom with only testdata test = %v, want refuted", got)
	}
}

// A fix that touched a Python test (e.g. tools/worktree_doctor_test.py) passes the structural
// rung and abstains when the execution rung is off (default).
func TestSymptomPythonTestTouchedFlagOffAbstains(t *testing.T) {
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "")
	changed := "tools/worktree_doctor.py\ntools/worktree_doctor_test.py\n"
	if got := NewWithRunner((&fakeGit{out: changed, code: 0}).run, "").Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessAbstain {
		t.Fatalf("symptom, python test touched, flag off = %v, want abstain", got)
	}
}

// Python testdata fixtures (e.g. tools/testdata/case_test.py) are NOT gating tests — a fix touching only those is REFUTED.
func TestSymptomPythonTestdataIsNotAWitness(t *testing.T) {
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")
	changed := "tools/worktree_doctor.py\ntools/testdata/case_test.py\n"
	if got := NewWithRunner((&fakeGit{out: changed, code: 0}).run, "").Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessRefuted {
		t.Fatalf("symptom with only python testdata = %v, want refuted", got)
	}
}

// A bad ref / git failure abstains — never a false CONFIRM, never a REFUTE on uncertainty.
func TestSymptomBadRefAbstains(t *testing.T) {
	ctx := context.Background()
	if got := NewWithRunner((&fakeGit{code: 128}).run, "").Resolve(ctx, nil, "symptom:bogus"); got != abi.WitnessAbstain {
		t.Fatalf("symptom bad ref = %v, want abstain", got)
	}
}

// An empty arg abstains.
func TestSymptomEmptyArgAbstains(t *testing.T) {
	ctx := context.Background()
	if got := NewWithRunner((&fakeGit{code: 0}).run, "").Resolve(ctx, nil, "symptom: "); got != abi.WitnessAbstain {
		t.Fatalf("symptom empty arg = %v, want abstain", got)
	}
}

// --- pure helpers -----------------------------------------------------------------------

func TestChangedTestFilesAndPackages(t *testing.T) {
	out := "internal/x/x.go\ninternal/x/x_test.go\ncmd/y/y_test.go\ninternal/z/testdata/q_test.go\n\n"
	tests := changedTestFiles(out)
	if len(tests) != 2 || tests[0] != "internal/x/x_test.go" || tests[1] != "cmd/y/y_test.go" {
		t.Fatalf("changedTestFiles = %v, want the two non-testdata tests", tests)
	}
	pkgs := testPackages(tests)
	if len(pkgs) != 2 || pkgs[0] != "./internal/x" || pkgs[1] != "./cmd/y" {
		t.Fatalf("testPackages = %v, want the two package dirs", pkgs)
	}
}

func TestChangedTestFilesRecognizesPythonTests(t *testing.T) {
	out := strings.Join([]string{
		"tools/worktree_doctor.py",
		"tools/worktree_doctor_test.py",
		"tools/test_worktree_doctor.py",
		"tools/testdata/fixture_test.py",
		"tools/other_test.go",
		"cmd/y/y_test.go",
		"",
	}, "\n")
	tests := changedTestFiles(out)
	wantTests := []string{
		"tools/worktree_doctor_test.py",
		"tools/test_worktree_doctor.py",
		"tools/other_test.go",
		"cmd/y/y_test.go",
	}
	if !reflect.DeepEqual(tests, wantTests) {
		t.Fatalf("changedTestFiles = %v, want %v", tests, wantTests)
	}
	pkgs := testPackages(tests)
	wantPkgs := []string{"./tools", "./cmd/y"}
	if !reflect.DeepEqual(pkgs, wantPkgs) {
		t.Fatalf("testPackages = %v, want %v", pkgs, wantPkgs)
	}
	pyTests := pythonTestFiles(tests)
	wantPy := []string{"tools/worktree_doctor_test.py", "tools/test_worktree_doctor.py"}
	if !reflect.DeepEqual(pyTests, wantPy) {
		t.Fatalf("pythonTestFiles = %v, want %v", pyTests, wantPy)
	}
}

// --- execution rung (real repo, runs go test; opt-in) -----------------------------------

// TestSymptomRedThenGreenConfirms builds a real two-commit history of a tiny Go module: the
// parent has a buggy Sign(); the fix corrects it AND adds a test that exercises the bug. With
// FAK_WITNESS_SYMPTOM on, the rung overlays the new test onto the parent (red) and runs it at
// the fix (green) → CONFIRMED.
func TestSymptomRedThenGreenConfirms(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	// Parent: a buggy Sign that returns 0 for negatives (the symptom).
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\treturn 0\n}\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy Sign")

	// Fix: correct Sign AND add a test that fails on the parent's source, passes here.
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\tif n < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n")
	writeRepoFile(t, dir, "sign_test.go", "package m\n\nimport \"testing\"\n\nfunc TestSignNegative(t *testing.T) {\n\tif Sign(-3) != -1 {\n\t\tt.Fatalf(\"Sign(-3)=%d, want -1\", Sign(-3))\n\t}\n}\n")
	gitIn(t, dir, "add", "sign.go", "sign_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(m): Sign returns -1 for negatives")

	if got := NewWithRunner(gitRunner, dir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessConfirmed {
		t.Fatalf("red-then-green symptom = %v, want confirmed", got)
	}
	assertRepoClean(t, dir)
}

// TestSymptomTautologicalTestRefutes: the fix adds a test, but the test passes against the
// parent's source too (it constrains nothing about the bug) → REFUTED.
func TestSymptomTautologicalTestRefutes(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\treturn 0\n}\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent")

	// The fix touches source, but the added test only checks the POSITIVE case, which already
	// passed at the parent — a tautology that does not witness the negative-number bug.
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\tif n < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n")
	writeRepoFile(t, dir, "sign_test.go", "package m\n\nimport \"testing\"\n\nfunc TestSignPositive(t *testing.T) {\n\tif Sign(3) != 1 {\n\t\tt.Fatalf(\"Sign(3)=%d, want 1\", Sign(3))\n\t}\n}\n")
	gitIn(t, dir, "add", "sign.go", "sign_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(m): Sign with tautological test")

	if got := NewWithRunner(gitRunner, dir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessRefuted {
		t.Fatalf("tautological-test symptom = %v, want refuted", got)
	}
	assertRepoClean(t, dir)
}

// TestSymptomRejectsParentBuildFailure: when the overlaid test on parent fails to compile
// (e.g. references a new helper/API introduced by the fix), that failure must NOT be
// counted as red symptom evidence — it must ABSTAIN as unproven, not CONFIRM (#12058).
func TestSymptomRejectsParentBuildFailure(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	// Parent: has Sign, but does NOT have NewHelper.
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\treturn 0\n}\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: Sign only")

	// Fix: introduces NewHelper AND corrects Sign, and sign_test.go calls NewHelper.
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc NewHelper() bool {\n\treturn true\n}\n\nfunc Sign(n int) int {\n\tif n < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n")
	writeRepoFile(t, dir, "sign_test.go", "package m\n\nimport \"testing\"\n\nfunc TestSignNegative(t *testing.T) {\n\tif !NewHelper() {\n\t\tt.Fatal(\"helper failed\")\n\t}\n\tif Sign(-3) != -1 {\n\t\tt.Fatalf(\"Sign(-3)=%d, want -1\", Sign(-3))\n\t}\n}\n")
	gitIn(t, dir, "add", "sign.go", "sign_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(m): introduce NewHelper and fix Sign")

	// On fix commit, tests pass (green).
	// On parent, sign_test.go fails to compile because NewHelper is undefined.
	// This compilation failure must be classified as ABSTAIN, never CONFIRMED.
	if got := NewWithRunner(gitRunner, dir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessAbstain {
		t.Fatalf("parent build failure symptom = %v, want abstain", got)
	}
	assertRepoClean(t, dir)
}

func TestIsBuildFailureDetection(t *testing.T) {
	buildFailures := []string{
		"# m [m.test]\n./sign_test.go:5:2: undefined: NewAPI\nFAIL\tm [build failed]\nFAIL",
		"FAIL\tm [setup failed]\nFAIL",
		"compile error: syntax error",
		"compiler error: internal failure",
		"build error: failed to resolve dependencies",
		"syntax error: unexpected token",
		"cannot find package \"foo\" in any of:",
		"no Go files in /some/path",
		"# m\nsign_test.go:5:2: undefined: SomeFunc\nFAIL",
	}
	for _, out := range buildFailures {
		if !isGoBuildFailure(out) {
			t.Errorf("isGoBuildFailure(%q) = false, want true", out)
		}
	}

	testFailures := []string{
		"=== RUN   TestSignNegative\n--- FAIL: TestSignNegative (0.00s)\n    sign_test.go:6: Sign(-3)=0, want -1\nFAIL\nFAIL\tm\t0.010s\nFAIL",
		"=== RUN   TestPanic\n--- FAIL: TestPanic (0.00s)\npanic: boom\nFAIL\tm\t0.010s\nFAIL",
	}
	for _, out := range testFailures {
		if isGoBuildFailure(out) {
			t.Errorf("isGoBuildFailure(%q) = true, want false", out)
		}
	}

	pyBuildFailures := []string{
		"Traceback (most recent call last):\n  File \"test.py\", line 1\n    def foo(\nSyntaxError: invalid syntax",
		"Traceback (most recent call last):\n  File \"test.py\", line 2\nImportError: cannot import name 'NewAPI'",
		"ModuleNotFoundError: No module named 'foo'",
	}
	for _, out := range pyBuildFailures {
		if !isPythonBuildFailure(out) {
			t.Errorf("isPythonBuildFailure(%q) = false, want true", out)
		}
	}

	pyTestFailures := []string{
		"FAIL: test_negative (__main__.TestCalc)\nAssertionError: 0 != -1\nFAILED (failures=1)",
	}
	for _, out := range pyTestFailures {
		if isPythonBuildFailure(out) {
			t.Errorf("isPythonBuildFailure(%q) = true, want false", out)
		}
	}
}

func requireGoAndGit(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("go not on PATH")
	}
}

// --- build-tag threading (#13243) -------------------------------------------------------

// taggedTestFiles derives the build constraints a changed test file declares, so the
// execution rung can pass the matching -tags to `go test`. A test gated behind
// `//go:build vulkan` is invisible to a bare `go test`, which let the gate pass
// trivially at BOTH refs and falsely REFUTE a genuine device witness (#13243).
func TestSymptomBuildTagsDerivedFromChangedTests(t *testing.T) {
	cases := []struct {
		name string
		body string
		want []string
	}{
		{"none", "package m\n\nimport \"testing\"\n", nil},
		{"single", "//go:build vulkan\n\npackage m\n", []string{"vulkan"}},
		{"or", "//go:build vulkan || metal\n\npackage m\n", []string{"metal", "vulkan"}},
		{"and", "//go:build linux && cuda\n\npackage m\n", []string{"cuda", "linux"}},
		{"not", "//go:build !windows\n\npackage m\n", []string{"!windows"}},
		{"parens", "//go:build (vulkan || metal) && !windows\n\npackage m\n", []string{"!windows", "metal", "vulkan"}},
		{"legacy", "// +build vulkan\n\npackage m\n", []string{"vulkan"}},
		{"blank-before-comment", "\n\n//go:build gpu\n\npackage m\n", []string{"gpu"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := buildTagsFromTestSources([]string{tc.body})
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("buildTagsFromTestSources(%q) = %v, want %v", tc.body, got, tc.want)
			}
		})
	}
}

// The execution rung must run the changed package with the tags its test files declare.
// This is the fail-to-pass core of #13243: before the fix the argv is a bare
// `go test -count=1 <pkg>` (so a `//go:build vulkan` test is silently excluded and a
// genuine device witness is refuted); after the fix the derived tag is threaded in.
func TestSymptomGoTestArgvThreadsDerivedTags(t *testing.T) {
	ctx := context.Background()
	var seen [][]string
	runner := func(_ context.Context, _ string, argv ...string) (string, int, error) {
		seen = append(seen, append([]string(nil), argv...))
		return "", 0, nil
	}

	// Tagged change: the derived constraint must land in the argv.
	goTestPasses(ctx, runner, "/tmp", []string{"./internal/compute"}, []string{"vulkan"})
	if len(seen) != 1 {
		t.Fatalf("runner invoked %d times, want 1", len(seen))
	}
	if !containsArg(seen[0], "-tags") || !containsArg(seen[0], "vulkan") {
		t.Fatalf("tagged argv = %v, want a -tags vulkan byte in it (bare `go test` = the #13243 defect)", seen[0])
	}

	// Untagged change: byte-identical to today — no -tags flag smuggled in.
	seen = nil
	goTestPasses(ctx, runner, "/tmp", []string{"./internal/compute"}, nil)
	if len(seen) != 1 {
		t.Fatalf("runner invoked %d times, want 1", len(seen))
	}
	if containsArg(seen[0], "-tags") {
		t.Fatalf("untagged argv = %v, want NO -tags flag", seen[0])
	}
	want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./internal/compute"}
	if !reflect.DeepEqual(seen[0], want) {
		t.Fatalf("untagged argv = %v, want %v", seen[0], want)
	}
}

// Tag derivation reads the REAL changed file contents (from git), not the request text:
// a source-only change thread yields no tags and an untagged argv (#13243 scope guard).
func TestSymptomDerivesTagsFromGitBlobs(t *testing.T) {
	requireGoAndGit(t)
	dir := newExecutionRepo(t)
	ctx := context.Background()

	writeRepoFile(t, dir, "a_test.go", "//go:build vulkan\n\npackage m\n")
	writeRepoFile(t, dir, "b_test.go", "package m\n\nimport \"testing\"\n")
	gitIn(t, dir, "add", "a_test.go", "b_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "add tagged and untagged tests")

	// Both constraints come from the blobs at HEAD; the untagged file contributes nothing.
	got := resolveGoBuildTags(ctx, gitRunner, dir, "HEAD", []string{"a_test.go", "b_test.go"})
	if !reflect.DeepEqual(got, []string{"vulkan"}) {
		t.Fatalf("tag derivation = %v, want [vulkan]", got)
	}
}

// A tagged run that cannot build must ABSTAIN, never CONFIRM — fail-closed preserved (#13243).
func TestSymptomTaggedRedThenGreenConfirms(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\treturn 0\n}\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy Sign")

	// The ONLY test witnessing the fix is build-tag gated: a bare `go test` excludes it
	// at both refs and the rung would falsely REFUTE (the #13243 symptom).
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\tif n < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n")
	writeRepoFile(t, dir, "sign_test.go", "//go:build vulkan\n\npackage m\n\nimport \"testing\"\n\nfunc TestSignNegative(t *testing.T) {\n\tif Sign(-3) != -1 {\n\t\tt.Fatalf(\"Sign(-3)=%d, want -1\", Sign(-3))\n\t}\n}\n")
	gitIn(t, dir, "add", "sign.go", "sign_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(m): Sign returns -1 for negatives (tagged witness)")

	if got := NewWithRunner(gitRunner, dir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessConfirmed {
		t.Fatalf("tagged red-then-green symptom = %v, want confirmed (bare untagged `go test` = the #13243 false refutation)", got)
	}
	assertRepoClean(t, dir)
}

// fak-test:runtime slow est=120s
func TestSymptomVulkanScratchBuildsCanonicalArchiveBeforeSelectedTests(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")
	t.Setenv("FAK_VULKAN_SPIRV", "must-not-reach-selected-test")

	writeRepoPath(t, dir, "internal/compute/vulkan_shim.cpp", "extern \"C\" int fak_test_value(void) { return 1; }\n")
	writeRepoPath(t, dir, "internal/compute/vulkan.go", `//go:build vulkan && cgo

package compute

/*
#cgo LDFLAGS: -L${SRCDIR} -lfakvulkan
int fak_test_value(void);
*/
import "C"

func DeviceValue() int { return int(C.fak_test_value()) }
`)
	writeRepoPath(t, dir, "cmd/probe/probe.go", `package probe

func Sign(n int) int {
	if n > 0 { return 1 }
	return 0
}
`)
	gitIn(t, dir, "add", "internal/compute/vulkan_shim.cpp", "internal/compute/vulkan.go", "cmd/probe/probe.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy tagged compute package")

	writeRepoPath(t, dir, "cmd/probe/probe.go", `package probe

func Sign(n int) int {
	if n > 0 { return 1 }
	if n < 0 { return -1 }
	return 0
}
`)
	writeRepoPath(t, dir, "cmd/probe/probe_test.go", `//go:build vulkan && cgo

package probe

import (
	"m/internal/compute"
	"os"
	"testing"
)

func TestSignNegative(t *testing.T) {
	if got := os.Getenv("FAK_VULKAN_SPIRV"); got != "" { t.Fatalf("FAK_VULKAN_SPIRV leaked into selected test: %q", got) }
	if got := compute.DeviceValue(); got != 1 { t.Fatalf("DeviceValue()=%d, want 1", got) }
	if Sign(-3) != -1 { t.Fatalf("Sign(-3)=%d, want -1", Sign(-3)) }
}
`)
	gitIn(t, dir, "add", "cmd/probe/probe.go", "cmd/probe/probe_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(compute): cover tagged cgo link")

	got, detail := NewWithRunner(gitRunner, dir).
		WithSymptomTests([]string{"^TestSignNegative$"}).
		ResolveSymptomWithDetail(ctx, "HEAD", true)
	if got != abi.WitnessConfirmed {
		t.Fatalf("Vulkan scratch symptom outcome=%v detail=%q, want confirmed canonical archive preparation", got, detail)
	}
	assertRepoClean(t, dir)
}

// fak-test:runtime slow est=30s
func TestSymptomVulkanScratchPreparationFailureRefutesCandidate(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	t.Setenv(SymptomFlagEnv, "1")

	writeRepoPath(t, dir, "internal/compute/vulkan_shim.cpp", "this is not valid C++\n")
	writeRepoPath(t, dir, "internal/compute/vulkan.go", `//go:build vulkan && cgo

package compute

/*
#cgo LDFLAGS: -L${SRCDIR} -lfakvulkan
*/
import "C"

func Value() int { return 0 }
`)
	gitIn(t, dir, "add", "internal/compute/vulkan_shim.cpp", "internal/compute/vulkan.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent")
	writeRepoPath(t, dir, "internal/compute/vulkan_test.go", `//go:build vulkan && cgo

package compute

import "testing"

func TestValue(t *testing.T) { if Value() != 1 { t.Fatal(Value()) } }
`)
	gitIn(t, dir, "add", "internal/compute/vulkan_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(compute): add Vulkan witness")

	r := NewWithRunner(gitRunner, dir).WithSymptomTests([]string{"^TestValue$"})
	got, detail := r.ResolveSymptomWithDetail(context.Background(), "HEAD", true)
	if got != abi.WitnessRefuted {
		t.Fatalf("preparation failure outcome=%v detail=%q, want fail-closed candidate refutation", got, detail)
	}
	if r.SymptomFailureExcerpt() == "" {
		t.Fatal("preparation failure omitted bounded diagnostic excerpt")
	}
	assertRepoClean(t, dir)
}

// --- explicit caller tags (#13243, the explicit-tags half) ------------------------------

// mergeTags is the UNION seam: an explicit caller hint can ADD a tag the //go:build
// derivation missed but must NEVER drop a tag a changed test file declares. Both sides
// are trimmed, de-duplicated, and sorted; both-empty yields nil so goTestArgv stays
// byte-identical to the untagged form.
func TestMergeTagsUnionSemantics(t *testing.T) {
	cases := []struct {
		name    string
		a, b    []string
		want    []string
		wantNil bool
	}{
		{"both-empty-is-nil", nil, nil, nil, true},
		{"empty-slices-are-nil", []string{}, []string{}, nil, true},
		{"explicit-adds", nil, []string{"vulkan"}, []string{"vulkan"}, false},
		{"derived-preserved", []string{"vulkan"}, nil, []string{"vulkan"}, false},
		{"union-of-disjoint", []string{"vulkan"}, []string{"metal"}, []string{"metal", "vulkan"}, false},
		{"derived-never-removed-by-explicit-subset", []string{"vulkan", "metal"}, []string{"vulkan"}, []string{"metal", "vulkan"}, false},
		{"dedup-across-sides", []string{"vulkan"}, []string{"vulkan"}, []string{"vulkan"}, false},
		{"duplicates-collapse", []string{"vulkan", "vulkan"}, []string{"vulkan"}, []string{"vulkan"}, false},
		{"sorted-output", []string{"zulu"}, []string{"alpha"}, []string{"alpha", "zulu"}, false},
		{"whitespace-only-side-normalizes-away", []string{"  ", "\t"}, nil, nil, true},
		{"explicit-with-whitespace-still-unions", []string{"vulkan"}, []string{"  metal  "}, []string{"metal", "vulkan"}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := mergeTags(tc.a, tc.b)
			if tc.wantNil {
				if got != nil {
					t.Fatalf("mergeTags(%v, %v) = %v, want nil", tc.a, tc.b, got)
				}
				return
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("mergeTags(%v, %v) = %v, want %v", tc.a, tc.b, got, tc.want)
			}
		})
	}
}

// goTestArgv must append a comma-joined SORTED tag list when tags are present, and omit
// -tags entirely when the set is nil/empty (byte-identical to the pre-#13243 untagged argv).
func TestGoTestArgvTags(t *testing.T) {
	t.Run("non-empty-emits-sorted-comma-joined-tags", func(t *testing.T) {
		got := goTestArgv([]string{"./internal/compute"}, []string{"metal", "vulkan"})
		want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./internal/compute", "-tags", "metal,vulkan"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("goTestArgv = %v, want %v", got, want)
		}
	})

	t.Run("nil-omits-tags", func(t *testing.T) {
		got := goTestArgv([]string{"./internal/compute"}, nil)
		want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./internal/compute"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("goTestArgv(nil tags) = %v, want %v", got, want)
		}
		if containsArg(got, "-tags") {
			t.Fatalf("goTestArgv(nil tags) = %v, want NO -tags flag", got)
		}
	})

	t.Run("empty-omits-tags", func(t *testing.T) {
		got := goTestArgv([]string{"./internal/compute"}, []string{})
		want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./internal/compute"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("goTestArgv(empty tags) = %v, want %v", got, want)
		}
	})

	t.Run("selected-includes-trimpath-and-buildvcs-false", func(t *testing.T) {
		got := goTestArgvSelected([]string{"./internal/compute"}, []string{"vulkan"}, "^TestFoo$")
		want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-json", "-count=1", "-run", "^TestFoo$", "./internal/compute", "-tags", "vulkan"}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("goTestArgvSelected = %v, want %v", got, want)
		}
	})
}

// The runner the execution rung uses must SEE the explicit tags: `go test -tags vulkan`
// when invoked with {"vulkan"}, and no -tags at all when nil. Mirrors the recording-closure
// pattern of TestSymptomGoTestArgvThreadsDerivedTags.
func TestSymptomGoTestArgvThreadsExplicitTags(t *testing.T) {
	ctx := context.Background()
	var seen [][]string
	runner := func(_ context.Context, _ string, argv ...string) (string, int, error) {
		seen = append(seen, append([]string(nil), argv...))
		return "", 0, nil
	}

	goTestPasses(ctx, runner, "/tmp", []string{"./internal/compute"}, []string{"vulkan"})
	if len(seen) != 1 {
		t.Fatalf("runner invoked %d times, want 1", len(seen))
	}
	wantTagged := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./internal/compute", "-tags", "vulkan"}
	if !reflect.DeepEqual(seen[0], wantTagged) {
		t.Fatalf("explicit-tagged argv = %v, want %v", seen[0], wantTagged)
	}

	seen = nil
	goTestPasses(ctx, runner, "/tmp", []string{"./internal/compute"}, nil)
	if len(seen) != 1 {
		t.Fatalf("runner invoked %d times, want 1", len(seen))
	}
	if containsArg(seen[0], "-tags") {
		t.Fatalf("nil-tags argv = %v, want NO -tags flag", seen[0])
	}
	wantUntagged := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./internal/compute"}
	if !reflect.DeepEqual(seen[0], wantUntagged) {
		t.Fatalf("nil-tags argv = %v, want %v", seen[0], wantUntagged)
	}
}

// TestSymptomExplicitTagsReachExecutor is the composition proof for #13243: the explicit
// tag seam must survive the WHOLE path from WithSymptomTags, through resolveSymptomExec,
// into the injected executor. Unlike the pieces-prove-pieces tests above, this drives the
// public ResolveSymptom over a real git repo (real `git show`/`rev-parse`/`worktree add`)
// with a FAKE `go test` CommandRunner that records the argv.
//
// The changed _test.go is deliberately UNTAGGED so the //go:build derivation yields the
// empty set: any `-tags vulkan` the executor sees can ONLY have come from the explicit
// seam. The fake returns a realistic red at parent (a test FAILURE, not a build failure)
// and green at the fix, so the rung walks its full exec path and CONFIRMS.
func TestSymptomExplicitTagsReachExecutor(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()

	// Parent: the buggy Sign (returns 0 for negatives) — the symptom.
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\treturn 0\n}\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy Sign")

	// Fix: correct Sign + an UNTAGGED test exercising the bug. No //go:build line, so the
	// derived tag set is empty and the explicit `vulkan` hint is the only possible source.
	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\tif n < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n")
	writeRepoFile(t, dir, "sign_test.go", "package m\n\nimport \"testing\"\n\nfunc TestSignNegative(t *testing.T) {\n\tif Sign(-3) != -1 {\n\t\tt.Fatalf(\"Sign(-3)=%d, want -1\", Sign(-3))\n\t}\n}\n")
	gitIn(t, dir, "add", "sign.go", "sign_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(m): Sign returns -1 for negatives")

	// Record every exec argv. This closure is pointer-distinct from the package-default
	// commandRunner, so runSelector uses it rather than falling through to RunPipeWitness.
	// Go witnesses run through the selected path (`go test -json -run <changed test>`),
	// which needs a JSON `run` event per selector, so the fake speaks test2json.
	// resolveSymptomExec runs GREEN at the fix FIRST, then RED at the parent, so:
	//   - first go test invocation (green at the fix): the selected test runs and passes
	//   - second (red at the parent): a REAL test failure — not a build failure, so it is
	//     classified as red symptom evidence (no isGoBuildFailure marker is present).
	const run = "{\"Action\":\"run\",\"Package\":\"m\",\"Test\":\"TestSignNegative\"}\n"
	var seen [][]string
	goTestCalls := 0
	exec := func(_ context.Context, _ string, argv ...string) (string, int, error) {
		seen = append(seen, append([]string(nil), argv...))
		if argv[0] != "go" || len(argv) < 2 || argv[1] != "test" {
			return "", 0, nil
		}
		goTestCalls++
		if goTestCalls == 1 {
			return run + "{\"Action\":\"pass\",\"Package\":\"m\",\"Test\":\"TestSignNegative\"}\n", 0, nil // green at the fix
		}
		return run +
			"{\"Action\":\"output\",\"Package\":\"m\",\"Test\":\"TestSignNegative\",\"Output\":\"    sign_test.go:6: Sign(-3)=0, want -1\\n\"}\n" +
			"{\"Action\":\"fail\",\"Package\":\"m\",\"Test\":\"TestSignNegative\"}\n", 1, nil
	}

	r := NewWithRunners(gitRunner, exec, dir).WithSymptomTags([]string{"vulkan"})
	if got := r.ResolveSymptom(ctx, "HEAD", true); got != abi.WitnessConfirmed {
		t.Fatalf("explicit-tag symptom = %v, want confirmed (real git + recording fake exec)", got)
	}

	if len(seen) == 0 {
		t.Fatal("executor was never invoked: the tag seam was not driven to completion")
	}
	// The composition claim: every recorded `go test` argv carries the explicit tag. The
	// test file is untagged, so this tag could only have travelled from WithSymptomTags.
	want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-json", "-count=1", "-run", "(?:^TestSignNegative$)", "./.", "-tags", "vulkan"}
	found := false
	for _, argv := range seen {
		if !containsArg(argv, "-tags") || !containsArg(argv, "vulkan") {
			t.Fatalf("recorded go test argv = %v, want an explicit `-tags vulkan` (the #13243 seam dropped)", argv)
		}
		if reflect.DeepEqual(argv, want) {
			found = true
		}
	}
	if !found {
		t.Fatalf("no recorded argv equalled %v; recorded: %v", want, seen)
	}
	assertRepoClean(t, dir)
}

// normalizeTags (the canonical store WithSymptomTags writes) trims, drops empties, dedups,
// sorts, and — crucially — collapses a whitespace-only list to nil so the untagged default
// is preserved when the caller passes junk.
func TestNormalizeTags(t *testing.T) {
	cases := []struct {
		name    string
		in      []string
		want    []string
		wantNil bool
	}{
		{"nil-stays-nil", nil, nil, true},
		{"whitespace-only-is-nil", []string{"", "   ", "\t"}, nil, true},
		{"trims-and-sorts", []string{" metal ", "vulkan"}, []string{"metal", "vulkan"}, false},
		{"dedups", []string{"vulkan", " vulkan ", "vulkan"}, []string{"vulkan"}, false},
		{"drops-empties-keeps-real", []string{"", "vulkan", "  "}, []string{"vulkan"}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := normalizeTags(tc.in)
			if tc.wantNil {
				if got != nil {
					t.Fatalf("normalizeTags(%v) = %v, want nil", tc.in, got)
				}
				return
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("normalizeTags(%v) = %v, want %v", tc.in, got, tc.want)
			}
		})
	}
}

// WithSymptomTags must return the receiver (chainable) and store the canonicalized set the
// execution rung later unions with the derived truth.
func TestWithSymptomTagsStoresNormalizedSet(t *testing.T) {
	r := NewWithRunner(nil, "")
	if got := r.WithSymptomTags([]string{" metal ", "vulkan", "", "vulkan"}); got != r {
		t.Fatalf("WithSymptomTags returned %p, want the receiver %p", got, r)
	}
	want := []string{"metal", "vulkan"}
	if !reflect.DeepEqual(r.symptomTags, want) {
		t.Fatalf("stored symptomTags = %v, want %v", r.symptomTags, want)
	}

	// A whitespace-only explicit list must leave the untagged default intact.
	r2 := NewWithRunner(nil, "")
	r2.WithSymptomTags([]string{"   ", "\t"})
	if r2.symptomTags != nil {
		t.Fatalf("whitespace-only WithSymptomTags stored %v, want nil", r2.symptomTags)
	}
}

func containsArg(argv []string, want string) bool {
	for _, a := range argv {
		if a == want {
			return true
		}
	}
	return false
}

func TestSymptomSelectedChangedTestOverlayAndExactScope(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()

	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 { return 1 }\n\treturn 0\n}\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: negative sign bug")

	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int {\n\tif n > 0 { return 1 }\n\tif n < 0 { return -1 }\n\treturn 0\n}\n")
	writeRepoFile(t, dir, "sign_test.go", `package m

import "testing"

func TestSelectedSignNegative(t *testing.T) {
	if Sign(-3) != -1 { t.Fatalf("Sign(-3)=%d, want -1", Sign(-3)) }
}

func TestUnselectedAlwaysFails(t *testing.T) { t.Fatal("outside selected symptom scope") }
`)
	gitIn(t, dir, "add", "sign.go", "sign_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(m): negative sign")

	r := NewWithRunner(gitRunner, dir).WithSymptomTests([]string{"^TestSelectedSignNegative$"})
	got, detail := r.ResolveSymptomWithDetail(ctx, "HEAD", true)
	if got != abi.WitnessConfirmed || detail != "selected symptom test failed at parent and passed at candidate" {
		t.Fatalf("selected overlay outcome=%v detail=%q, want confirmed exact-scope red/green", got, detail)
	}
	assertRepoClean(t, dir)
}

func TestSymptomSelectedTestsFailClosed(t *testing.T) {
	requireGoAndGit(t)
	tests := []struct {
		name     string
		selector string
		testBody string
		want     abi.WitnessOutcome
		detail   string
	}{
		{
			name: "invalid selector", selector: "[", want: abi.WitnessAbstain,
			detail: "invalid symptom test selector",
			testBody: `package m
import "testing"
func TestSignNegative(t *testing.T) { if Sign(-1) != -1 { t.Fatal(Sign(-1)) } }
`,
		},
		{
			name: "zero matches", selector: "^TestDoesNotExist$", want: abi.WitnessAbstain,
			detail: "explicit symptom selector matched no changed top-level Test/Example",
			testBody: `package m
import "testing"
func TestSignNegative(t *testing.T) { if Sign(-1) != -1 { t.Fatal(Sign(-1)) } }
`,
		},
		{
			name: "candidate failure", selector: "^TestSelected$", want: abi.WitnessRefuted,
			detail: "candidate selected symptom test failed",
			testBody: `package m
import "testing"
func TestSelected(t *testing.T) { t.Fatal("still broken at candidate") }
`,
		},
		{
			name: "parent pass", selector: "^TestSelected$", want: abi.WitnessRefuted,
			detail: "selected symptom test passed at parent",
			testBody: `package m
import "testing"
func TestSelected(t *testing.T) { if Sign(2) != 1 { t.Fatal(Sign(2)) } }
`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := newGoModuleRepo(t)
			writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int { if n > 0 { return 1 }; return 0 }\n")
			gitIn(t, dir, "add", "sign.go")
			gitIn(t, dir, "commit", "-q", "-m", "parent")
			writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int { if n > 0 { return 1 }; if n < 0 { return -1 }; return 0 }\n")
			writeRepoFile(t, dir, "sign_test.go", tc.testBody)
			gitIn(t, dir, "add", "sign.go", "sign_test.go")
			gitIn(t, dir, "commit", "-q", "-m", "fix(m): candidate")

			got, detail := NewWithRunner(gitRunner, dir).
				WithSymptomTests([]string{tc.selector}).
				ResolveSymptomWithDetail(context.Background(), "HEAD", true)
			if got != tc.want || detail != tc.detail {
				t.Fatalf("outcome=%v detail=%q, want %v %q", got, detail, tc.want, tc.detail)
			}
			assertRepoClean(t, dir)
		})
	}
}

func TestSymptomTestsEmptyPreservesDefaultExecutionArgv(t *testing.T) {
	var seen []string
	run := func(_ context.Context, _ string, argv ...string) (string, int, error) {
		seen = append([]string(nil), argv...)
		return "", 0, nil
	}
	runSelected := NewWithRunners((&fakeGit{out: "x_test.go\n", code: 0}).run, run, "").WithSymptomTests(nil)
	if runSelected.symptomTests != nil {
		t.Fatalf("empty selector changed default state: %v", runSelected.symptomTests)
	}
	goTestPasses(context.Background(), run, "/tmp", []string{"./."}, nil)
	want := []string{"go", "test", "-trimpath", "-buildvcs=false", "-count=1", "./."}
	if !reflect.DeepEqual(seen, want) {
		t.Fatalf("default argv=%v, want %v", seen, want)
	}
}

func TestRunSelectedGoTestsAttributesMixedSelectedFailure(t *testing.T) {
	const selectedPass = "{\"Action\":\"run\",\"Package\":\"m\",\"Test\":\"TestSelectedPass\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"m\",\"Test\":\"TestSelectedPass\"}\n"
	const selectedFail = "{\"Action\":\"run\",\"Package\":\"m\",\"Test\":\"TestSelectedFail\"}\n" +
		"{\"Action\":\"fail\",\"Package\":\"m\",\"Test\":\"TestSelectedFail\"}\n"
	const unrelatedFail = "{\"Action\":\"fail\",\"Package\":\"m/unrelated\"}\n"

	for _, tc := range []struct {
		name           string
		out            string
		selectedFailed bool
	}{
		{"one exact selection fails", selectedPass + selectedFail + unrelatedFail, true},
		{"only unrelated package fails", selectedPass + unrelatedFail, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := func(context.Context, string, ...string) (string, int, error) {
				return tc.out, 1, nil
			}
			selectors := []string{"^TestSelectedPass$"}
			if tc.selectedFailed {
				selectors = append(selectors, "^TestSelectedFail$")
			}
			got := runSelectedGoTests(context.Background(), run, t.TempDir(), []string{"./..."}, nil, selectors)
			if !got.matched || got.selectedFailed != tc.selectedFailed {
				t.Fatalf("result=%+v, want matched=true selectedFailed=%v", got, tc.selectedFailed)
			}
		})
	}
}

func TestSymptomSelectedParentFailureMustNameTheSelectedTest(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	writeRepoFile(t, dir, "value.go", "package m\n\nfunc Value() int { return 1 }\n")
	gitIn(t, dir, "add", "value.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent")
	writeRepoFile(t, dir, "value_test.go", `package m
import "testing"
func TestSelected(t *testing.T) { if Value() != 1 { t.Fatal(Value()) } }
`)
	gitIn(t, dir, "add", "value_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "test(m): add selected witness")

	pass := "{\"Action\":\"run\",\"Package\":\"m\",\"Test\":\"TestSelected\"}\n" +
		"{\"Action\":\"pass\",\"Package\":\"m\",\"Test\":\"TestSelected\"}\n"
	tests := []struct {
		name      string
		parentOut string
		want      abi.WitnessOutcome
		detail    string
	}{
		{
			name: "unrelated package failure after selected pass",
			parentOut: pass +
				"{\"Action\":\"fail\",\"Package\":\"m/unrelated\",\"Output\":\"compile failed\"}\n",
			want: abi.WitnessAbstain, detail: "parent selected test outcome obscured by unrelated failure",
		},
		{
			name:      "TestMain failure before selected run",
			parentOut: "{\"Action\":\"fail\",\"Package\":\"m\",\"Output\":\"TestMain failed\"}\n",
			want:      abi.WitnessRefuted, detail: "parent symptom selector matched no executed test",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			exec := func(_ context.Context, _ string, argv ...string) (string, int, error) {
				calls++
				if calls == 1 {
					return pass, 0, nil
				}
				return tc.parentOut, 1, nil
			}
			got, detail := NewWithRunners(gitRunner, exec, dir).
				WithSymptomTests([]string{"^TestSelected$"}).
				ResolveSymptomWithDetail(context.Background(), "HEAD", true)
			if got != tc.want || detail != tc.detail {
				t.Fatalf("outcome=%v detail=%q, want %v %q", got, detail, tc.want, tc.detail)
			}
			if calls != 2 {
				t.Fatalf("selected executor calls=%d, want candidate and parent", calls)
			}
		})
	}
	assertRepoClean(t, dir)
}

func requirePythonAndGit(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	py := pythonBin()
	if _, err := exec.LookPath(py); err != nil {
		t.Skip("python not on PATH")
	}
}

func writeRepoPath(t *testing.T, dir, relPath, body string) {
	t.Helper()
	p := filepath.Join(dir, filepath.FromSlash(relPath))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestSymptomPythonRedThenGreenConfirms builds a real two-commit history of a Python tool:
// the parent has a buggy compute(); the fix corrects it AND adds tools/worktree_doctor_test.py
// that exercises the bug. With FAK_WITNESS_SYMPTOM on, the rung overlays the new test onto the
// parent (red) and runs it at the fix (green) → CONFIRMED.
func TestSymptomPythonRedThenGreenConfirms(t *testing.T) {
	requirePythonAndGit(t)
	dir := newExecutionRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	// Parent: a buggy compute function that returns 0 for negatives (the symptom).
	writeRepoPath(t, dir, "tools/calc.py", "def compute(n):\n    if n > 0:\n        return 1\n    return 0\n")
	gitIn(t, dir, "add", "tools/calc.py")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy compute")

	// Fix: correct compute AND add tools/worktree_doctor_test.py that fails on the parent's source, passes here.
	writeRepoPath(t, dir, "tools/calc.py", "def compute(n):\n    if n > 0:\n        return 1\n    if n < 0:\n        return -1\n    return 0\n")
	writeRepoPath(t, dir, "tools/worktree_doctor_test.py", `import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import calc

class TestCalc(unittest.TestCase):
    def test_negative(self):
        self.assertEqual(calc.compute(-3), -1)

if __name__ == '__main__':
    unittest.main()
`)
	gitIn(t, dir, "add", "tools/calc.py", "tools/worktree_doctor_test.py")
	gitIn(t, dir, "commit", "-q", "-m", "fix(tools): compute returns -1 for negatives")

	if got := NewWithRunner(gitRunner, dir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessConfirmed {
		t.Fatalf("red-then-green python symptom = %v, want confirmed", got)
	}
	assertRepoClean(t, dir)
}

// TestSymptomPythonTautologicalTestRefutes: the fix adds a Python test, but the test passes
// against the parent's source too (it constrains nothing about the bug) → REFUTED.
func TestSymptomPythonTautologicalTestRefutes(t *testing.T) {
	requirePythonAndGit(t)
	dir := newExecutionRepo(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	writeRepoPath(t, dir, "tools/calc.py", "def compute(n):\n    if n > 0:\n        return 1\n    return 0\n")
	gitIn(t, dir, "add", "tools/calc.py")
	gitIn(t, dir, "commit", "-q", "-m", "parent")

	// The fix touches source, but the added test only checks the POSITIVE case, which already
	// passed at the parent — a tautology that does not witness the negative-number bug.
	writeRepoPath(t, dir, "tools/calc.py", "def compute(n):\n    if n > 0:\n        return 1\n    if n < 0:\n        return -1\n    return 0\n")
	writeRepoPath(t, dir, "tools/worktree_doctor_test.py", `import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import calc

class TestCalc(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(calc.compute(3), 1)

if __name__ == '__main__':
    unittest.main()
`)
	gitIn(t, dir, "add", "tools/calc.py", "tools/worktree_doctor_test.py")
	gitIn(t, dir, "commit", "-q", "-m", "fix(tools): compute with tautological test")

	if got := NewWithRunner(gitRunner, dir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessRefuted {
		t.Fatalf("tautological python symptom = %v, want refuted", got)
	}
	assertRepoClean(t, dir)
}

// newGoModuleRepo is newExecutionRepo plus a go.mod so `go test ./...` builds.
func newGoModuleRepo(t *testing.T) string {
	t.Helper()
	dir := newExecutionRepo(t)
	if err := os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module m\n\ngo 1.21\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gitIn(t, dir, "add", "go.mod")
	gitIn(t, dir, "commit", "-q", "-m", "init module")
	return dir
}

// --- sibling-workspace topology (the `use ../fak` scratch-checkout defect) ---------------

// TestSymptomSiblingWorkspace builds a two-module fixture: a parent repo whose committed
// go.work references a SIBLING module through `use ../sibling` (mirroring the private repo's
// `use ../fak`). The scratch checkout must be materialized beside the repo root so that
// `../sibling` still resolves; from the system temp dir it does not, and `go test` fails to
// load the workspace — turning a genuine red-then-green into a false refutation/abstain. The
// test asserts CONFIRMED, which only holds once the checkout preserves the sibling topology.
func TestSymptomSiblingWorkspace(t *testing.T) {
	requireGoAndGit(t)
	ctx := context.Background()
	t.Setenv(SymptomFlagEnv, "1")

	base := t.TempDir()
	siblingDir := filepath.Join(base, "sibling")
	parentDir := filepath.Join(base, "parent")

	initRepo := func(dir string) {
		t.Helper()
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		gitIn(t, dir, "init", "-q")
		gitIn(t, dir, "config", "user.email", "t@t")
		gitIn(t, dir, "config", "user.name", "t")
	}

	// The sibling module. It stays put; the parent's go.work resolves it via `../sibling`.
	initRepo(siblingDir)
	writeRepoFile(t, siblingDir, "go.mod", "module sib\n\ngo 1.21\n")
	writeRepoFile(t, siblingDir, "sib.go", "package sib\n\nfunc Value() int { return 1 }\n")
	gitIn(t, siblingDir, "add", "go.mod", "sib.go")
	gitIn(t, siblingDir, "commit", "-q", "-m", "sibling module")

	// Parent: a committed go.work whose `use ../sibling` escapes the repo root, plus a
	// buggy Sign (the symptom).
	initRepo(parentDir)
	writeRepoFile(t, parentDir, "go.mod", "module parent\n\ngo 1.21\n\nrequire sib v0.0.0\n\nreplace sib => ../sibling\n")
	writeRepoFile(t, parentDir, "go.work", "go 1.21\n\nuse (\n\t.\n\t../sibling\n)\n")
	writeRepoFile(t, parentDir, "sign.go", "package parent\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\treturn 0\n}\n")
	gitIn(t, parentDir, "add", "go.mod", "go.work", "sign.go")
	gitIn(t, parentDir, "commit", "-q", "-m", "parent: buggy Sign + sibling workspace")

	// Fix: correct Sign AND add a test that imports the sibling module (so the workspace
	// topology is load-bearing) and fails on the parent's source.
	writeRepoFile(t, parentDir, "sign.go", "package parent\n\nfunc Sign(n int) int {\n\tif n > 0 {\n\t\treturn 1\n\t}\n\tif n < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n")
	writeRepoFile(t, parentDir, "sign_test.go", "package parent\n\nimport (\n\t\"testing\"\n\n\t\"sib\"\n)\n\nfunc TestSignNegative(t *testing.T) {\n\tif sib.Value() != 1 {\n\t\tt.Fatal(\"sibling module not resolved\")\n\t}\n\tif Sign(-3) != -1 {\n\t\tt.Fatalf(\"Sign(-3)=%d, want -1\", Sign(-3))\n\t}\n}\n")
	gitIn(t, parentDir, "add", "sign.go", "sign_test.go")
	gitIn(t, parentDir, "commit", "-q", "-m", "fix(parent): Sign returns -1 for negatives")

	if got := NewWithRunner(gitRunner, parentDir).Resolve(ctx, nil, "symptom:HEAD"); got != abi.WitnessConfirmed {
		t.Fatalf("sibling-workspace red-then-green symptom = %v, want confirmed (a temp-dir checkout breaks `use ../sibling`)", got)
	}
	assertRepoClean(t, parentDir)
}

// TestWorkspaceNeedsSiblingTopology is the focused unit test for the topology probe: a
// committed go.work that escapes the repo root via `..`/`../x` is a sibling topology; a
// self-contained or absent go.work is not.
func TestWorkspaceNeedsSiblingTopology(t *testing.T) {
	requireGoAndGit(t)

	t.Run("sibling", func(t *testing.T) {
		dir := newExecutionRepo(t)
		writeRepoFile(t, dir, "go.work", "go 1.21\n\nuse (\n\t.\n\t../x\n)\n")
		gitIn(t, dir, "add", "go.work")
		gitIn(t, dir, "commit", "-q", "-m", "sibling workspace")
		if !NewExecutionVerifier(dir).workspaceNeedsSiblingTopology(context.Background(), "HEAD") {
			t.Fatalf("go.work `use ../x` = false, want true")
		}
	})

	t.Run("local-only", func(t *testing.T) {
		dir := newExecutionRepo(t)
		writeRepoFile(t, dir, "go.work", "go 1.21\n\nuse .\n")
		gitIn(t, dir, "add", "go.work")
		gitIn(t, dir, "commit", "-q", "-m", "local workspace")
		if NewExecutionVerifier(dir).workspaceNeedsSiblingTopology(context.Background(), "HEAD") {
			t.Fatalf("go.work `use .` = true, want false")
		}
	})

	t.Run("absent", func(t *testing.T) {
		dir := newExecutionRepo(t)
		if NewExecutionVerifier(dir).workspaceNeedsSiblingTopology(context.Background(), "HEAD") {
			t.Fatalf("no go.work = true, want false")
		}
	})
}

// fak-test:runtime medium est=3s lane=default
// fak-test:justify Executes the real symptom Go argv against a tiny module; no device work.
func TestSymptomExecForeignPlatformTags(t *testing.T) {
	foreign := "linux"
	if runtime.GOOS == foreign {
		foreign = "windows"
	}
	derived := buildTagsFromTestSources([]string{"//go:build " + foreign + " && symptom_feature\n\npackage fixture\n"})
	tags := mergeTags(derived, []string{"amd64", "symptom_feature"})
	dir := t.TempDir()
	for name, body := range map[string]string{
		"go.mod":           "module symptomfixture\n\ngo 1.26\n",
		"platform_test.go": "//go:build symptom_feature\n\npackage fixture\nimport \"testing\"\nfunc TestPlatformWitness(t *testing.T) {}\n",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	argv := goTestArgvSelected([]string{"."}, tags, "^TestPlatformWitness$")
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOWORK=off", "GOFLAGS=")
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("native symptom argv %v: %v\n%s", argv, err, output)
	}
	for _, tag := range []string{foreign, "amd64"} {
		for _, actual := range tags {
			if actual == tag {
				t.Fatalf("platform constraint forced as feature tag: %s", tag)
			}
		}
	}
	custom := []string{"amd64.v3", "custom_linux", "linux.foo", "purego", "vulkan"}
	if actual := mergeTags(custom, nil); !reflect.DeepEqual(actual, custom) {
		t.Fatalf("custom feature tags changed: %v", actual)
	}
	decoder := json.NewDecoder(bytes.NewReader(output))
	executed := false
	for decoder.More() {
		var event struct{ Action, Test string }
		if err := decoder.Decode(&event); err != nil {
			t.Fatal(err)
		}
		if event.Test == "TestPlatformWitness" && event.Action == "pass" {
			executed = true
		}
	}
	if !executed {
		t.Fatal("custom-tagged symptom test did not execute")
	}
}
