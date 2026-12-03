package witness

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestSymptomImplementationTestFileSeparatesTestMainFromSelectedRegression(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()

	writeRepoFile(t, dir, "main_testmain_test.go", `package m

import "testing"

var testMainReady bool

func TestMain(m *testing.M) {
	testMainReady = false
	m.Run()
}
`)
	gitIn(t, dir, "add", "main_testmain_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy TestMain leaves testMainReady false")

	writeRepoFile(t, dir, "main_testmain_test.go", `package m

import "testing"

var testMainReady bool

func TestMain(m *testing.M) {
	testMainReady = true
	m.Run()
}
`)
	writeRepoFile(t, dir, "main_testmain_empty_test.go", `package m

import "testing"

func TestCompileOnlyStartup(t *testing.T) {
	if !testMainReady {
		t.Fatal("TestMain did not initialize testMainReady")
	}
}
`)
	gitIn(t, dir, "add", "main_testmain_test.go", "main_testmain_empty_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(testinfra): initialize testMainReady in TestMain")

	got, detail := NewWithRunner(gitRunner, dir).
		WithSymptomTests([]string{"^TestCompileOnlyStartup$"}).
		ResolveSymptomWithDetail(ctx, "HEAD", true)
	if got != abi.WitnessConfirmed || detail != "selected symptom test failed at parent and passed at candidate" {
		t.Fatalf("separate TestMain/regression outcome=%v detail=%q, want confirmed parent-red/candidate-green", got, detail)
	}
	assertRepoClean(t, dir)
}

func TestSymptomImplementationTestFileUnselectedSiblingHelperAbstainsAtParentBuild(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()

	writeRepoFile(t, dir, "sign.go", "package m\n\nfunc Sign(n int) int { return 0 }\n")
	gitIn(t, dir, "add", "sign.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: baseline")

	writeRepoFile(t, dir, "helper_test.go", `package m

func candidateOnlyHelper() bool { return true }
`)
	writeRepoFile(t, dir, "regression_test.go", `package m

import "testing"

func TestRegressionUsesSiblingHelper(t *testing.T) {
	if !candidateOnlyHelper() {
		t.Fatal("helper returned false")
	}
}
`)
	gitIn(t, dir, "add", "helper_test.go", "regression_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "test: regression referencing unselected sibling helper")

	got, detail := NewWithRunner(gitRunner, dir).
		WithSymptomTests([]string{"^TestRegressionUsesSiblingHelper$"}).
		ResolveSymptomWithDetail(ctx, "HEAD", true)
	if got != abi.WitnessAbstain || !strings.Contains(detail, "did not build") {
		t.Fatalf("unselected sibling helper outcome=%v detail=%q, want ABSTAIN did not build", got, detail)
	}
	assertRepoClean(t, dir)
}

func TestSymptomImplementationTestFileAutomaticSelectionPreservesOverlay(t *testing.T) {
	requireGoAndGit(t)
	dir := newGoModuleRepo(t)
	ctx := context.Background()

	writeRepoFile(t, dir, "main_testmain_test.go", `package m

import "testing"

var testMainReady bool

func TestMain(m *testing.M) {
	testMainReady = false
	m.Run()
}
`)
	gitIn(t, dir, "add", "main_testmain_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "parent: buggy TestMain")

	writeRepoFile(t, dir, "main_testmain_test.go", `package m

import "testing"

var testMainReady bool

func TestMain(m *testing.M) {
	testMainReady = true
	m.Run()
}
`)
	writeRepoFile(t, dir, "main_testmain_empty_test.go", `package m

import "testing"

func TestCompileOnlyStartup(t *testing.T) {
	if !testMainReady {
		t.Fatal("TestMain did not initialize testMainReady")
	}
}
`)
	gitIn(t, dir, "add", "main_testmain_test.go", "main_testmain_empty_test.go")
	gitIn(t, dir, "commit", "-q", "-m", "fix(testinfra): initialize testMainReady in TestMain")

	// Empty/automatic selection preserves existing all-changed-tests overlay behavior.
	got, detail := NewWithRunner(gitRunner, dir).ResolveSymptomWithDetail(ctx, "HEAD", true)
	if got != abi.WitnessRefuted || detail != "selected symptom test passed at parent" {
		t.Fatalf("automatic selection outcome=%v detail=%q, want refuted parent-passed", got, detail)
	}
	assertRepoClean(t, dir)
}

func TestSymptomImplementationTestFileFilteredHelpersAndCacheBinding(t *testing.T) {
	requireGoAndGit(t)
	t.Setenv(SymptomFlagEnv, "1")
	root := newExecutionRepo(t)
	writeSymptomProofFile(t, root, "go.mod", "module example.test\n\ngo 1.22\n")
	writeSymptomProofFile(t, root, "main_testmain_test.go", `package m

import "testing"

var readyValue int

func TestMain(m *testing.M) {
	readyValue = 0
	if m.Run() != 0 {
		panic("test failed")
	}
}
`)
	gitIn(t, root, "add", "go.mod", "main_testmain_test.go")
	gitIn(t, root, "commit", "-q", "-m", "parent: TestMain sets readyValue=0")
	base := symptomProofHead(t, root)

	commitPair := func(readyVal, msg string) string {
		writeSymptomProofFile(t, root, "main_testmain_test.go", `package m

import "testing"

var readyValue int

func TestMain(m *testing.M) {
	readyValue = `+readyVal+`
	if m.Run() != 0 {
		panic("test failed")
	}
}
`)
		writeSymptomProofFile(t, root, "regression_test.go", `package m

import "testing"

func TestReadyValue(t *testing.T) {
	if readyValue == 0 {
		t.Fatal("readyValue is 0")
	}
}
`)
		gitIn(t, root, "add", "main_testmain_test.go", "regression_test.go")
		gitIn(t, root, "commit", "-q", "-m", msg)
		return symptomProofHead(t, root)
	}

	first := commitPair("1", "fix: set readyValue=1")
	selectors := []string{"^TestReadyValue$"}

	// First run confirms and caches because unselected main_testmain_test.go's "os" import
	// is excluded from symptomChangedTestsCheapCacheEligible via the filtered file list.
	got, detail := resolveSymptomProof(t, root, first, selectors, nil)
	if got != abi.WitnessConfirmed || detail == symptomProofReusedDetail {
		t.Fatalf("first proof = %v %q, want freshly executed confirmation", got, detail)
	}
	// Second run on identical closure reuses the cached proof.
	got, detail = resolveSymptomProof(t, root, first, selectors, nil)
	if got != abi.WitnessConfirmed || detail != symptomProofReusedDetail {
		t.Fatalf("second proof = %v %q, want cache reuse", got, detail)
	}

	// Changing only the unselected TestMain file at candidate changes the candidate closure
	// bytes, so the proof cache key invalidates and re-executes rather than reusing.
	gitIn(t, root, "checkout", "-q", "-b", "changed-testmain", base)
	second := commitPair("2", "fix: set readyValue=2")
	got, detail = resolveSymptomProof(t, root, second, selectors, nil)
	if got != abi.WitnessConfirmed || detail == symptomProofReusedDetail {
		t.Fatalf("changed unselected TestMain = %v %q, want fresh execution (cache invalidated)", got, detail)
	}
	assertRepoClean(t, root)
}
