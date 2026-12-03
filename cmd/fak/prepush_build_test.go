package main

import (
	"archive/tar"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/committedbuildwitness"
)

func TestParseGitNULPaths(t *testing.T) {
	want := []string{" leading.go", "trailing.go ", "line\nbreak.go", "tab\tname.py", "back\\slash.ps1", "雪.go", " \n\t", "raw\xff.go"}
	got, err := parseGitNULPaths(strings.Join(want, "\x00") + "\x00")
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("paths = %q, %v; want %q", got, err, want)
	}
	if got, err := parseGitNULPaths(""); err != nil || len(got) != 0 {
		t.Fatalf("empty output = %q, %v", got, err)
	}
	for _, malformed := range []string{"file.go", "\x00", "file.go\x00\x00", "\x00file.go\x00"} {
		if got, err := parseGitNULPaths(malformed); err == nil || got != nil {
			t.Errorf("malformed output %q = %q, %v", malformed, got, err)
		}
	}
}

// One real Git fixture exercises both callers and the zero-base ls-tree transport.
// It does not run builds, expand archives, or claim non-Go build-input coverage.
func TestGitChangedFilesRangeLossless(t *testing.T) {
	if testing.Short() {
		t.Skip("-short")
	}
	if runtime.GOOS == "windows" {
		t.Skip("fixture uses filenames Windows cannot represent; parser coverage remains portable")
	}
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	repo := t.TempDir()
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "config", "user.name", "test")
	gitFixture(t, repo, "config", "user.email", "test@example.invalid")
	gitFixture(t, repo, "config", "commit.gpgsign", "false")
	gitFixture(t, repo, "config", "core.hooksPath", t.TempDir())
	gitFixture(t, repo, "config", "core.quotePath", "true")
	writeFile(t, repo, "README.md", "unchanged\n")
	gitFixture(t, repo, "add", "--", "README.md")
	gitFixture(t, repo, "commit", "-q", "-m", "base")
	base := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))
	want := []string{" leading.go", "trailing.go ", "line\nbreak.go", "tab\tname.py", "back\\slash.ps1", "雪.go", " \n\t"}
	for _, path := range want {
		writeFile(t, repo, path, "fixture\n")
		gitFixture(t, repo, "add", "--", path)
	}
	gitFixture(t, repo, "commit", "-q", "-m", "odd paths")
	tip := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))
	writeFile(t, repo, "untracked.go", "package ignored\n")
	assertPaths := func(label string, got []string, err error, want []string) {
		t.Helper()
		want = append([]string(nil), want...)
		sort.Strings(want)
		if err != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("%s = %q, %v; want %q", label, got, err, want)
		}
	}
	got, err := gitChangedFilesRange(repo, base, tip)
	assertPaths("all paths", got, err, want)
	got, err = gitChangedGoFilesRange(repo, base, tip)
	assertPaths("prepush .go", got, err, []string{" leading.go", "line\nbreak.go", "雪.go"})
	got, err = popupPushRangeFiles(repo, base)
	assertPaths("popup suffixes", got, err, []string{" leading.go", "line\nbreak.go", "雪.go", "tab\tname.py", "back\\slash.ps1"})
	for _, width := range []int{40, 64} {
		got, err = gitChangedFilesRange(repo, strings.Repeat("0", width), tip)
		assertPaths("new ref", got, err, append(append([]string(nil), want...), "README.md"))
	}
	got, err = gitChangedFilesRange(repo, tip, tip)
	if err != nil || len(got) != 0 {
		t.Fatalf("empty range = %q, %v", got, err)
	}
}

// --- seam-injected unit tests (no git/go needed) ---------------------------------------

// prepushSeamSnapshot captures every overridable seam so a test can restore them.
type prepushSeamSnapshot struct {
	revParse     func(string, string) (string, error)
	resolveBase  func(string) string
	changedFiles func(string, string, string) ([]string, error)
	extractTip   func(string, string) (string, error)
	listGraph    func(string) (map[string]string, map[string][]string, int, error)
	listTestOnly func(string, []string) map[string]bool
	build        func(string, []string) (string, bool)
	now          func() time.Time
}

func snapshotPrepushSeams() prepushSeamSnapshot {
	return prepushSeamSnapshot{
		revParse:     prepushRevParse,
		resolveBase:  prepushResolveBase,
		changedFiles: prepushChangedFiles,
		extractTip:   prepushExtractTip,
		listGraph:    prepushListGraph,
		listTestOnly: prepushListTestOnly,
		build:        prepushBuild,
		now:          prepushNow,
	}
}

func (s prepushSeamSnapshot) restore() {
	prepushRevParse = s.revParse
	prepushResolveBase = s.resolveBase
	prepushChangedFiles = s.changedFiles
	prepushExtractTip = s.extractTip
	prepushListGraph = s.listGraph
	prepushListTestOnly = s.listTestOnly
	prepushBuild = s.build
	prepushNow = s.now
}

// setupHappyPrepushSeams wires a green, one-package-change happy path. Individual tests
// override a single seam to exercise one branch.
func setupHappyPrepushSeams(t *testing.T) {
	t.Helper()
	// Keep the mocked build in the supported, Go-only receipt-reuse envelope.
	t.Setenv("CGO_ENABLED", "0")
	t.Setenv("GOWORK", "off")
	t.Setenv("GO111MODULE", "on")
	t.Setenv("GOENV", "off")
	t.Setenv("GOFLAGS", "")
	snap := snapshotPrepushSeams()
	t.Cleanup(snap.restore)
	prepushRevParse = func(string, string) (string, error) { return "deadbeefcafef00dfeed", nil }
	prepushResolveBase = func(string) string { return "origin/main" }
	prepushChangedFiles = func(string, string, string) ([]string, error) { return []string{"internal/q/q.go"}, nil }
	prepushExtractTip = func(string, string) (string, error) { return t.TempDir(), nil }
	prepushListGraph = func(string) (map[string]string, map[string][]string, int, error) {
		// pkg q changed; pkg p imports q — so an edit to q must select p too.
		return map[string]string{"internal/q/q.go": "mod/q"},
			map[string][]string{"mod/p": {"mod/q"}}, 2, nil
	}
	prepushListTestOnly = func(string, []string) map[string]bool { return nil }
	prepushBuild = func(string, []string) (string, bool) { return "", true }
	prepushNow = time.Now
}

func TestEvaluatePrePushBuildOK(t *testing.T) {
	setupHappyPrepushSeams(t)
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 0 || res.Verdict != "OK" || !res.OK {
		t.Fatalf("want OK/exit0, got verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
	// pkg p (importer of the changed q) must be in the built set — the closure that catches
	// the cross-package break.
	if !contains(res.SelectedPackages, "mod/p") || !contains(res.SelectedPackages, "mod/q") {
		t.Fatalf("selected packages missing importer closure: %v", res.SelectedPackages)
	}
}

func TestEvaluatePrePushBuildWouldNotCompile(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushBuild = func(string, []string) (string, bool) {
		return "internal/p/p.go:7:9: undefined: q.X", false
	}
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" || res.OK {
		t.Fatalf("want TRUNK_WOULD_NOT_COMPILE/exit1, got verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
	if res.Reason != "TRUNK_WOULD_NOT_COMPILE" || !strings.Contains(res.Detail, "undefined: q.X") {
		t.Fatalf("reason/detail not propagated: reason=%q detail=%q", res.Reason, res.Detail)
	}
}

func TestEvaluatePrePushBuildNoChangeIsNoop(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushChangedFiles = func(string, string, string) ([]string, error) { return nil, nil }
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 0 || res.Verdict != "NOOP" || !res.OK {
		t.Fatalf("want NOOP/exit0, got verdict=%s code=%d", res.Verdict, code)
	}
}

func TestEvaluatePrePushBuildEmptySelectionIsNoop(t *testing.T) {
	setupHappyPrepushSeams(t)
	// A changed .go file that maps to no package in the pushed tip (e.g. only-deletion).
	prepushListGraph = func(string) (map[string]string, map[string][]string, int, error) {
		return map[string]string{}, map[string][]string{}, 1, nil
	}
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 0 || res.Verdict != "NOOP" {
		t.Fatalf("want NOOP/exit0 for empty selection, got verdict=%s code=%d", res.Verdict, code)
	}
}

func TestEvaluatePrePushBuildOmitsProvenTestOnlyPackage(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushListGraph = func(string) (map[string]string, map[string][]string, int, error) {
		return map[string]string{"tools/probe/probe_test.go": "mod/tools/probe"},
			map[string][]string{}, 1, nil
	}
	prepushChangedFiles = func(string, string, string) ([]string, error) {
		return []string{"tools/probe/probe_test.go"}, nil
	}
	prepushListTestOnly = func(_ string, packages []string) map[string]bool {
		if len(packages) != 1 || packages[0] != "mod/tools/probe" {
			t.Fatalf("classifier received %v, want the selected test-only package", packages)
		}
		return map[string]bool{"mod/tools/probe": true}
	}
	prepushBuild = func(string, []string) (string, bool) {
		t.Fatal("go build must not receive a package proven to contain only tests")
		return "", false
	}

	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 0 || res.Verdict != "NOOP" || !res.OK {
		t.Fatalf("test-only delta must be a compile NOOP: verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
	if !contains(res.ChangedPackages, "mod/tools/probe") || len(res.SelectedPackages) != 0 {
		t.Fatalf("changed package must remain visible while build selection is empty: changed=%v selected=%v", res.ChangedPackages, res.SelectedPackages)
	}
}

func TestEvaluatePrePushBuildKeepsProductionImporter(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushListTestOnly = func(string, []string) map[string]bool {
		return map[string]bool{"mod/q": true}
	}
	prepushBuild = func(_ string, packages []string) (string, bool) {
		if len(packages) != 1 || packages[0] != "mod/p" {
			t.Fatalf("build received %v, want only production importer mod/p", packages)
		}
		return "", true
	}

	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 0 || res.Verdict != "OK" || !res.OK {
		t.Fatalf("production importer must still build: verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
	if len(res.SelectedPackages) != 1 || res.SelectedPackages[0] != "mod/p" {
		t.Fatalf("selected packages = %v, want [mod/p]", res.SelectedPackages)
	}
}

func TestEvaluatePrePushBuildUnknownPackageStaysFailSafe(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushListTestOnly = func(string, []string) map[string]bool { return nil }
	prepushBuild = func(_ string, packages []string) (string, bool) {
		if !contains(packages, "mod/q") {
			t.Fatalf("unclassified package was removed from compile admission: %v", packages)
		}
		return "no required module provides package mod/q", false
	}

	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" || res.OK {
		t.Fatalf("unclassified load failure must block: verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
}

func TestListTestOnlyPackagesUsesExactGoMetadata(t *testing.T) {
	root := t.TempDir()
	writePrepushFixtureFile(t, filepath.Join(root, "go.mod"), "module testonlyfixture\n\ngo 1.26\n")
	writePrepushFixtureFile(t, filepath.Join(root, "only", "only_test.go"), "package only\n\nimport \"testing\"\n\nfunc TestOnly(t *testing.T) {}\n")
	writePrepushFixtureFile(t, filepath.Join(root, "real", "real.go"), "package real\n")

	got := listTestOnlyPackages(root, []string{"testonlyfixture/only", "testonlyfixture/real", "testonlyfixture/missing"})
	if !got["testonlyfixture/only"] {
		t.Fatalf("test-only package not classified: %v", got)
	}
	if got["testonlyfixture/real"] || got["testonlyfixture/missing"] {
		t.Fatalf("production or unreported package classified test-only: %v", got)
	}
}

func TestParseTestOnlyPackagesRetainsEveryUnprovenShape(t *testing.T) {
	tests := []struct {
		name string
		json string
	}{
		{name: "unknown", json: `{"ImportPath":"mod/unknown"}`},
		{name: "production go", json: `{"ImportPath":"mod/unknown","GoFiles":["real.go"],"TestGoFiles":["real_test.go"]}`},
		{name: "production cgo", json: `{"ImportPath":"mod/unknown","CgoFiles":["real.go"],"XTestGoFiles":["real_test.go"]}`},
		{name: "ignored only", json: `{"ImportPath":"mod/unknown","IgnoredGoFiles":["platform.go"]}`},
		{name: "malformed", json: `{"ImportPath":"mod/unknown","GoFiles":"not-an-array","TestGoFiles":["real_test.go"]}`},
		{name: "different package", json: `{"ImportPath":"mod/not-selected","TestGoFiles":["only_test.go"]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := parseTestOnlyPackages(strings.NewReader(tt.json), []string{"mod/unknown"})
			if got["mod/unknown"] {
				t.Fatalf("unproven package was classified test-only: %v", got)
			}
		})
	}

	got := parseTestOnlyPackages(strings.NewReader(
		`{"ImportPath":"mod/only","TestGoFiles":["only_test.go"]}`),
		[]string{"mod/only", "mod/unlisted"})
	if !got["mod/only"] {
		t.Fatalf("exact positively proven test-only package not classified: %v", got)
	}
	if got["mod/unlisted"] {
		t.Fatalf("package absent from metadata must stay selected: %v", got)
	}
}

func TestGoBuildPackageArgsAddsExactlyOneTrimpathBeforePackages(t *testing.T) {
	packages := []string{"example.com/mod/a", "example.com/mod/b", "./cmd/..."}
	got := goBuildPackageArgs(packages)
	want := []string{"build", "-trimpath", "-buildvcs=false", "example.com/mod/a", "example.com/mod/b", "./cmd/..."}

	if strings.Join(got, "\x00") != strings.Join(want, "\x00") {
		t.Fatalf("go build argv = %q, want %q", got, want)
	}
	var trimpaths int
	for _, arg := range got {
		if arg == "-trimpath" {
			trimpaths++
		}
	}
	if trimpaths != 1 {
		t.Fatalf("go build argv contains %d -trimpath arguments, want exactly one: %q", trimpaths, got)
	}
}

func writePrepushFixtureFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestEvaluatePrePushBuildLatencyIsAdvisoryNotBlock(t *testing.T) {
	setupHappyPrepushSeams(t)
	// Advance the clock across the build so elapsed exceeds the budget, but the build is GREEN.
	var calls int
	base := time.Unix(1_700_000_000, 0)
	prepushNow = func() time.Time {
		calls++
		switch calls {
		case 1, 2, 3, 4, 5:
			return base
		default:
			return base.Add(90 * time.Second)
		}
	}
	res, code := evaluatePrePushBuild("/repo", "", 60*time.Second, false)
	if code != 0 || res.Verdict != "GATE_LATENCY_REGRESSION" || !res.OK {
		t.Fatalf("a slow-but-green build must advise not block: verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
}

func TestEvaluatePrePushBuildCouldNotRunFailsOpen(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushListGraph = func(string) (map[string]string, map[string][]string, int, error) {
		return nil, nil, 0, os.ErrNotExist
	}
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 2 || res.Verdict != "COULD_NOT_RUN" {
		t.Fatalf("a could-not-run gate must fail open (exit 2): verdict=%s code=%d", res.Verdict, code)
	}
}

func TestEvaluatePrePushBuildRevParseFailureFailsOpen(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushRevParse = func(string, string) (string, error) { return "", os.ErrNotExist }
	_, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 2 {
		t.Fatalf("HEAD-unresolvable must fail open (exit 2), got code=%d", code)
	}
}

// TestEvaluatePrePushBuildArchiveStallFailsOpen pins the #3432 contract at the gate level: when
// materializing the tip cannot complete (a timed-out / wedged `git archive`), the gate must FAIL
// OPEN (COULD_NOT_RUN, exit 2 → push allowed), never block and never hang. The archive itself is
// bounded by prepushArchiveTimeout (see TestExtractArchiveHonorsDeadline); here we assert the
// verdict the shell sees once that bound trips.
func TestEvaluatePrePushBuildArchiveStallFailsOpen(t *testing.T) {
	setupHappyPrepushSeams(t)
	prepushExtractTip = func(string, string) (string, error) {
		return "", fmt.Errorf("archive timed out after 2m0s (failing open): %w", context.DeadlineExceeded)
	}
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 2 || res.Verdict != "COULD_NOT_RUN" || res.OK {
		t.Fatalf("a wedged/timed-out archive must fail open (exit 2, push allowed): verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
}

// --- #3618 pre-existing-red attribution -------------------------------------------------

func TestFailingPackagesFromBuild(t *testing.T) {
	out := "# mod/p\ninternal/p/p.go:7:9: undefined: q.X\ninternal/p/p.go:8:1: too many errors\n" +
		"# mod/r\nr.go:1:1: undefined: Z\n" +
		"no required module provides package mod/missing\n" // load error: no `# ` header → not a compile failure
	got := failingPackagesFromBuild(out)
	if len(got) != 2 || got[0] != "mod/p" || got[1] != "mod/r" {
		t.Fatalf("failingPackagesFromBuild = %v, want [mod/p mod/r] (load-error line excluded)", got)
	}
	if len(failingPackagesFromBuild("")) != 0 {
		t.Errorf("empty build output must yield no failing packages")
	}
}

// setTipFailureSeams wires the happy seams to a tip cone build that fails with a `# pkg` compile
// header for each package in tipFail, and a per-package BASE build where baseGreen[pkg]==true means
// the package builds cleanly at the base (a regression this push introduced) and otherwise it fails
// at the base WITH a compile header (a peer's pre-existing red). The tip cone build is the multi-
// package call; base builds are single-package.
func setTipFailureSeams(t *testing.T, tipFail []string, baseGreen map[string]bool) {
	t.Helper()
	setupHappyPrepushSeams(t)
	var tipDetail strings.Builder
	for _, p := range tipFail {
		fmt.Fprintf(&tipDetail, "# %s\nx.go:1:1: undefined: Y\n", p)
	}
	prepushBuild = func(dir string, pkgs []string) (string, bool) {
		if len(pkgs) != 1 { // the tip cone build (SelectedPackages: mod/p + mod/q)
			return tipDetail.String(), false
		}
		if baseGreen[pkgs[0]] {
			return "", true // green at base → this push regressed it
		}
		return fmt.Sprintf("# %s\nx.go:1:1: undefined: Y\n", pkgs[0]), false // compile-red at base → pre-existing
	}
}

func TestEvaluatePrePushBuildPeerRedIsAlreadyRed(t *testing.T) {
	// Acceptance #3618: the tip is red purely from a peer package (mod/p, red at BOTH tip and
	// base) and this push's delta compiles atop the base → PASS, not TRUNK_WOULD_NOT_COMPILE.
	setTipFailureSeams(t, []string{"mod/p"}, map[string]bool{})
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 0 || res.Verdict != "TRUNK_ALREADY_RED" || !res.OK {
		t.Fatalf("a peer-red tip with a clean delta must PASS: verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
	if !contains(res.PreExistingRed, "mod/p") || len(res.Regressions) != 0 {
		t.Fatalf("attribution wrong: preExisting=%v regressions=%v", res.PreExistingRed, res.Regressions)
	}
	if res.BaseSha == "" { // Acceptance #3618: --json reports the baseline sha it built against.
		t.Fatalf("the baseline sha built against must be reported")
	}
}

func TestEvaluatePrePushBuildDeltaRegressionStillBlocks(t *testing.T) {
	// Acceptance #3618: a delta that genuinely reds the base (mod/p builds at base, fails at tip)
	// still returns TRUNK_WOULD_NOT_COMPILE.
	setTipFailureSeams(t, []string{"mod/p"}, map[string]bool{"mod/p": true})
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" || res.OK {
		t.Fatalf("a delta that reds the base must still block: verdict=%s code=%d ok=%v", res.Verdict, code, res.OK)
	}
	if !contains(res.Regressions, "mod/p") {
		t.Fatalf("mod/p should be attributed as this push's regression: %v", res.Regressions)
	}
}

func TestEvaluatePrePushBuildMixedRegressionAndPreExistingBlocks(t *testing.T) {
	// A real regression (mod/q, green at base) mixed with a pre-existing peer red (mod/p) still
	// blocks — any regression wins — but both are attributed for the operator.
	setTipFailureSeams(t, []string{"mod/p", "mod/q"}, map[string]bool{"mod/q": true})
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" {
		t.Fatalf("a mixed failure with a real regression must block: verdict=%s code=%d", res.Verdict, code)
	}
	if !contains(res.Regressions, "mod/q") || !contains(res.PreExistingRed, "mod/p") {
		t.Fatalf("mixed attribution wrong: regressions=%v preExisting=%v", res.Regressions, res.PreExistingRed)
	}
}

func TestEvaluatePrePushBuildBaseLoadErrorIsFailSafeRegression(t *testing.T) {
	// mod/p fails at the tip; at the base it fails WITHOUT a compile header (an absent/new package
	// or a load error). Triviality of the pre-existing claim cannot be PROVEN → fail-safe to a block.
	setupHappyPrepushSeams(t)
	prepushBuild = func(dir string, pkgs []string) (string, bool) {
		if len(pkgs) != 1 {
			return "# mod/p\np.go:1:1: undefined: Y\n", false
		}
		return "no required module provides package mod/p", false // no `# ` header
	}
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" {
		t.Fatalf("an unprovable base red must fail safe to a block: verdict=%s code=%d", res.Verdict, code)
	}
	if !contains(res.Regressions, "mod/p") || len(res.PreExistingRed) != 0 {
		t.Fatalf("fail-safe: an unprovable base red is this push's regression: reg=%v pre=%v", res.Regressions, res.PreExistingRed)
	}
}

func TestEvaluatePrePushBuildBaselineToleranceOffIsLegacy(t *testing.T) {
	// With the tolerance disarmed, the pre-#3618 whole-tip verdict stands and no base attribution runs.
	setTipFailureSeams(t, []string{"mod/p"}, map[string]bool{}) // would be TRUNK_ALREADY_RED if armed
	const baseSHA, tipSHA = "1111111111111111111111111111111111111111", "2222222222222222222222222222222222222222"
	prepushRevParse = func(_ string, ref string) (string, error) {
		if ref == "origin/main" {
			return baseSHA, nil
		}
		return tipSHA, nil
	}
	var extracted []string
	prepushExtractTip = func(_ string, ref string) (string, error) {
		extracted = append(extracted, ref)
		return t.TempDir(), nil
	}
	old := prepushBaselineTolerance
	prepushBaselineTolerance = false
	t.Cleanup(func() { prepushBaselineTolerance = old })
	res, code := evaluatePrePushBuild("/repo", "", time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" {
		t.Fatalf("with tolerance off the legacy whole-tip verdict must stand: verdict=%s code=%d", res.Verdict, code)
	}
	if res.BaseSha != baseSHA {
		t.Fatalf("tolerance off discarded the immutable admission range: base=%q want=%q", res.BaseSha, baseSHA)
	}
	if len(extracted) != 1 || extracted[0] != tipSHA || len(res.PreExistingRed) != 0 || len(res.Regressions) != 0 {
		t.Fatalf("tolerance off performed baseline attribution: extracted=%q pre=%v regressions=%v", extracted, res.PreExistingRed, res.Regressions)
	}
}

func contains(xs []string, want string) bool {
	for _, x := range xs {
		if x == want {
			return true
		}
	}
	return false
}

// --- fixture-repo integration test: a real commit that breaks an importer ---------------

// TestPrePushBuildFixtureCatchesImporterBreak builds a throwaway two-package git repo where a
// commit removes an exported symbol its importer still calls (the #1338 shape), and asserts the
// gate — run end-to-end through the REAL seams against the archived committed tip — refuses it.
func TestPrePushBuildFixtureCatchesImporterBreak(t *testing.T) {
	if testing.Short() {
		t.Skip("integration: needs git+go")
	}
	// No `tar` here: the gate now untars in-process (the #3432 fix), so the fixture needs only
	// git + go — and is no longer hostage to which tar flavor is first on PATH.
	for _, tool := range []string{"git", "go"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s not on PATH: %v", tool, err)
		}
	}
	repo := t.TempDir()
	writeFile(t, repo, "go.mod", "module fakgatefix\n\ngo 1.21\n")
	writeFile(t, repo, "a/a.go", "package a\n\n// X is called by package b.\nfunc X() int { return 1 }\n")
	writeFile(t, repo, "b/b.go", "package b\n\nimport \"fakgatefix/a\"\n\n// Y depends on a.X.\nfunc Y() int { return a.X() }\n")
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "config", "user.email", "t@t")
	gitFixture(t, repo, "config", "user.name", "t")
	gitFixture(t, repo, "add", ".")
	gitFixture(t, repo, "commit", "-q", "-m", "base: green two-package module")
	baseSha := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))

	// Green control: an additive commit to a (new symbol) must still build.
	writeFile(t, repo, "a/a.go", "package a\n\nfunc X() int { return 1 }\n\n// W is additive; harmless.\nfunc W() int { return 2 }\n")
	gitFixture(t, repo, "add", "a/a.go")
	gitFixture(t, repo, "commit", "-q", "-m", "feat(a): additive W")
	res, code := evaluatePrePushBuild(repo, baseSha, time.Minute, false)
	if code != 0 || res.Verdict != "OK" {
		t.Fatalf("additive green change must pass: verdict=%s code=%d detail=%q", res.Verdict, code, res.Detail)
	}
	if !contains(res.SelectedPackages, "fakgatefix/b") {
		t.Fatalf("importer fakgatefix/b should be in the built closure, got %v", res.SelectedPackages)
	}

	// The break: remove X from a WITHOUT touching b (which still calls a.X).
	base2 := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))
	writeFile(t, repo, "a/a.go", "package a\n\n// X removed — b still calls it.\nfunc W() int { return 2 }\n")
	gitFixture(t, repo, "add", "a/a.go")
	gitFixture(t, repo, "commit", "-q", "-m", "refactor(a): drop X")
	res, code = evaluatePrePushBuild(repo, base2, time.Minute, false)
	if code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" {
		t.Fatalf("removing an imported symbol must be caught: verdict=%s code=%d", res.Verdict, code)
	}
	if !strings.Contains(res.Detail, "undefined") || !strings.Contains(res.Detail, "X") {
		t.Fatalf("compiler detail should name the undefined symbol, got %q", res.Detail)
	}

	// NOOP control: a docs-only commit adds no Go delta.
	base3 := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))
	writeFile(t, repo, "a/a.go", "package a\n\nfunc W() int { return 2 }\n") // restore green first
	gitFixture(t, repo, "add", "a/a.go")
	gitFixture(t, repo, "commit", "-q", "-m", "fix(a): green")
	base4 := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))
	writeFile(t, repo, "README.md", "# fixture\n")
	gitFixture(t, repo, "add", "README.md")
	gitFixture(t, repo, "commit", "-q", "-m", "docs: readme")
	_ = base3
	res, code = evaluatePrePushBuild(repo, base4, time.Minute, false)
	if code != 0 || res.Verdict != "NOOP" {
		t.Fatalf("docs-only push must be NOOP, got verdict=%s code=%d", res.Verdict, code)
	}
}

// TestExtractArchiveHonorsDeadline witnesses two #3432 properties end-to-end with a real git
// repository: (1) a live context snapshots the committed tip in-process to disk (a nested dir proves
// recursion); (2) an ALREADY-EXPIRED deadline makes extract RETURN promptly rather than hang. The
// complementary case — the deadline stopping a producer that is already RUNNING and stalled
// mid-stream — is witnessed by TestExtractArchiveDeadlineKillsRunningProducer. Needs only git (no
// external tar), so it does not depend on which tar flavor is first on PATH.
func TestExtractArchiveHonorsDeadline(t *testing.T) {
	if testing.Short() {
		t.Skip("integration: needs git")
	}
	if _, err := exec.LookPath("git"); err != nil {
		t.Skipf("git not on PATH: %v", err)
	}
	repo := t.TempDir()
	writeFile(t, repo, "f.txt", "hello\n")
	writeFile(t, repo, "sub/dir/g.txt", "nested\n")
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "config", "user.email", "t@t")
	gitFixture(t, repo, "config", "user.name", "t")
	gitFixture(t, repo, "add", ".")
	gitFixture(t, repo, "commit", "-q", "-m", "seed")
	sha := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))

	// Happy path: a live context extracts the committed tip (top-level + nested) to disk.
	dir := t.TempDir()
	if err := extractArchive(context.Background(), repo, sha, dir); err != nil {
		t.Fatalf("live extract failed: %v", err)
	}
	for _, rel := range []string{"f.txt", "sub/dir/g.txt"} {
		if _, err := os.Stat(filepath.Join(dir, filepath.FromSlash(rel))); err != nil {
			t.Fatalf("archived file %s missing after extract: %v", rel, err)
		}
	}

	// No-wedge: an already-expired deadline makes extract RETURN promptly. A generous watchdog fails
	// loudly if it ever hangs. The running-producer case is covered by
	// TestExtractArchiveDeadlineKillsRunningProducer.
	ctx, cancel := context.WithDeadline(context.Background(), time.Unix(1, 0))
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- extractArchive(ctx, repo, sha, t.TempDir()) }()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("expired-deadline extract must return an error, got nil")
		}
	case <-time.After(30 * time.Second):
		t.Fatal("extractArchive hung past an expired deadline — the #3432 wedge is not fixed")
	}
}

// TestUntarIntoRoundTripAndTraversal exercises the in-process untar (no git/tar needed): a
// hand-built tar stream with a dir + regular file round-trips to disk, and a `../` entry is
// refused so the build gate can never write outside its throwaway dir.
func TestUntarIntoRoundTripAndTraversal(t *testing.T) {
	dir := t.TempDir()
	var buf strings.Builder
	tw := tar.NewWriter(&buf)
	if err := tw.WriteHeader(&tar.Header{Name: "pkg/", Typeflag: tar.TypeDir, Mode: 0o755}); err != nil {
		t.Fatal(err)
	}
	body := []byte("package pkg\n")
	if err := tw.WriteHeader(&tar.Header{Name: "pkg/a.go", Typeflag: tar.TypeReg, Mode: 0o644, Size: int64(len(body))}); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(body); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := untarInto(strings.NewReader(buf.String()), dir); err != nil {
		t.Fatalf("untarInto round-trip failed: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "pkg", "a.go"))
	if err != nil || string(got) != string(body) {
		t.Fatalf("extracted file mismatch: err=%v got=%q", err, got)
	}

	// A traversal entry must be refused, not written above the root.
	var evil strings.Builder
	ew := tar.NewWriter(&evil)
	payload := []byte("x")
	if err := ew.WriteHeader(&tar.Header{Name: "../escape.txt", Typeflag: tar.TypeReg, Mode: 0o644, Size: int64(len(payload))}); err != nil {
		t.Fatal(err)
	}
	_, _ = ew.Write(payload)
	_ = ew.Close()
	if err := untarInto(strings.NewReader(evil.String()), dir); err == nil {
		t.Fatal("untarInto must refuse a ../ traversal entry")
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(dir), "escape.txt")); err == nil {
		t.Fatal("traversal entry escaped the extraction root")
	}
}

// withStubProducer swaps the archive producer for an in-process stub that writes a stream prefix and
// then stalls, modelling the #3432 condition — a LIVE producer that never finishes — without a
// subprocess. Modes: "garbage" writes bytes that are not a tar header; "valid-partial" writes a
// complete dir and file with no end-of-archive marker; "ignores-ctx" is valid-partial but stalls
// past cancellation, so only the consumer-side close can bound it.
func withStubProducer(t *testing.T, mode string) {
	t.Helper()
	old := prepushArchiveWriter
	release := make(chan struct{})
	t.Cleanup(func() {
		close(release)
		prepushArchiveWriter = old
	})
	prepushArchiveWriter = func(ctx context.Context, r, sha string, w io.Writer, _ ...string) error {
		switch mode {
		case "garbage":
			if _, err := w.Write(bytes.Repeat([]byte{'A'}, 4096)); err != nil {
				return err
			}
			<-ctx.Done()
			return ctx.Err()
		case "valid-partial", "ignores-ctx":
			tw := tar.NewWriter(w)
			if err := tw.WriteHeader(&tar.Header{Name: "pkg/", Typeflag: tar.TypeDir, Mode: 0o755}); err != nil {
				return err
			}
			body := []byte("package pkg\n")
			if err := tw.WriteHeader(&tar.Header{Name: "pkg/a.go", Typeflag: tar.TypeReg, Mode: 0o644, Size: int64(len(body))}); err != nil {
				return err
			}
			if _, err := tw.Write(body); err != nil {
				return err
			}
			if err := tw.Flush(); err != nil {
				return err
			}
			if mode == "ignores-ctx" {
				<-release
				return nil
			}
			<-ctx.Done()
			return ctx.Err()
		}
		return nil
	}
}

// TestExtractArchiveKillsProducerOnUntarError witnesses the stop-on-untar-error branch: a LIVE
// producer emits an unparseable stream, so untarInto errors while the producer is still running;
// extractArchive must stop it and return bounded rather than wait on a producer parked on a write
// nobody will read. Long deadline, so ctx.Err()==nil isolates the untar-error branch. The watchdog
// fails loudly if the stop regresses.
func TestExtractArchiveKillsProducerOnUntarError(t *testing.T) {
	withStubProducer(t, "garbage")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- extractArchive(ctx, "x", "y", t.TempDir()) }()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("a garbage stream must yield an error, got nil")
		}
		if errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expected an untar error, not a timeout: %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("extractArchive hung — a live producer was NOT killed after an untar error (#3432 regression)")
	}
}

// TestExtractArchiveDeadlineBoundsCtxIgnoringProducer witnesses that a producer which ignores its
// context cannot hold the deadline: the consumer closes the read side when ctx expires, so untarInto
// unblocks and extractArchive returns a bounded timeout error.
func TestExtractArchiveDeadlineBoundsCtxIgnoringProducer(t *testing.T) {
	withStubProducer(t, "ignores-ctx")
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- extractArchive(ctx, "x", "y", t.TempDir()) }()
	select {
	case err := <-done:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expected a deadline error from a ctx-ignoring producer, got: %v", err)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("extractArchive hung past its deadline behind a ctx-ignoring producer")
	}
}

// TestExtractArchiveKeepsExportIgnoredPaths guards why the snapshot reads through committedtree.
// A .gitattributes export-ignore row strips a path from `git archive`, which would leave the build
// gate compiling a tree that differs from the pushed one; the snapshot must still carry it.
func TestExtractArchiveKeepsExportIgnoredPaths(t *testing.T) {
	if testing.Short() {
		t.Skip("integration: needs git")
	}
	if _, err := exec.LookPath("git"); err != nil {
		t.Skipf("git not on PATH: %v", err)
	}
	repo := t.TempDir()
	writeFile(t, repo, ".gitattributes", "secret.txt export-ignore\npkg/hidden/* export-ignore\n")
	writeFile(t, repo, "keep.go", "package keep\n")
	writeFile(t, repo, "secret.txt", "hidden\n")
	writeFile(t, repo, "pkg/hidden/h.go", "package hidden\n")
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "config", "user.email", "t@t")
	gitFixture(t, repo, "config", "user.name", "t")
	gitFixture(t, repo, "add", ".")
	gitFixture(t, repo, "commit", "-q", "-m", "seed")
	sha := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))

	archived, err := exec.Command("git", "-C", repo, "archive", "--format=tar", sha).Output()
	if err != nil {
		t.Fatalf("git archive: %v", err)
	}
	for _, name := range tarEntryNames(t, archived) {
		if name == "secret.txt" || name == "pkg/hidden/h.go" {
			t.Fatalf("premise broken: git archive kept export-ignored %s", name)
		}
	}

	dir := t.TempDir()
	if err := extractArchive(context.Background(), repo, sha, dir); err != nil {
		t.Fatalf("extract failed: %v", err)
	}
	for _, rel := range []string{"keep.go", "secret.txt", "pkg/hidden/h.go"} {
		if _, err := os.Stat(filepath.Join(dir, filepath.FromSlash(rel))); err != nil {
			t.Errorf("snapshot dropped %s: %v", rel, err)
		}
	}
}

// tarEntryNames lists the entry names of a tar stream.
func tarEntryNames(t *testing.T, data []byte) []string {
	t.Helper()
	var names []string
	tr := tar.NewReader(bytes.NewReader(data))
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			return names
		}
		if err != nil {
			t.Fatalf("read tar: %v", err)
		}
		names = append(names, hdr.Name)
	}
}

// TestExtractArchiveDeadlineKillsRunningProducer witnesses the ctx.Err() timeout branch with a
// RUNNING producer — the property TestExtractArchiveHonorsDeadline cannot reach (an already-expired
// ctx is seen before any stream starts). The producer streams a valid partial archive then stalls;
// the deadline fires while untarInto is blocked on the next header; the producer is canceled and
// extractArchive returns a bounded timeout error.
func TestExtractArchiveDeadlineKillsRunningProducer(t *testing.T) {
	withStubProducer(t, "valid-partial")
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	done := make(chan error, 1)
	start := time.Now()
	go func() { done <- extractArchive(ctx, "x", "y", t.TempDir()) }()
	select {
	case err := <-done:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expected a deadline error from a stalled running producer, got: %v", err)
		}
		if el := time.Since(start); el > 20*time.Second {
			t.Fatalf("returned but took %s — too slow to have been the deadline", el)
		}
	case <-time.After(30 * time.Second):
		t.Fatal("extractArchive hung past its deadline with a running producer — the #3432 wedge is NOT fixed")
	}
}

// TestSafeArchiveJoinRefusesEscapes pins the traversal guard: absolute, bare `..`, `..`-climbing,
// and (on Windows) volume-relative names are refused, while clean repo-relative names resolve under
// root. Covers the IsAbs, VolumeName, and `..` arms that the round-trip test's single `../` case did
// not.
func TestSafeArchiveJoinRefusesEscapes(t *testing.T) {
	root := filepath.Join(t.TempDir(), "root")
	refuse := []string{"../escape.txt", "..", "a/../../b", "pkg/../../../etc/passwd"}
	if os.PathSeparator == '\\' { // Windows volume-relative names only exist on Windows
		refuse = append(refuse, `C:..\..\Windows\System32\evil.go`, `C:foo`, `\\server\share\x`)
	}
	for _, name := range refuse {
		if _, err := safeArchiveJoin(root, name); err == nil {
			t.Errorf("safeArchiveJoin must refuse %q, but it was accepted", name)
		}
	}
	for _, name := range []string{"pkg/a.go", "go.mod", "a/b/c.go", "pkg/./a.go"} {
		got, err := safeArchiveJoin(root, name)
		if err != nil {
			t.Errorf("safeArchiveJoin must accept clean name %q: %v", name, err)
			continue
		}
		if rel, rerr := filepath.Rel(root, got); rerr != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
			t.Errorf("accepted name %q resolved outside root: %q", name, got)
		}
	}
}

func writeFile(t *testing.T, root, rel, body string) {
	t.Helper()
	p := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func gitFixture(t *testing.T, repo string, args ...string) {
	t.Helper()
	cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %s: %v\n%s", strings.Join(args, " "), err, out)
	}
}

func mustGitOut(t *testing.T, repo string, args ...string) string {
	t.Helper()
	out, err := gitOut(repo, args...)
	if err != nil {
		t.Fatalf("git %s: %v", strings.Join(args, " "), err)
	}
	return out
}

func TestPrepushBuildAuditsExplicitTipInsteadOfHead(t *testing.T) {
	saved := snapshotPrepushSeams()
	defer saved.restore()
	var resolved []string
	prepushRevParse = func(_ string, ref string) (string, error) {
		resolved = append(resolved, ref)
		return ref, nil
	}
	prepushResolveBase = func(string) string { return "origin/main" }
	var diffTip string
	prepushChangedFiles = func(_, _, tip string) ([]string, error) {
		diffTip = tip
		return nil, nil
	}
	res, code := evaluatePrePushBuildAt("repo", "", "pushed-sha", time.Minute, false)
	if code != 0 || res.Ref != "pushed-sha" || diffTip != "pushed-sha" {
		t.Fatalf("explicit tip result=%+v code=%d diffTip=%q resolved=%v", res, code, diffTip, resolved)
	}
	if len(resolved) == 0 || resolved[0] != "pushed-sha" {
		t.Fatalf("rev-parse refs=%v, want pushed-sha first", resolved)
	}
}

func TestPrepushSuccessReceiptReusesOnlySameFreshTip(t *testing.T) {
	commonDir := t.TempDir()
	oldCommonDir := prepushSuccessCommonDir
	prepushSuccessCommonDir = func(string) string { return commonDir }
	t.Cleanup(func() { prepushSuccessCommonDir = oldCommonDir })

	now := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	if prepushSuccessReusable("repo", "tip-a", now) {
		t.Fatal("missing receipt reused")
	}
	recordPrepushSuccess("repo", "tip-a", now)
	if !prepushSuccessReusable("repo", "tip-a", now.Add(3*time.Minute)) {
		t.Fatal("same-tip success older than the former two-minute window not reused")
	}
	if prepushSuccessReusable("repo", "tip-b", now.Add(time.Second)) {
		t.Fatal("changed tip reused")
	}
	path := prepushSuccessReceiptPath("repo", "tip-a")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var receipt prepushSuccessReceipt
	if err := json.Unmarshal(raw, &receipt); err != nil {
		t.Fatal(err)
	}
	receipt.GateContract = "old-contract"
	raw, _ = json.Marshal(receipt)
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if prepushSuccessReusable("repo", "tip-a", now.Add(time.Second)) {
		t.Fatal("changed gate contract reused")
	}
	recordPrepushSuccess("repo", "tip-a", now)
	if prepushSuccessReusable("repo", "tip-a", now.Add(prepushSuccessReuseTTL+time.Second)) {
		t.Fatal("expired success reused")
	}
}

func TestPrepushFailureDoesNotCreateSuccessReceipt(t *testing.T) {
	commonDir := t.TempDir()
	oldCommonDir := prepushSuccessCommonDir
	prepushSuccessCommonDir = func(string) string { return commonDir }
	t.Cleanup(func() { prepushSuccessCommonDir = oldCommonDir })

	if prepushSuccessReusable("repo", "failed-tip", time.Now()) {
		t.Fatal("failure path unexpectedly reusable")
	}
	if _, err := os.Stat(prepushSuccessReceiptPath("repo", "tip-a")); !os.IsNotExist(err) {
		t.Fatalf("failure created receipt: %v", err)
	}
}

// fak-test:justify why=contract when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=10ms lane=default
func TestPrepushClaimReleaseAllowsFreshOwner(t *testing.T) {
	commonDir := t.TempDir()
	oldCommonDir := prepushSuccessCommonDir
	prepushSuccessCommonDir = func(string) string { return commonDir }
	t.Cleanup(func() { prepushSuccessCommonDir = oldCommonDir })
	for range 2 {
		owner, release, err := claimPrepushTipWithReuse("repo", "tip", time.Now, func() bool { return false })
		if err != nil || !owner {
			t.Fatalf("claim: owner=%v, err=%v", owner, err)
		}
		release()
		release()
		if _, err := os.Stat(prepushClaimPath("repo", "tip")); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("released claim remains: %v", err)
		}
	}
}

func TestClaimPrepushTipCoalescesOnIndependentSuccess(t *testing.T) {
	commonDir := t.TempDir()
	oldCommonDir, oldSleep := prepushSuccessCommonDir, prepushSuccessSleep
	prepushSuccessCommonDir = func(string) string { return commonDir }
	prepushSuccessSleep = func(time.Duration) {
		recordPrepushSuccess("repo", "same-tip", time.Now())
	}
	t.Cleanup(func() {
		prepushSuccessCommonDir, prepushSuccessSleep = oldCommonDir, oldSleep
	})

	owner, release, claimErr := claimPrepushTip("repo", "same-tip", time.Now)
	if claimErr != nil || !owner {
		t.Fatalf("first claimant was not owner: %v", claimErr)
	}
	defer release()
	coalescedOwner, coalescedRelease, coalescedErr := claimPrepushTip("repo", "same-tip", time.Now)
	coalescedRelease()
	if coalescedErr != nil || coalescedOwner {
		t.Fatalf("same-tip waiter reran gate after witnessed success: %v", coalescedErr)
	}
}

func TestPrepushClaimHelper(t *testing.T) {
	t.Helper()
	mode := os.Getenv("GO_PREPUSH_CLAIM_HELPER")
	if mode == "" {
		t.Skip("helper process")
		return
	}
	root, tip := os.Getenv("GO_PREPUSH_CLAIM_ROOT"), os.Getenv("GO_PREPUSH_CLAIM_TIP")
	owner, release, claimErr := claimPrepushTip(root, tip, time.Now)
	defer release()
	if claimErr != nil {
		t.Fatal(claimErr)
	}
	switch mode {
	case "owner":
		if !owner {
			os.Exit(3)
		}
		if err := os.WriteFile(os.Getenv("GO_PREPUSH_CLAIM_READY"), []byte("ready"), 0o644); err != nil {
			os.Exit(4)
		}
		time.Sleep(300 * time.Millisecond)
		recordPrepushSuccess(root, tip, time.Now())
		_, _ = fmt.Fprintln(os.Stdout, "OWNER")
	case "waiter":
		if owner {
			os.Exit(5)
		}
		_, _ = fmt.Fprintln(os.Stdout, "COALESCED")
	default:
		os.Exit(6)
	}
}

func TestClaimPrepushTipCoalescesAcrossProcesses(t *testing.T) {
	root := t.TempDir()
	cmd := exec.Command("git", "init", "-q", root)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Skipf("git init unavailable: %v: %s", err, out)
	}
	tip := strings.Repeat("a", 40)
	ready := filepath.Join(root, "owner.ready")
	helper := func(mode string) *exec.Cmd {
		cmd := exec.Command(os.Args[0], "-test.run=^TestPrepushClaimHelper$")
		cmd.Env = append(os.Environ(),
			"GO_PREPUSH_CLAIM_HELPER="+mode,
			"GO_PREPUSH_CLAIM_ROOT="+root,
			"GO_PREPUSH_CLAIM_TIP="+tip,
			"GO_PREPUSH_CLAIM_READY="+ready,
		)
		return cmd
	}
	owner := helper("owner")
	var ownerOut bytes.Buffer
	owner.Stdout, owner.Stderr = &ownerOut, &ownerOut
	if err := owner.Start(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(ready); err == nil {
			break
		}
		if time.Now().After(deadline) {
			_ = owner.Process.Kill()
			t.Fatal("owner never published claim readiness")
		}
		time.Sleep(10 * time.Millisecond)
	}
	waiterOut, waiterErr := helper("waiter").CombinedOutput()
	if err := owner.Wait(); err != nil {
		t.Fatalf("owner: %v: %s", err, ownerOut.String())
	}
	if waiterErr != nil {
		t.Fatalf("waiter: %v: %s", waiterErr, waiterOut)
	}
	if !strings.Contains(ownerOut.String(), "OWNER") || !strings.Contains(string(waiterOut), "COALESCED") {
		t.Fatalf("owner=%q waiter=%q", ownerOut.String(), waiterOut)
	}
	// A caller arriving after the owner removes its claim must still reuse the success witness.
	lateOut, lateErr := helper("waiter").CombinedOutput()
	if lateErr != nil || !strings.Contains(string(lateOut), "COALESCED") {
		t.Fatalf("late waiter: %v: %s", lateErr, lateOut)
	}
}

func TestPrepushSuccessReceiptsSurviveInterleavedTips(t *testing.T) {
	commonDir := t.TempDir()
	oldCommonDir := prepushSuccessCommonDir
	prepushSuccessCommonDir = func(string) string { return commonDir }
	t.Cleanup(func() { prepushSuccessCommonDir = oldCommonDir })
	now := time.Date(2026, 8, 14, 12, 0, 0, 0, time.UTC)
	recordPrepushSuccess("repo", "tip-a", now)
	recordPrepushSuccess("repo", "tip-b", now.Add(time.Minute))
	if !prepushSuccessReusable("repo", "tip-a", now.Add(2*time.Minute)) || !prepushSuccessReusable("repo", "tip-b", now.Add(2*time.Minute)) {
		t.Fatal("interleaved success evicted a still-reusable tip")
	}
}

func TestPrunePrepushSuccessReceiptsBoundsFiles(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	for i := 0; i < prepushSuccessMaxFiles+5; i++ {
		path := filepath.Join(dir, fmt.Sprintf("%03d.json", i))
		if err := os.WriteFile(path, []byte(`{}`), 0o600); err != nil {
			t.Fatal(err)
		}
		stamp := now.Add(time.Duration(i) * time.Second)
		if err := os.Chtimes(path, stamp, stamp); err != nil {
			t.Fatal(err)
		}
	}
	prunePrepushSuccessReceipts(dir, now.Add(time.Minute))
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != prepushSuccessMaxFiles {
		t.Fatalf("receipt files=%d want=%d", len(entries), prepushSuccessMaxFiles)
	}
}

func TestPrepushTreeReceiptCarriesUnqualifiedLegacyLabel(t *testing.T) {
	oldCommon := prepushSuccessCommonDir
	dir := t.TempDir()
	prepushSuccessCommonDir = func(string) string { return dir }
	t.Cleanup(func() { prepushSuccessCommonDir = oldCommon })
	now := time.Unix(1_700_000_000, 0)
	recordPrepushSuccessForTree("repo", "tree-a", now)
	raw, err := os.ReadFile(prepushSuccessReceiptPath("repo", "tree-tree-a"))
	if err != nil {
		t.Fatal(err)
	}
	var receipt map[string]any
	if err := json.Unmarshal(raw, &receipt); err != nil {
		t.Fatal(err)
	}
	if receipt["schema"] != "fak-prepush-success/2" || receipt["gate_contract"] != "unqualified-legacy-build/v1" {
		t.Fatalf("tree-only evidence must not claim qualified range coverage: %s", raw)
	}
	if !prepushTreeSuccessReusable("repo", "tree-a", now.Add(time.Minute)) {
		t.Fatal("legacy storage helper did not recognize its own fresh tree receipt")
	}
	if prepushTreeSuccessReusable("repo", "tree-b", now.Add(time.Minute)) {
		t.Fatal("receipt for a different immutable tree was reused")
	}
}

// fak-test:runtime medium est=1s lane=default
func TestRunPrepushTreeOnlyReceiptRequiresFreshRangeBuild(t *testing.T) {
	f := newPrepushReceiptTruthFixture(t, "classified")
	// Put the corpus treatment before the selected range so its final commit
	// contains only Go paths, the shape admitted by the old tree-only shortcut.
	f.base = f.tip
	writeFile(t, f.root, "internal/demo/demo.go", "package demo\nconst CacheA = 1\nconst CacheBurst = 2\nconst Plain = 3\n")
	f.tip = f.commit("Go-only candidate")
	if !prepushCommitPathsCovered(f.root, f.tip) {
		t.Fatal("fixture must reach the legacy tree-receipt coverage shortcut")
	}
	tree := strings.TrimSpace(mustGitOut(t, f.root, "rev-parse", f.tip+"^{tree}"))
	recordPrepushSuccessForTree(f.root, tree, prepushNow())
	result, _ := f.run(0, "OK")
	if f.buildCalls != 1 || f.testQualityCalls != 1 || result.BaseSha != f.base || result.Ref != f.tip {
		t.Fatalf("tree-only evidence suppressed range work: build=%d advisory=%d result=%+v", f.buildCalls, f.testQualityCalls, result)
	}
}

// fak-test:runtime medium est=2s lane=default
func TestPrepushReceiptIncompleteCoverageRequiresFreshBuild(t *testing.T) {
	for _, missing := range []string{"result", "selected_packages"} {
		t.Run(missing, func(t *testing.T) {
			f := newPrepushReceiptTruthFixture(t, "classified")
			f.run(0, "OK")
			path := prepushSuccessReceiptPath(f.root, f.tip)
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var receipt map[string]any
			if err := json.Unmarshal(raw, &receipt); err != nil {
				t.Fatal(err)
			}
			delete(receipt, "result")
			if missing == "selected_packages" {
				// A success label and matching endpoints do not name what was built.
				receipt["result"] = map[string]any{
					"ok": true, "verdict": "OK", "ref": f.tip, "base_sha": f.base,
					"selected_packages": []string{},
				}
			}
			raw, err = json.Marshal(receipt)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, raw, 0o600); err != nil {
				t.Fatal(err)
			}
			f.run(0, "OK")
			if f.buildCalls != 2 || f.testQualityCalls != 2 {
				t.Fatalf("incomplete %s suppressed work: builds=%d advisory=%d", missing, f.buildCalls, f.testQualityCalls)
			}
		})
	}
}

// fak-test:runtime medium est=8s lane=default
func TestPrepushExternalInputsRemainBuildableWithoutReuse(t *testing.T) {
	for _, input := range []string{"cgo", "gopath", "workspace", "committed_workspace", "replacement", "modfile", "toolexec", "pkgdir", "pgo"} {
		t.Run(input, func(t *testing.T) {
			f := newPrepushReceiptTruthFixture(t, "classified")
			external := t.TempDir()
			inputName := "input"
			if input == "modfile" {
				inputName = "input.mod"
			}
			path := filepath.Join(external, inputName)
			writeFile(t, external, inputName, "module mod\n\ngo 1.26.0\n")
			switch input {
			case "cgo":
				t.Setenv("CGO_ENABLED", "1")
			case "gopath":
				t.Setenv("GO111MODULE", "off")
			case "workspace":
				writeFile(t, external, "go.work", fmt.Sprintf("go 1.26.0\nuse %q\n", filepath.ToSlash(f.root)))
				t.Setenv("GOWORK", filepath.Join(external, "go.work"))
			case "committed_workspace":
				writeFile(t, f.root, "go.work", "go 1.26.0\nuse .\n")
				f.tip = f.commit("workspace candidate")
				// Even an inactive committed workspace is outside this receipt envelope.
				t.Setenv("GOWORK", "off")
			case "replacement":
				writeFile(t, f.root, "go.mod", "module mod\n\ngo 1.26.0\nreplace example.com/external => ../external\n")
				f.tip = f.commit("module with external replacement")
			default:
				if input == "pkgdir" {
					path = external
				}
				t.Setenv("GOFLAGS", "-"+input+"="+path)
			}
			f.run(0, "OK")
			// These bytes can change while the endpoint identities and path text stay put.
			writeFile(t, external, inputName, "module mod\n\ngo 1.26.0\n// external bytes changed\n")
			f.run(0, "OK")
			if f.buildCalls != 2 || f.testQualityCalls != 2 {
				t.Fatalf("unsupported %s was cached or blocked advisory work: builds=%d advisory=%d", input, f.buildCalls, f.testQualityCalls)
			}
		})
	}
}

// fak-test:runtime medium est=1s lane=default
func TestPrepushReceiptReusePreservesOriginalWitnessTime(t *testing.T) {
	f := newPrepushReceiptTruthFixture(t, "classified")
	initial := time.Date(2026, 10, 2, 12, 0, 0, 0, time.UTC)
	now := initial
	prepushNow = func() time.Time { return now }
	f.run(0, "OK")
	if !committedbuildwitness.Fresh(f.root, f.tip, now) {
		t.Fatal("fixture did not establish the original committed-build witness")
	}
	readCompletion := func() time.Time {
		t.Helper()
		raw, err := os.ReadFile(prepushSuccessReceiptPath(f.root, f.tip))
		if err != nil {
			t.Fatal(err)
		}
		var receipt struct {
			CompletedAt time.Time `json:"completed_at"`
		}
		if err := json.Unmarshal(raw, &receipt); err != nil {
			t.Fatal(err)
		}
		return receipt.CompletedAt
	}
	if got := readCompletion(); !got.Equal(initial) {
		t.Fatalf("initial completion=%s want=%s", got, initial)
	}
	now = initial.Add(time.Hour)
	f.run(0, "OK")
	if got := readCompletion(); !got.Equal(initial) || f.buildCalls != 1 || f.testQualityCalls != 2 {
		t.Fatalf("reuse refreshed evidence or skipped advisory: completion=%s builds=%d advisory=%d", got, f.buildCalls, f.testQualityCalls)
	}
	if committedbuildwitness.Fresh(f.root, f.tip, initial.Add(committedbuildwitness.TTL+time.Second)) {
		t.Fatal("cache hit extended the committed-build witness lifetime")
	}
	now = initial.Add(prepushSuccessReuseTTL + time.Second)
	f.run(0, "OK")
	if f.buildCalls != 2 || !readCompletion().Equal(now) {
		t.Fatalf("expired receipt did not earn new evidence: builds=%d completion=%s", f.buildCalls, readCompletion())
	}
}

// The fixture keeps Git range selection and concept admission real. Only expensive
// Go work and the advisory scanner are stubbed, so receipts cannot stand in for
// either immutable-range admission or a fresh inspection of the live working tree.
type prepushReceiptTruthFixture struct {
	t                            *testing.T
	root, base, tip              string
	buildCalls, testQualityCalls int
	testQualityCode              int
	contended, alreadyRed        bool
}

func newPrepushReceiptTruthFixture(t *testing.T, treatment string) *prepushReceiptTruthFixture {
	t.Helper()
	setupHappyPrepushSeams(t)
	f := &prepushReceiptTruthFixture{t: t, root: t.TempDir()}
	gitFixture(t, f.root, "init", "-q")
	gitFixture(t, f.root, "config", "user.name", "Fixture")
	gitFixture(t, f.root, "config", "user.email", "fixture@example.com")
	gitFixture(t, f.root, "config", "commit.gpgsign", "false")
	gitFixture(t, f.root, "config", "core.hooksPath", t.TempDir())
	writeFile(t, f.root, "go.mod", "module mod\n\ngo 1.26.0\n")
	writeFile(t, f.root, "tools/concept_disambiguation_scorecard.data/_meta.json", `{"families":[{"id":"cache","roots":["cache"],"ignore":[]}]}`)
	writeFile(t, f.root, "tools/concept_disambiguation_scorecard.data/rows-demo.json", `{"rows":[{"id":"cache-a","family":"cache","grounding":"CacheA"}]}`)
	writeFile(t, f.root, "internal/demo/demo.go", "package demo\nconst CacheA = 1\n")
	f.base = f.commit("base")
	writeFile(t, f.root, "internal/demo/demo.go", "package demo\nconst CacheA = 1\nconst CacheBurst = 2\n")
	switch treatment {
	case "classified":
		writeFile(t, f.root, "tools/concept_disambiguation_scorecard.data/_meta.json", `{"families":[{"id":"cache","roots":["cache"],"ignore":["CacheBurst"]}]}`)
	case "malformed":
		writeFile(t, f.root, "tools/concept_disambiguation_scorecard.data/_meta.json", `{"families":`)
	}
	f.tip = f.commit("candidate")

	oldCommon, oldTree, oldCovered := prepushSuccessCommonDir, prepushTreeResolveFn, prepushCommitPathsCoveredFn
	oldSlot, oldTolerance, oldQuality := prepushAcquireBuildSlot, prepushBaselineTolerance, prepushTestQuality
	t.Cleanup(func() {
		prepushSuccessCommonDir, prepushTreeResolveFn, prepushCommitPathsCoveredFn = oldCommon, oldTree, oldCovered
		prepushAcquireBuildSlot, prepushBaselineTolerance, prepushTestQuality = oldSlot, oldTolerance, oldQuality
	})
	t.Setenv("FAK_TRUNK_RED_MODE", "off")
	prepushRevParse = prepushGitRevParse
	prepushChangedFiles = gitChangedGoFilesRange
	prepushResolveBase = func(string) string { return f.base }
	prepushSuccessCommonDir = func(string) string { return filepath.Join(f.root, ".git") }
	prepushTreeResolveFn = prepushGitRevParse
	prepushCommitPathsCoveredFn = prepushCommitPathsCovered
	prepushBaselineTolerance = true
	prepushAcquireBuildSlot = func(advisory bool) (bool, func()) {
		return !(advisory && f.contended), func() {}
	}
	prepushListGraph = func(string) (map[string]string, map[string][]string, int, error) {
		return map[string]string{"internal/demo/demo.go": "mod/internal/demo"}, map[string][]string{}, 1, nil
	}
	prepushBuild = func(string, []string) (string, bool) {
		f.buildCalls++
		if f.alreadyRed {
			return "# mod/internal/demo\ninternal/demo/demo.go:2: undefined: Missing\n", false
		}
		return "", true
	}
	prepushTestQuality = func(_, _ io.Writer, argv []string) int {
		f.testQualityCalls++
		if len(argv) != 2 || argv[0] != "--root" || argv[1] != f.root {
			t.Fatalf("live test-quality argv=%q, want [--root %s]", argv, f.root)
		}
		return f.testQualityCode
	}
	return f
}

func (f *prepushReceiptTruthFixture) commit(message string) string {
	f.t.Helper()
	gitFixture(f.t, f.root, "add", ".")
	gitFixture(f.t, f.root, "commit", "-q", "-m", message)
	return strings.TrimSpace(mustGitOut(f.t, f.root, "rev-parse", "HEAD"))
}

func (f *prepushReceiptTruthFixture) run(wantCode int, wantVerdict string, extra ...string) (trunkBuildResult, string) {
	f.t.Helper()
	argv := append([]string{"--root", f.root, "--base", f.base, "--tip", f.tip, "--json"}, extra...)
	var stdout, stderr bytes.Buffer
	code := runHooksPrePush(&stdout, &stderr, argv)
	if code != wantCode {
		f.t.Fatalf("exit=%d want=%d; stdout=%s stderr=%s", code, wantCode, stdout.String(), stderr.String())
	}
	var result trunkBuildResult
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		f.t.Fatalf("--json must report gate results even on reuse: %v; stdout=%s", err, stdout.String())
	}
	if result.Verdict != wantVerdict || result.OK != (wantCode == 0) {
		f.t.Fatalf("result=%+v, want verdict=%s ok=%v; stderr=%s", result, wantVerdict, wantCode == 0, stderr.String())
	}
	return result, stderr.String()
}

// fak-test:runtime medium est=5s lane=default
func TestPrepushReceiptTruthfulness(t *testing.T) {
	for _, tc := range []struct {
		name, treatment string
		check           func(*prepushReceiptTruthFixture)
	}{
		{
			name: "green_build_rejects_immutable_unclassified_token",
			check: func(f *prepushReceiptTruthFixture) {
				// A peer's uncommitted corpus fix cannot admit the pushed objects.
				writeFile(f.t, f.root, "tools/concept_disambiguation_scorecard.data/_meta.json", `{"families":[{"id":"cache","roots":["cache"],"ignore":["CacheBurst"]}]}`)
				_, stderr := f.run(1, "CONCEPT_ADMISSION")
				if !strings.Contains(stderr, "token=CacheBurst") || f.buildCalls != 1 || f.testQualityCalls != 1 {
					f.t.Fatalf("missing real admission or advisory: build=%d quality=%d stderr=%s", f.buildCalls, f.testQualityCalls, stderr)
				}
			},
		},
		{
			name: "same_range_reuses_only_build_and_reruns_live_advisory", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				f.run(0, "OK")
				writeFile(f.t, f.root, "tools/concept_disambiguation_scorecard.data/_meta.json", "broken live corpus")
				f.testQualityCode = 1
				_, stderr := f.run(0, "OK")
				if f.buildCalls != 1 || f.testQualityCalls != 2 || !strings.Contains(stderr, "WARNING: test-quality ratchet") {
					f.t.Fatalf("same range must reuse one green build and rerun advisory: build=%d quality=%d stderr=%s", f.buildCalls, f.testQualityCalls, stderr)
				}
			},
		},
		{
			name: "committed_scanner_error_is_not_success", treatment: "malformed",
			check: func(f *prepushReceiptTruthFixture) {
				result, stderr := f.run(2, "COULD_NOT_RUN")
				if !strings.Contains(result.Detail+stderr, "concept") || f.testQualityCalls != 1 {
					f.t.Fatalf("scanner failure was not reported with advisory: result=%+v quality=%d stderr=%s", result, f.testQualityCalls, stderr)
				}
			},
		},
		{
			name: "unreadable_range_is_not_success", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				// Keep build-selection success independent of the actual admission range read.
				prepushChangedFiles = func(string, string, string) ([]string, error) { return []string{"internal/demo/demo.go"}, nil }
				f.base = strings.Repeat("f", 40)
				f.run(2, "COULD_NOT_RUN")
				if f.testQualityCalls != 1 {
					f.t.Fatalf("range error skipped live advisory: calls=%d", f.testQualityCalls)
				}
			},
		},
		{
			name: "changed_base_rebuilds", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				nearBase := f.tip
				writeFile(f.t, f.root, "internal/demo/demo.go", "package demo\nconst CacheA = 1\nconst CacheBurst = 2\nconst Plain = 3\n")
				f.tip = f.commit("later Go change")
				f.run(0, "OK")
				f.base = nearBase
				f.run(0, "OK")
				if f.buildCalls != 2 {
					f.t.Fatalf("changed base reused incompatible coverage: builds=%d", f.buildCalls)
				}
			},
		},
		{
			name: "changed_tip_rebuilds", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				f.run(0, "OK")
				writeFile(f.t, f.root, "internal/demo/demo.go", "package demo\nconst CacheA = 1\nconst CacheBurst = 2\nconst Plain = 3\n")
				f.tip = f.commit("later Go change")
				f.run(0, "OK")
				if f.buildCalls != 2 {
					f.t.Fatalf("changed tip reused incompatible source: builds=%d", f.buildCalls)
				}
			},
		},
		{
			name: "changed_build_environment_rebuilds", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				f.t.Setenv("GOFLAGS", "-tags=receipt_first")
				f.run(0, "OK")
				f.t.Setenv("GOFLAGS", "-tags=receipt_second")
				f.run(0, "OK")
				if f.buildCalls != 2 {
					f.t.Fatalf("changed build environment reused incompatible build: builds=%d", f.buildCalls)
				}
			},
		},
		{
			name: "changed_policy_or_receipt_source_rebuilds", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				f.run(0, "OK")
				for _, field := range []string{"gate_contract", "tip"} {
					path := prepushSuccessReceiptPath(f.root, f.tip)
					raw, err := os.ReadFile(path)
					if err != nil {
						f.t.Fatal(err)
					}
					var receipt map[string]any
					if err := json.Unmarshal(raw, &receipt); err != nil {
						f.t.Fatal(err)
					}
					receipt[field] = "incompatible"
					raw, err = json.Marshal(receipt)
					if err != nil {
						f.t.Fatal(err)
					}
					if err := os.WriteFile(path, raw, 0o600); err != nil {
						f.t.Fatal(err)
					}
					before := f.buildCalls
					f.run(0, "OK")
					if f.buildCalls != before+1 {
						f.t.Fatalf("changed receipt %s was reused: builds=%d previous=%d", field, f.buildCalls, before)
					}
				}
			},
		},
		{
			name: "commit_tree_receipt_does_not_cover_multicommit_range",
			check: func(f *prepushReceiptTruthFixture) {
				writeFile(f.t, f.root, "README.md", "An earlier non-Go change.\n")
				f.commit("earlier documentation")
				writeFile(f.t, f.root, "internal/demo/demo.go", "package demo\nconst CacheA = 1\nconst CacheBurst = 2\nconst Plain = 3\n")
				f.tip = f.commit("last commit contains only Go")
				if !prepushCommitPathsCovered(f.root, f.tip) {
					f.t.Fatal("fixture must reach the legacy last-commit coverage shortcut")
				}
				tree := strings.TrimSpace(mustGitOut(f.t, f.root, "rev-parse", f.tip+"^{tree}"))
				recordPrepushSuccessForTree(f.root, tree, prepushNow())
				_, stderr := f.run(1, "CONCEPT_ADMISSION")
				if f.buildCalls != 1 || f.testQualityCalls != 1 || !strings.Contains(stderr, "token=CacheBurst") {
					f.t.Fatalf("incomplete tree receipt bypassed the whole range: build=%d quality=%d stderr=%s", f.buildCalls, f.testQualityCalls, stderr)
				}
			},
		},
		{
			name: "contended_skip_does_not_mint_build_success", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				f.contended = true
				f.run(0, "SKIPPED_CONTENDED", "--advisory")
				if committedbuildwitness.Fresh(f.root, f.tip, prepushNow()) {
					f.t.Fatal("skipped build minted a committed-build success witness")
				}
				f.contended = false
				f.run(0, "OK", "--advisory")
				if f.buildCalls != 1 || f.testQualityCalls != 2 {
					f.t.Fatalf("contended skip suppressed a fresh build: build=%d quality=%d", f.buildCalls, f.testQualityCalls)
				}
			},
		},
		{
			name: "already_red_does_not_mint_build_success", treatment: "classified",
			check: func(f *prepushReceiptTruthFixture) {
				f.alreadyRed = true
				f.run(0, "TRUNK_ALREADY_RED")
				if committedbuildwitness.Fresh(f.root, f.tip, prepushNow()) {
					f.t.Fatal("already-red build minted a committed-build success witness")
				}
				f.alreadyRed = false
				f.run(0, "OK")
				if f.buildCalls != 3 || f.testQualityCalls != 2 {
					f.t.Fatalf("already-red receipt suppressed a fresh build: build=%d quality=%d", f.buildCalls, f.testQualityCalls)
				}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.check(newPrepushReceiptTruthFixture(t, tc.treatment))
		})
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestPrepushClaimWaitPreservesOwnerAndReleasePreservesSuccessor(t *testing.T) {
	commonDir := t.TempDir()
	oldCommonDir, oldSleep := prepushSuccessCommonDir, prepushSuccessSleep
	prepushSuccessCommonDir = func(string) string { return commonDir }
	now := time.Now()
	prepushSuccessSleep = func(time.Duration) { now = now.Add(prepushClaimWaitBudget) }
	t.Cleanup(func() { prepushSuccessCommonDir, prepushSuccessSleep = oldCommonDir, oldSleep })
	owner, release, err := claimPrepushTipWithReuse("repo", "tip", func() time.Time { return now }, func() bool { return false })
	if err != nil || !owner {
		t.Fatalf("owner: %v %v", owner, err)
	}
	defer release()
	path := prepushClaimPath("repo", "tip")
	// Even an apparently old claim is preserved: age is not owner death.
	old := now.Add(-time.Hour)
	if err := os.Chtimes(path, old, old); err != nil {
		t.Fatal(err)
	}
	owner, done, err := claimPrepushTipWithReuse("repo", "tip", func() time.Time { return now }, func() bool { return false })
	done()
	if owner || err == nil || !strings.Contains(err.Error(), "PREPUSH_WAIT_TIMEOUT") {
		t.Fatalf("contended claim: owner=%v err=%v", owner, err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("waiter removed owner claim: %v", err)
	}
	// Simulate a legacy claimant replacing the path. The old open inode's
	// release must preserve the successor, even after repeated release calls.
	if err := os.Rename(path, path+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("successor\n"), 0600); err != nil {
		t.Fatal(err)
	}
	release()
	release()
	if got, err := os.ReadFile(path); err != nil || string(got) != "successor\n" {
		t.Fatalf("old release removed successor: %q %v", got, err)
	}
}

// The real command launcher is exercised through this test binary standing in for
// go. It records argv/environment/cwd before TestMain or test flag parsing runs.
func init() {
	trace := os.Getenv("FAK_PREPUSH_RETENTION_TRACE")
	if trace == "" || len(os.Args) < 2 || os.Args[1] != "build" {
		return
	}
	cwd, err := os.Getwd()
	if err != nil {
		os.Exit(91)
	}
	f, err := os.OpenFile(trace, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if err != nil {
		os.Exit(92)
	}
	err = json.NewEncoder(f).Encode(struct {
		Args                 []string
		Dir, Flags, Sentinel string
	}{os.Args[1:], cwd, os.Getenv("GOFLAGS"), os.Getenv("FAK_PREPUSH_RETENTION_SENTINEL")})
	_ = f.Close()
	if err != nil {
		os.Exit(93)
	}
	pkg := os.Args[len(os.Args)-1]
	switch os.Getenv("FAK_PREPUSH_RETENTION_MODE") {
	case "unbuildable":
		fmt.Fprintln(os.Stderr, "package example.test/a: build constraints exclude all Go files in fixture")
		os.Exit(1)
	case "last":
		if strings.HasSuffix(pkg, "/c") {
			fmt.Fprintf(os.Stderr, "# %s\nundefined: retentionFixtureSymbol\n", pkg)
			os.Exit(1)
		}
	case "mixed":
		if strings.HasSuffix(pkg, "/b") {
			fmt.Fprintln(os.Stderr, "package example.test/b is not in std")
			os.Exit(1)
		}
		fallthrough
	case "compiler":
		if strings.HasSuffix(pkg, "/a") || strings.HasSuffix(pkg, "/c") {
			fmt.Fprintf(os.Stderr, "# %s\nundefined: retentionFixtureSymbol\n", pkg)
			os.Exit(1)
		}
	case "signal":
		p, _ := os.FindProcess(os.Getpid())
		_ = p.Kill()
		os.Exit(94) // Unexpected on supported POSIX signal test hosts.
	}
	os.Exit(0)
}

func prepushRetentionFixture(t *testing.T, mode string) (string, string) {
	t.Helper()
	root, bin := t.TempDir(), t.TempDir()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	name := "go"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	target := filepath.Join(bin, name)
	if err := os.Link(self, target); err != nil {
		// Cross-device temp roots cannot hardlink the running test executable.
		in, err := os.Open(self)
		if err != nil {
			t.Fatal(err)
		}
		defer in.Close()
		out, err := os.OpenFile(target, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0700)
		if err != nil {
			t.Fatal(err)
		}
		_, copyErr := io.Copy(out, in)
		closeErr := out.Close()
		if copyErr != nil || closeErr != nil {
			t.Fatalf("copy helper: %v; close: %v", copyErr, closeErr)
		}
	}
	trace := filepath.Join(root, "trace.jsonl")
	t.Setenv("PATH", bin)
	t.Setenv("GOFLAGS", "-p=1 -tags=retention_fixture")
	t.Setenv("FAK_PREPUSH_RETENTION_SENTINEL", "preserved")
	t.Setenv("FAK_PREPUSH_RETENTION_TRACE", trace)
	t.Setenv("FAK_PREPUSH_RETENTION_MODE", mode)
	return root, trace
}

func prepushRetentionTrace(t *testing.T, path string) [][]string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var calls [][]string
	dec := json.NewDecoder(bytes.NewReader(raw))
	for {
		var call struct {
			Args                 []string
			Dir, Flags, Sentinel string
		}
		if err := dec.Decode(&call); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		if call.Dir != filepath.Dir(path) || call.Flags != "-p=1 -tags=retention_fixture" || call.Sentinel != "preserved" {
			t.Fatalf("command context changed: %+v", call)
		}
		calls = append(calls, call.Args)
	}
	return calls
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1s
func TestGoBuildPackagesSerialExactCoverage(t *testing.T) {
	root, trace := prepushRetentionFixture(t, "")
	packages := []string{"example.test/a", "example.test/library", "example.test/b"}
	detail, ok := prepushBuild(root, packages)
	if !ok || detail != "" {
		t.Fatalf("successful selected build = %v, %q", ok, detail)
	}
	calls := prepushRetentionTrace(t, trace)
	var want [][]string
	for _, pkg := range packages {
		want = append(want, []string{"build", "-trimpath", "-buildvcs=false", "-o", os.DevNull, pkg})
	}
	if !reflect.DeepEqual(calls, want) {
		t.Fatalf("selected builds = %q, want one final-link invocation per package: %q", calls, want)
	}
	if !reflect.DeepEqual(packages, []string{"example.test/a", "example.test/library", "example.test/b"}) {
		t.Fatal("selected package slice mutated")
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1s
func TestGoBuildPackagesFirstFailureStopsSuffix(t *testing.T) {
	root, trace := prepushRetentionFixture(t, "compiler")
	detail, ok := prepushBuild(root, []string{"example.test/a", "example.test/b", "example.test/c"})
	if ok || !strings.Contains(detail, "# example.test/a") || strings.Contains(detail, "# example.test/c") || !strings.Contains(detail, "2 unattempted") {
		t.Fatalf("first failure/coverage not reported: ok=%v detail=%q", ok, detail)
	}
	if calls := prepushRetentionTrace(t, trace); len(calls) != 1 {
		t.Fatalf("launched suffix after first failure: %v", calls)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1s
func TestGoBuildPackagesLastFailureRetainsCompleteAttemptCoverage(t *testing.T) {
	root, trace := prepushRetentionFixture(t, "last")
	detail, ok := prepushBuild(root, []string{"example.test/a", "example.test/b", "example.test/c"})
	if ok || !reflect.DeepEqual(failingPackagesFromBuild(detail), []string{"example.test/c"}) || !strings.Contains(detail, "0 unattempted") || strings.Contains(detail, "incomplete selected-package coverage") {
		t.Fatalf("last failure/coverage not reported: ok=%v detail=%q", ok, detail)
	}
	if calls := prepushRetentionTrace(t, trace); len(calls) != 3 {
		t.Fatalf("successful prefix omitted: %v", calls)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1s
func TestGoBuildPackagesIncompleteCoverageCannotBeBaselineExcused(t *testing.T) {
	root, trace := prepushRetentionFixture(t, "compiler")
	detail, ok := prepushBuild(root, []string{"example.test/a", "example.test/b", "example.test/c"})
	if ok || !strings.Contains(detail, "# example.test/a") || !strings.Contains(detail, "incomplete selected-package coverage") {
		t.Fatalf("incomplete build not fail-closed: ok=%v detail=%q", ok, detail)
	}
	if calls := prepushRetentionTrace(t, trace); len(calls) != 1 {
		t.Fatalf("unattempted suffix was launched: %v", calls)
	}
	snap := snapshotPrepushSeams()
	t.Cleanup(snap.restore)
	oldTolerance := prepushBaselineTolerance
	t.Cleanup(func() { prepushBaselineTolerance = oldTolerance })
	prepushBaselineTolerance = true
	prepushRevParse = func(string, string) (string, error) {
		t.Fatal("incomplete coverage attempted baseline excuse")
		return "", errors.New("unexpected baseline access")
	}
	res := trunkBuildResult{Detail: detail}
	if code := resolveTipBuildFailure(root, "base", &res); code != 1 || res.Verdict != "TRUNK_WOULD_NOT_COMPILE" {
		t.Fatalf("incomplete coverage escaped the gate: code=%d result=%+v", code, res)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1s
func TestGoBuildPackagesSharedCommitContractUnchanged(t *testing.T) {
	root, trace := prepushRetentionFixture(t, "unbuildable")
	detail, ok := goBuildPackages(root, []string{"example.test/a", "example.test/b"})
	if ok || detail != "package example.test/a: build constraints exclude all Go files in fixture" || !commitBuildCheckOnlyUnbuildable(detail) {
		t.Fatalf("shared commit helper lost unbuildable classification: ok=%v detail=%q", ok, detail)
	}
	want := [][]string{{"build", "-trimpath", "-buildvcs=false", "example.test/a", "example.test/b"}}
	if calls := prepushRetentionTrace(t, trace); !reflect.DeepEqual(calls, want) {
		t.Fatalf("shared commit helper argv changed: %v", calls)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1s
func TestGoBuildPackagesStopsAfterSignal(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX signal exit status is not represented on Windows")
	}
	root, trace := prepushRetentionFixture(t, "signal")
	detail, ok := prepushBuild(root, []string{"example.test/a", "example.test/b"})
	if ok || len(failingPackagesFromBuild(detail)) != 0 || !strings.Contains(detail, "signal") {
		t.Fatalf("signal treated as compiler verdict: ok=%v detail=%q", ok, detail)
	}
	if calls := prepushRetentionTrace(t, trace); len(calls) != 1 {
		t.Fatalf("started descendant after interrupted command: %v", calls)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime fast est=1ms
func TestGoBuildPackagesEmptySelectionAndLaunchFailure(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	if detail, ok := prepushBuild(t.TempDir(), nil); !ok || detail != "" {
		t.Fatalf("empty selection launched a command: ok=%v detail=%q", ok, detail)
	}
	if detail, ok := prepushBuild(t.TempDir(), []string{"example.test/a", "example.test/b"}); ok || detail == "" || len(failingPackagesFromBuild(detail)) != 0 {
		t.Fatalf("missing go produced success/compile attribution: ok=%v detail=%q", ok, detail)
	}
}

func prepushRetentionRealModule(t *testing.T) string {
	t.Helper()
	if _, err := exec.LookPath("go"); err != nil {
		t.Skipf("real Go toolchain unavailable: %v", err)
	}
	t.Setenv("GOWORK", "off")
	t.Setenv("GOENV", "off")
	t.Setenv("GOTOOLCHAIN", "local")
	t.Setenv("GOPROXY", "off")
	t.Setenv("GOFLAGS", "-p=1 -mod=readonly")
	root := t.TempDir()
	writePrepushFixtureFile(t, filepath.Join(root, "go.mod"), "module example.test/retention\n\ngo 1.26\n")
	writePrepushFixtureFile(t, filepath.Join(root, "library", "library.go"), "package library\nfunc Value() int { return 3 }\n")
	for _, name := range []string{"a", "b"} {
		writePrepushFixtureFile(t, filepath.Join(root, name, "main.go"), "package main\nimport \"example.test/retention/library\"\nfunc main() { println(library.Value()) }\n")
	}
	return root
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime medium est=3s
func TestGoBuildPackagesRealFinalLinksLeaveNoExecutable(t *testing.T) {
	root := prepushRetentionRealModule(t)
	detail, ok := prepushBuild(root, []string{"example.test/retention/a", "example.test/retention/library", "example.test/retention/b"})
	if !ok {
		t.Fatalf("real final links failed: %s", detail)
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	if !reflect.DeepEqual(names, []string{"a", "b", "go.mod", "library"}) {
		t.Fatalf("verification-only build left output in source root: %v", names)
	}
}

// fak-test:justify why=regression when=changed:cmd/fak/prepush_build.go
// fak-test:runtime medium est=5s
func TestGoBuildPackagesRealCgoFinalLinkFailure(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skipf("real host C compiler unavailable: %v", err)
	}
	root := prepushRetentionRealModule(t)
	t.Setenv("CGO_ENABLED", "1")
	t.Setenv("CC", cc)
	writePrepushFixtureFile(t, filepath.Join(root, "broken", "main.go"), "package main\n/* extern int retention_missing_symbol(void); */\nimport \"C\"\nfunc main() { println(C.retention_missing_symbol()) }\n")
	detail, ok := prepushBuild(root, []string{"example.test/retention/a", "example.test/retention/broken", "example.test/retention/b"})
	if ok || !strings.Contains(detail, "retention_missing_symbol") || !strings.Contains(detail, "link") {
		t.Fatalf("missing final C symbol was not rejected by linker: ok=%v detail=%q", ok, detail)
	}
}

// TestPrepushWorkflowArchiveTipSnapshotsOnlyWorkflows pins the narrowed workflow snapshot. The gate
// lints .github/workflows and nothing else, so the snapshot carries that subtree and no other path.
func TestPrepushWorkflowArchiveTipSnapshotsOnlyWorkflows(t *testing.T) {
	if testing.Short() {
		t.Skip("integration: needs git")
	}
	if _, err := exec.LookPath("git"); err != nil {
		t.Skipf("git not on PATH: %v", err)
	}
	repo := t.TempDir()
	writeFile(t, repo, ".github/workflows/ci.yml", "name: ci\n")
	writeFile(t, repo, "cmd/fak/main.go", "package main\n")
	writeFile(t, repo, "docs/readme.md", "docs\n")
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "config", "user.email", "t@t")
	gitFixture(t, repo, "config", "user.name", "t")
	gitFixture(t, repo, "add", ".")
	gitFixture(t, repo, "commit", "-q", "-m", "seed")
	sha := strings.TrimSpace(mustGitOut(t, repo, "rev-parse", "HEAD"))

	dir, err := prepushWorkflowArchiveTip(repo, sha)
	if err != nil {
		t.Fatalf("workflow snapshot failed: %v", err)
	}
	defer os.RemoveAll(dir)
	if _, err := os.Stat(filepath.Join(dir, ".github", "workflows", "ci.yml")); err != nil {
		t.Fatalf("workflow snapshot dropped .github/workflows/ci.yml: %v", err)
	}
	for _, rel := range []string{"cmd/fak/main.go", "docs/readme.md"} {
		if _, err := os.Stat(filepath.Join(dir, filepath.FromSlash(rel))); err == nil {
			t.Errorf("workflow snapshot carried %s, which the gate does not read", rel)
		}
	}
}

func TestPrepushBuildReapsDeadOwnerTempDirs(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	start := now.Add(-time.Hour)
	token := strconv.FormatInt(start.UnixMilli(), 36)

	deadOwner := filepath.Join(dir, prepushBuildTempPrefix+"200-"+token+"-abc")
	liveOwner := filepath.Join(dir, prepushBuildTempPrefix+"100-"+token+"-def")
	legacyOld := filepath.Join(dir, prepushBuildTempPrefix+"999999")
	legacyFresh := filepath.Join(dir, prepushBuildTempPrefix+"888888")
	for _, p := range []string{deadOwner, liveOwner, legacyOld, legacyFresh} {
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	oldTime := now.Add(-3 * time.Hour)
	if err := os.Chtimes(legacyOld, oldTime, oldTime); err != nil {
		t.Fatal(err)
	}
	reapStalePrepushBuildDirs(dir, now, func(pid int) bool { return pid == 100 }, func(int) (time.Time, bool) { return start, true })

	if _, err := os.Stat(deadOwner); !os.IsNotExist(err) {
		t.Fatalf("dead-owner temp dir should be reaped, err=%v", err)
	}
	if _, err := os.Stat(legacyOld); !os.IsNotExist(err) {
		t.Fatalf("old legacy temp dir should be reaped, err=%v", err)
	}
	if _, err := os.Stat(liveOwner); err != nil {
		t.Fatalf("live-owner temp dir should be kept: %v", err)
	}
	if _, err := os.Stat(legacyFresh); err != nil {
		t.Fatalf("fresh legacy temp dir should be kept: %v", err)
	}
}
