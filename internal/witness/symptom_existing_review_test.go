package witness

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

// fak-test:runtime fast est=10ms
func TestSymptomExistingParentPanicHidingGreenTestRefuses(t *testing.T) {
	rig := newExistRig(
		map[string]string{"TestParse": "fail", "TestFormat": "pass"},
		map[string]string{"TestParse": "pass", "TestFormat": "pass"},
	)
	rig.firstRaw["par"] = existRaw{
		out: `{"Action":"run","Package":"m/pkg","Test":"TestParse"}` + "\n" +
			`{"Action":"fail","Package":"m/pkg","Test":"TestParse"}` + "\n" +
			"panic: boom\nFAIL\n",
		code: 1,
	}
	o := existDefaults()
	o.selectors = []string{"^(TestParse|TestFormat)$"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "TestFormat") {
		t.Fatalf("outcome = %v (%s), want refuted on the hidden TestFormat", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingParentPanicHidingRedTestAccepted(t *testing.T) {
	rig := newExistRig(
		map[string]string{"TestParse": "fail", "TestFormat": "fail"},
		map[string]string{"TestParse": "pass", "TestFormat": "pass"},
	)
	rig.firstRaw["par"] = existRaw{
		out: `{"Action":"run","Package":"m/pkg","Test":"TestParse"}` + "\n" +
			`{"Action":"fail","Package":"m/pkg","Test":"TestParse"}` + "\n" +
			"panic: boom\nFAIL\n",
		code: 1,
	}
	o := existDefaults()
	o.selectors = []string{"^(TestParse|TestFormat)$"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessConfirmed {
		t.Fatalf("outcome = %v (%s), want confirmed once TestFormat fails in isolation and on rerun", outcome, detail)
	}
}

// fak-test:runtime fast est=1ms
func TestSymptomExistingSelectorMustBeAnchoredExactNames(t *testing.T) {
	accept := []string{"^TestAdd$", "^(TestAdd|TestSub)$", "^Example_x$", "^FuzzParse$"}
	for _, sel := range accept {
		if !existingSelectorAnchored(sel) {
			t.Errorf("existingSelectorAnchored(%q) = false, want true", sel)
		}
	}
	refuse := []string{"TestAdd", "^TestAdd", "^TestAdd.*$", "^Test.*$", "^helper$", "^(TestAdd|helper)$", "^TestAdd$|^TestSub$", "(?i)^TestAdd$", "^TestA dd$", "^(TestAdd)|(TestSub)$"}
	for _, sel := range refuse {
		if existingSelectorAnchored(sel) {
			t.Errorf("existingSelectorAnchored(%q) = true, want false", sel)
		}
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesUnanchoredSelector(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.selectors = []string{"TestAdd"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "anchored exact") {
		t.Fatalf("outcome = %v (%s), want refuted unanchored selector", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("unanchored selector ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingNameListUsesNULForQuotedPaths(t *testing.T) {
	t.Setenv(SymptomFlagEnv, "")
	git := func(_ context.Context, _ string, args ...string) (string, int, error) {
		if len(args) >= 2 && args[0] == "show" {
			if hasArg(args, "-z") {
				return "pkg/ü_test.go\x00", 0, nil
			}
			return "\"pkg/\\303\\274_test.go\"\n", 0, nil
		}
		return "", 128, nil
	}
	r := NewWithRunners(git, nil, t.TempDir()).WithSymptomTests([]string{"^(TestX)$"}).WithSymptomExistingPackages([]string{"./pkg"}).WithSymptomExistingBase("par")
	r.ResolveSymptomWithDetail(context.Background(), "HEAD", false)
	if r.SymptomWitnessMode() != SymptomModeChangedTest {
		t.Fatalf("mode = %q, want changed_test: a quoted non-ASCII _test.go must not fall into existing mode", r.SymptomWitnessMode())
	}
	if got := existingChangedPaths(" pkg/x.go\n"); len(got) != 1 || got[0] != " pkg/x.go" {
		t.Fatalf("existingChangedPaths trimmed a whitespace-padded path: %q", got)
	}
}

// fak-test:runtime fast est=500ms
func TestSymptomExistingNonASCIIChangedTestInRealRepo(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git not on PATH")
	}
	t.Setenv(SymptomFlagEnv, "")
	dir := t.TempDir()
	mustRun := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", dir}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", args, err, out)
		}
	}
	mustRun("init", "-q")
	mustRun("config", "core.quotePath", "true")
	if err := os.MkdirAll(filepath.Join(dir, "pkg"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "pkg", "ü_test.go"), []byte("package pkg\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	mustRun("add", "-A")
	mustRun("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x")
	r := NewWithRunners(nil, nil, dir).WithSymptomTests([]string{"^(TestX)$"}).WithSymptomExistingPackages([]string{"./pkg"}).WithSymptomExistingBase("HEAD")
	r.ResolveSymptomWithDetail(context.Background(), "HEAD", false)
	if r.SymptomWitnessMode() != SymptomModeChangedTest {
		t.Fatalf("mode = %q, want changed_test for a non-ASCII _test.go in a real repo", r.SymptomWitnessMode())
	}
}
