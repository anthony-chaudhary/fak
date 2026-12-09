package landgate

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// fixture is a throwaway git repo with a base commit (HEAD^) and a candidate
// commit (HEAD). It models the prospective commit a public worker land verifies.
type fixture struct {
	t   *testing.T
	dir string
}

func newFixture(t *testing.T, base map[string]string) *fixture {
	t.Helper()
	dir := t.TempDir()
	f := &fixture{t: t, dir: dir}
	f.git("init", "-q")
	f.git("config", "user.email", "landgate@test.invalid")
	f.git("config", "user.name", "landgate-test")
	f.git("config", "core.autocrlf", "false")
	f.write(base)
	f.git("add", "-A")
	f.git("commit", "-q", "-m", "base")
	return f
}

// candidate applies the changes (nil value = delete) and commits them as HEAD.
func (f *fixture) candidate(changes map[string]*string) {
	f.t.Helper()
	for p, body := range changes {
		full := filepath.Join(f.dir, filepath.FromSlash(p))
		if body == nil {
			f.git("rm", "-q", "--", p)
			continue
		}
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			f.t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(*body), 0o644); err != nil {
			f.t.Fatal(err)
		}
		f.git("add", "--", p)
	}
	f.git("commit", "-q", "-m", "candidate")
}

func (f *fixture) write(files map[string]string) {
	f.t.Helper()
	for p, body := range files {
		full := filepath.Join(f.dir, filepath.FromSlash(p))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			f.t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(body), 0o644); err != nil {
			f.t.Fatal(err)
		}
	}
}

func (f *fixture) git(args ...string) {
	f.t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = f.dir
	if out, err := cmd.CombinedOutput(); err != nil {
		f.t.Fatalf("git %v: %v\n%s", args, err, out)
	}
}

// realGoTest is the production-equivalent reader test runner: it runs the real
// go test over the reader packages inside the candidate tree.
func realGoTest(dir string, pkgs []string, run string) (bool, string) {
	args := []string{"test", "-count=1"}
	if run != "" {
		args = append(args, "-run", run)
	}
	args = append(args, pkgs...)
	cmd := exec.Command("go", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err == nil {
		return true, ""
	}
	return false, string(out)
}

func gates(rs []Refusal) map[string]bool {
	m := map[string]bool{}
	for _, r := range rs {
		m[r.Gate] = true
	}
	return m
}

func ptr(s string) *string { return &s }

// Shape A (f146b57347): a deleted tools/*.py that a Go test still reads.
// Red: refused by DELETED_PATH_REF and by the reader test. Green: the commit
// removes the surviving reference, so nothing is refused.
func TestBreakerA_DeletedToolReadByTestRefusedAtLand(t *testing.T) {
	base := map[string]string{
		"tools/score.py":            "print('x')\n",
		"pkg/reader/reader.go":      "package reader\n\nfunc Name() string { return \"reader\" }\n",
		"pkg/reader/reader_test.go": "package reader\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestToolPresent(t *testing.T) {\n\tif _, err := os.Stat(\"../../tools/score.py\"); err != nil {\n\t\tt.Fatal(err)\n\t}\n}\n",
		"go.mod":                    "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"tools/score.py": nil})
	rs := Check(f.dir, realGoTest)
	got := gates(rs)
	if !got[GateDeletedPath] || !got[GateReaderTests] {
		t.Fatalf("red: want DELETED_PATH_REF and LAND_READER_TESTS refusals, got %s", Format(rs))
	}

	g := newFixture(t, base)
	g.candidate(map[string]*string{
		"tools/score.py":            nil,
		"pkg/reader/reader_test.go": ptr("package reader\n\nimport \"testing\"\n\nfunc TestNoTool(t *testing.T) {}\n"),
	})
	if rs := Check(g.dir, realGoTest); len(rs) != 0 {
		t.Fatalf("green: want no refusal, got %s", Format(rs))
	}
}

// Shape B (c379d53c28): unformatted Go landed. Red: LAND_GOFMT. Green: formatted.
func TestBreakerB_UnformattedGoRefusedAtLand(t *testing.T) {
	base := map[string]string{"pkg/a/a.go": "package a\n\nfunc A() int { return 1 }\n"}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"pkg/a/b.go": ptr("package a\n\nfunc B()  int {return 2}\n")})
	if rs := Check(f.dir, nil); !gates(rs)[GateGofmt] {
		t.Fatalf("red: want LAND_GOFMT, got %s", Format(rs))
	}

	g := newFixture(t, base)
	g.candidate(map[string]*string{"pkg/a/b.go": ptr("package a\n\nfunc B() int { return 2 }\n")})
	if rs := Check(g.dir, nil); len(rs) != 0 {
		t.Fatalf("green: want no refusal, got %s", Format(rs))
	}
}

// Shape C (c68e4e5ee2): a bare exec.Command("go", ...) run without the windowgate
// config. Red: LAND_WINDOW_EXEC. Green: the command is configured.
func TestBreakerC_BareExecWithoutWindowgateRefusedAtLand(t *testing.T) {
	base := map[string]string{"cmd/x/main.go": "package main\n\nfunc main() {}\n"}
	bare := "package main\n\nimport \"os/exec\"\n\nfunc run() error {\n\tbuild := exec.Command(\"go\", \"build\", \"./...\")\n\treturn build.Run()\n}\n"
	f := newFixture(t, base)
	f.candidate(map[string]*string{"examples/local-router/main.go": ptr(bare)})
	if rs := Check(f.dir, nil); !gates(rs)[GateWindowExec] {
		t.Fatalf("red: want LAND_WINDOW_EXEC, got %s", Format(rs))
	}

	configured := "package main\n\nimport (\n\t\"os/exec\"\n\n\t\"github.com/anthony-chaudhary/fak/internal/windowgate\"\n)\n\nfunc run() error {\n\tbuild := exec.Command(\"go\", \"build\", \"./...\")\n\twindowgate.ConfigureBackgroundCommand(build)\n\treturn build.Run()\n}\n"
	g := newFixture(t, base)
	g.candidate(map[string]*string{"examples/local-router/main.go": ptr(configured)})
	if rs := Check(g.dir, nil); len(rs) != 0 {
		t.Fatalf("green: want no refusal, got %s", Format(rs))
	}
}

// Shape D (638e6c4f4a / a55965a2fc / 86f9197755): a doc or data fixture changed
// while a Go test pins its value. No Go package changed, so a changed-package-only
// selection ran nothing. Red: the reader test fails and refuses. Green: the pin
// moves with the data in the same commit.
func TestBreakerD_DataChangePinnedByReaderTestRefusedAtLand(t *testing.T) {
	base := map[string]string{
		"docs/pinned.json":    "{\"score\": 42}\n",
		"pkg/pin/pin.go":      "package pin\n",
		"pkg/pin/pin_test.go": "package pin\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\nfunc TestPinned(t *testing.T) {\n\tb, _ := os.ReadFile(\"../../docs/pinned.json\")\n\tif !strings.Contains(string(b), \"42\") {\n\t\tt.Fatal(\"pin moved\")\n\t}\n}\n",
		"go.mod":              "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/pinned.json": ptr("{\"score\": 43}\n")})
	if rs := Check(f.dir, realGoTest); !gates(rs)[GateReaderTests] {
		t.Fatalf("red: want LAND_READER_TESTS, got %s", Format(rs))
	}

	g := newFixture(t, base)
	g.candidate(map[string]*string{
		"docs/pinned.json":    ptr("{\"score\": 43}\n"),
		"pkg/pin/pin_test.go": ptr("package pin\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\nfunc TestPinned(t *testing.T) {\n\tb, _ := os.ReadFile(\"../../docs/pinned.json\")\n\tif !strings.Contains(string(b), \"43\") {\n\t\tt.Fatal(\"pin moved\")\n\t}\n}\n"),
	})
	if rs := Check(g.dir, realGoTest); len(rs) != 0 {
		t.Fatalf("green: want no refusal, got %s", Format(rs))
	}
}

func TestFormatSourceNormalizesCRLF(t *testing.T) {
	clean, err := FormatSource([]byte("package a\r\n\r\nfunc A() int { return 1 }\r\n"))
	if err != nil || !clean {
		t.Fatalf("CRLF formatted source: clean=%v err=%v", clean, err)
	}
}

func TestReaderPackagesNoMatchIsNotAFailure(t *testing.T) {
	f := newFixture(t, map[string]string{"a/a.go": "package a\n"})
	pkgs, err := ReaderPackages(f.dir, []string{"docs/never-named.md"})
	if err != nil || len(pkgs) != 0 {
		t.Fatalf("want no readers, got %v err=%v", pkgs, err)
	}
}

// A reader red that also fails on the base commit is already present on base:
// it is reported as advisory and must not refuse the land. Before base-diff
// scoping this candidate was refused (red then green).
func TestReaderRedAlreadyOnBaseIsAdvisory(t *testing.T) {
	base := map[string]string{
		"docs/notes.md":           "# notes\n",
		"pkg/notes/notes.go":      "package notes\n",
		"pkg/notes/notes_test.go": "package notes\n\nimport \"testing\"\n\n// reads ../../docs/notes.md, so a docs change makes this package a reader.\nconst notesDoc = \"../../docs/notes.md\"\n\nfunc TestPreexistingRed(t *testing.T) {\n\tt.Fatal(\"red on base before this change\")\n}\n",
		"go.mod":                  "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/notes.md": ptr("# notes\n\nmore prose\n")})
	rs := Check(f.dir, realGoTest)
	if blocking := Blocking(rs); len(blocking) != 0 {
		t.Fatalf("red already on base must not refuse: %s", Format(blocking))
	}
	found := false
	for _, r := range rs {
		if r.Gate == GateReaderPreexisting && r.Advisory && strings.Contains(r.Detail, "already present on base") {
			found = true
		}
	}
	if !found {
		t.Fatalf("want advisory already-on-base finding, got %s", Format(rs))
	}
}

// A new reader red names its package and test, so the lander sees the failure
// without rerunning the suite. Base is green here, so the red is new.
func TestReaderRedNamesPackageAndTest(t *testing.T) {
	notesTest := `package notes

import (
	"os"
	"testing"
)

func TestNotesUnchanged(t *testing.T) {
	b, err := os.ReadFile("../../docs/notes.md")
	if err != nil || string(b) != "# notes\n" {
		t.Fatal("notes changed")
	}
}
`
	base := map[string]string{
		"docs/notes.md":           "# notes\n",
		"pkg/notes/notes.go":      "package notes\n",
		"pkg/notes/notes_test.go": notesTest,
		"go.mod":                  "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/notes.md": ptr("# notes\n\nchanged\n")})
	rs := Check(f.dir, realGoTest)
	blocking := Blocking(rs)
	if len(blocking) != 1 {
		t.Fatalf("want one blocking reader refusal, got %s", Format(rs))
	}
	for _, want := range []string{"newly red vs base", "pkg/notes", "TestNotesUnchanged"} {
		if !strings.Contains(blocking[0].Detail, want) {
			t.Fatalf("refusal %q must name %q", blocking[0].Detail, want)
		}
	}
}

// The base export must materialize line endings the way the candidate checkout
// does. A converting core.autocrlf checkout gives CRLF; git archive gave LF, so a
// base red that depends on CRLF looked new and refused the land. Red with the
// archive export, green with the checkout-index export.
func TestBaseExportMatchesCandidateLineEndings(t *testing.T) {
	f := newFixture(t, map[string]string{
		"pkg/x.txt": "alpha\nbeta\n",
		"go.mod":    "module example.com/fx\n\ngo 1.22\n",
	})
	f.git("config", "core.autocrlf", "true")
	f.candidate(map[string]*string{"pkg/y.txt": ptr("gamma\n")})
	base, err := exportBase(f.dir)
	if err != nil {
		t.Fatalf("exportBase: %v", err)
	}
	defer os.RemoveAll(base)
	got, err := os.ReadFile(filepath.Join(base, "pkg", "x.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(got), "\r\n") {
		t.Fatalf("base export has LF line endings %q; a converting checkout materializes CRLF, so a CRLF-dependent base red would look new", got)
	}
}

// A reader run killed by its budget prints no "--- FAIL" line for the tests in
// flight. Red: the old classifier read the candidate kill plus a green base as
// LAND_READER_TESTS "newly red". Green: the kill is the retryable
// LAND_READER_TESTS_TIMEOUT, with no new-red refusal, on either side.
func TestReaderTimeoutIsRetryableNotNewRed(t *testing.T) {
	base := map[string]string{
		"docs/notes.md":           "# notes\n",
		"pkg/notes/notes.go":      "package notes\n",
		"pkg/notes/notes_test.go": "package notes\n\nimport \"testing\"\n\nconst notesDoc = \"../../docs/notes.md\"\n\nfunc TestNotesDoc(t *testing.T) {}\n",
		"go.mod":                  "module example.com/fx\n\ngo 1.22\n",
	}
	killed := "panic: test timed out after 4m0s\nrunning tests:\n\tTestSlow (3m59s)\nFAIL\texample.com/fx/pkg/notes\t240.012s\nFAIL\n"
	realRed := "--- FAIL: TestNotesDoc (0.00s)\nFAIL\texample.com/fx/pkg/notes\t0.1s\nFAIL\n"
	cases := []struct {
		name      string
		candidate string
		base      string
		baseOK    bool
	}{
		{name: "candidate killed, base green", candidate: killed, baseOK: true, base: "ok\texample.com/fx/pkg/notes\n"},
		{name: "candidate red, base killed", candidate: realRed, base: killed},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFixture(t, base)
			f.candidate(map[string]*string{"docs/notes.md": ptr("# notes\n\nmore prose\n")})
			calls := 0
			fake := func(dir string, pkgs []string, run string) (bool, string) {
				calls++
				if calls == 1 {
					return false, tc.candidate
				}
				if tc.baseOK {
					return true, tc.base
				}
				return false, tc.base
			}
			rs := Check(f.dir, fake)
			got := gates(Blocking(rs))
			if got[GateReaderTests] {
				t.Fatalf("a killed reader run must not be a new red: %s", Format(rs))
			}
			if !got[GateReaderTimeout] {
				t.Fatalf("want %s for a killed reader run, got %s", GateReaderTimeout, Format(rs))
			}
		})
	}
}

// A reader package whose only path hit sits inside one Test function runs under a
// -run selector naming that test, so a large package stays inside the land unit.
// A package whose hit sits at package level (a const every test shares) still runs
// whole. Red: without selection every reader package runs with an empty -run.
func TestReaderRunsNarrowToTheTestThatNamesThePath(t *testing.T) {
	base := map[string]string{
		"docs/narrow.md":  "# narrow\n",
		"docs/m.md":       "# m\n",
		"pkg/n/n.go":      "package n\n",
		"pkg/n/n_test.go": "package n\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestReadsDoc(t *testing.T) {\n\t_, _ = os.ReadFile(\"../../docs/narrow.md\")\n}\n\nfunc TestUnrelated(t *testing.T) {}\n",
		"pkg/m/m.go":      "package m\n",
		"pkg/m/m_test.go": "package m\n\nimport \"testing\"\n\nconst doc = \"../../docs/m.md\"\n\nfunc TestM(t *testing.T) {}\n",
		"go.mod":          "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{
		"docs/narrow.md": ptr("# narrow\n\nmore\n"),
		"docs/m.md":      ptr("# m\n\nmore\n"),
	})
	type call struct {
		pkgs []string
		run  string
	}
	var calls []call
	record := func(dir string, pkgs []string, run string) (bool, string) {
		calls = append(calls, call{append([]string(nil), pkgs...), run})
		return true, "ok\n"
	}
	if rs := Check(f.dir, record); len(Blocking(rs)) != 0 {
		t.Fatalf("green runs must not refuse: %s", Format(rs))
	}
	wantNarrow := "^(?:TestReadsDoc)$"
	var sawNarrow, sawWhole bool
	for _, c := range calls {
		if len(c.pkgs) == 1 && c.pkgs[0] == "./pkg/n" && c.run == wantNarrow {
			sawNarrow = true
		}
		if len(c.pkgs) == 1 && c.pkgs[0] == "./pkg/m" && c.run == "" {
			sawWhole = true
		}
	}
	if !sawNarrow {
		t.Fatalf("want ./pkg/n under -run %q, got calls %+v", wantNarrow, calls)
	}
	if !sawWhole {
		t.Fatalf("want ./pkg/m whole (package-level hit), got calls %+v", calls)
	}
}

type readerCall struct {
	pkgs []string
	run  string
}

func recordingGoTest(calls *[]readerCall) GoTestFunc {
	return func(dir string, pkgs []string, run string) (bool, string) {
		*calls = append(*calls, readerCall{append([]string(nil), pkgs...), run})
		return true, "ok\n"
	}
}

func advisoryWith(rs []Refusal, gate, substr string) bool {
	for _, r := range rs {
		if r.Gate == gate && r.Advisory && strings.Contains(r.Detail, substr) {
			return true
		}
	}
	return false
}

func TestReaderProductionHitSelectsSiblingTests(t *testing.T) {
	base := map[string]string{
		"docs/sibling-data.md": "# data\n",
		"pkg/s/s.go":           "package s\n\nfunc Load() string { return \"../../docs/sibling-data.md\" }\n",
		"pkg/s/s_test.go":      "package s\n\nimport \"testing\"\n\nfunc TestLoad(t *testing.T) { _ = Load() }\n\nfunc TestOther(t *testing.T) {}\n",
		"pkg/s/z_test.go":      "package s\n\nimport \"testing\"\n\nfunc TestUnrelated(t *testing.T) {}\n",
		"go.mod":               "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/sibling-data.md": ptr("# data\n\nmore\n")})
	var calls []readerCall
	if rs := Check(f.dir, recordingGoTest(&calls)); len(Blocking(rs)) != 0 {
		t.Fatalf("green readers must not refuse: %s", Format(rs))
	}
	want := "^(?:TestLoad|TestOther)$"
	if len(calls) != 1 || calls[0].run != want || len(calls[0].pkgs) != 1 || calls[0].pkgs[0] != "./pkg/s" {
		t.Fatalf("want one ./pkg/s call under -run %q, got %+v", want, calls)
	}
}

func TestReaderProductionHitWithoutSiblingRunsWholeAndNamesFile(t *testing.T) {
	base := map[string]string{
		"docs/lonely-data.md": "# data\n",
		"pkg/w/w.go":          "package w\n\nfunc Load() string { return \"../../docs/lonely-data.md\" }\n",
		"pkg/w/other_test.go": "package w\n\nimport \"testing\"\n\nfunc TestW(t *testing.T) {}\n",
		"go.mod":              "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/lonely-data.md": ptr("# data\n\nmore\n")})
	var calls []readerCall
	rs := Check(f.dir, recordingGoTest(&calls))
	if len(Blocking(rs)) != 0 {
		t.Fatalf("green readers must not refuse: %s", Format(rs))
	}
	if len(calls) != 1 || calls[0].run != "" {
		t.Fatalf("want one whole-package call, got %+v", calls)
	}
	if !advisoryWith(rs, "LAND_READER_WHOLE_PACKAGE", "w.go") {
		t.Fatalf("want a whole-package advisory naming w.go, got %s", Format(rs))
	}
}

func TestReaderCommentOnlyHitIsNotAReader(t *testing.T) {
	base := map[string]string{
		"docs/commented.md": "# data\n",
		"pkg/c/c_test.go":   "package c\n\nimport \"testing\"\n\n// See docs/commented.md for background.\nfunc TestC(t *testing.T) {}\n",
		"go.mod":            "module example.com/fx\n\ngo 1.22\n",
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/commented.md": ptr("# data\n\nmore\n")})
	var calls []readerCall
	if rs := Check(f.dir, recordingGoTest(&calls)); len(Blocking(rs)) != 0 {
		t.Fatalf("comment-only hit must not refuse: %s", Format(rs))
	}
	if len(calls) != 0 {
		t.Fatalf("a comment-only hit must run no reader tests, got %+v", calls)
	}
}

func TestReaderOverBudgetDegradesToUncheckedNotRefusal(t *testing.T) {
	const n = MaxReaderPackages + 1
	base := map[string]string{
		"docs/everywhere.md": "# data\n",
		"go.mod":             "module example.com/fx\n\ngo 1.22\n",
	}
	for i := 0; i < n; i++ {
		name := fmt.Sprintf("r%03d", i)
		base["pkg/"+name+"/"+name+"_test.go"] = "package " + name + "\n\nimport \"testing\"\n\nfunc TestReads(t *testing.T) {\n\t_ = \"../../docs/everywhere.md\"\n}\n"
	}
	f := newFixture(t, base)
	f.candidate(map[string]*string{"docs/everywhere.md": ptr("# data\n\nmore\n")})
	var calls []readerCall
	rs := Check(f.dir, recordingGoTest(&calls))
	if blocking := Blocking(rs); len(blocking) != 0 {
		t.Fatalf("over budget must degrade, not refuse: %s", Format(blocking))
	}
	ran := 0
	for _, c := range calls {
		ran += len(c.pkgs)
	}
	if ran != MaxReaderPackages {
		t.Fatalf("want %d packages run, got %d in %+v", MaxReaderPackages, ran, calls)
	}
	if !advisoryWith(rs, "LAND_READER_UNCHECKED", fmt.Sprintf("pkg/r%03d", n-1)) {
		t.Fatalf("want the over-budget package reported unchecked, got %s", Format(rs))
	}
}

func singleReaderCall(t *testing.T, base map[string]string, changed, body string) ([]readerCall, []Refusal) {
	t.Helper()
	base["go.mod"] = "module example.com/fx\n\ngo 1.22\n"
	f := newFixture(t, base)
	f.candidate(map[string]*string{changed: ptr(body)})
	var calls []readerCall
	rs := Check(f.dir, recordingGoTest(&calls))
	if blocking := Blocking(rs); len(blocking) != 0 {
		t.Fatalf("green readers must not refuse: %s", Format(blocking))
	}
	return calls, rs
}

func TestReaderProductionHitSelectsCallersInOtherTestFiles(t *testing.T) {
	calls, _ := singleReaderCall(t, map[string]string{
		"pkg/r/testdata/rules.yaml": "a: 1\n",
		"pkg/r/rules.go":            "package r\n\nimport \"os\"\n\nconst rulesPath = \"testdata/rules.yaml\"\n\nfunc LoadRules() error { _, err := os.ReadFile(rulesPath); return err }\n",
		"pkg/r/rules_test.go":       "package r\n\nimport \"testing\"\n\nfunc TestRulesPathConst(t *testing.T) { _ = rulesPath }\n",
		"pkg/r/loader_test.go":      "package r\n\nimport \"testing\"\n\nfunc TestLoadRules(t *testing.T) { _ = LoadRules() }\n\nfunc TestUnrelated(t *testing.T) {}\n",
	}, "pkg/r/testdata/rules.yaml", "a: 2\n")
	if len(calls) != 1 || !strings.Contains(calls[0].run, "TestLoadRules") || strings.Contains(calls[0].run, "TestUnrelated") {
		t.Fatalf("want TestLoadRules selected through LoadRules and TestUnrelated left out, got %+v", calls)
	}
}

func TestReaderEmbeddedPathRunsWholePackage(t *testing.T) {
	calls, rs := singleReaderCall(t, map[string]string{
		"pkg/e/schema.json":    "{}\n",
		"pkg/e/schema.go":      "package e\n\nimport _ \"embed\"\n\n//go:embed schema.json\nvar schemaJSON []byte\n\nfunc Size() int { return len(schemaJSON) }\n",
		"pkg/e/schema_test.go": "package e\n\nimport \"testing\"\n\nfunc TestSize(t *testing.T) { _ = Size() }\n",
	}, "pkg/e/schema.json", "{\"a\":1}\n")
	if len(calls) != 1 || calls[0].run != "" || !advisoryWith(rs, "LAND_READER_WHOLE_PACKAGE", "embeds") {
		t.Fatalf("an embedded changed file must run its package whole, got %+v %s", calls, Format(rs))
	}
}

func TestReaderCRLFTestFileStaysNarrow(t *testing.T) {
	src := "package c\r\n\r\nimport (\r\n\t\"os\"\r\n\t\"testing\"\r\n)\r\n\r\nfunc TestReads(t *testing.T) {\r\n\tdir := \"x\"\r\n\r\n\t_ = dir\r\n\t_, _ = os.ReadFile(\"../../docs/crlf-data.md\")\r\n}\r\n\r\nfunc TestOther(t *testing.T) {}\r\n"
	calls, _ := singleReaderCall(t, map[string]string{
		"docs/crlf-data.md": "# a\n",
		"pkg/c/c_test.go":   src,
	}, "docs/crlf-data.md", "# b\n")
	if len(calls) != 1 || calls[0].run != "^(?:TestReads)$" {
		t.Fatalf("a CRLF blank line must not end the enclosing test, got %+v", calls)
	}
}

func TestReaderTestMainOnlySiblingRunsWhole(t *testing.T) {
	calls, _ := singleReaderCall(t, map[string]string{
		"docs/main-data.md":   "# a\n",
		"pkg/m/m.go":          "package m\n\nfunc Data() string { return \"../../docs/main-data.md\" }\n",
		"pkg/m/m_test.go":     "package m\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestMain(m *testing.M) { os.Exit(m.Run()) }\n",
		"pkg/m/other_test.go": "package m\n\nimport \"testing\"\n\nfunc TestOther(t *testing.T) {}\n",
	}, "docs/main-data.md", "# b\n")
	if len(calls) != 1 || calls[0].run != "" {
		t.Fatalf("a sibling holding only TestMain must not narrow to it, got %+v", calls)
	}
}

func TestReaderRawStringAndInlineCommentDoNotHideReads(t *testing.T) {
	src := "package s\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\nfunc TestLoad(t *testing.T) {\n\tfixture := `package main\nfunc f(){}\n/* reset\nbody{}\n`\n\t_ = fixture\n\t_, _ = os.ReadFile(\"../../docs/raw-data.md\")\n}\n\nfunc TestInline(t *testing.T) {\n\t/* #nosec G304 */ _, _ = os.ReadFile(\"../../docs/raw-data.md\")\n}\n\nfunc TestUnrelated(t *testing.T) {}\n"
	calls, _ := singleReaderCall(t, map[string]string{
		"docs/raw-data.md": "# a\n",
		"pkg/s/s_test.go":  src,
	}, "docs/raw-data.md", "# b\n")
	if len(calls) != 1 || calls[0].run != "^(?:TestInline|TestLoad)$" {
		t.Fatalf("raw-string lines and inline comments must not hide reads, got %+v", calls)
	}
}

func TestReaderOverBudgetKeepsWholeRunsThatFit(t *testing.T) {
	base := map[string]string{"docs/shared.md": "# a\n"}
	for i := 0; i < MaxReaderPackages-1; i++ {
		name := fmt.Sprintf("n%03d", i)
		base["pkg/"+name+"/"+name+"_test.go"] = "package " + name + "\n\nimport \"testing\"\n\nfunc TestReads(t *testing.T) {\n\t_ = \"../../docs/shared.md\"\n}\n"
	}
	for _, name := range []string{"wa", "wb"} {
		base["pkg/"+name+"/"+name+"_test.go"] = "package " + name + "\n\nimport \"testing\"\n\nconst doc = \"../../docs/shared.md\"\n\nfunc TestW(t *testing.T) {}\n"
	}
	calls, rs := singleReaderCall(t, base, "docs/shared.md", "# b\n")
	ran := 0
	for _, c := range calls {
		ran += len(c.pkgs)
	}
	if ran != MaxReaderPackages || !advisoryWith(rs, "LAND_READER_UNCHECKED", "pkg/wb") {
		t.Fatalf("want %d run with one whole package filling the budget and pkg/wb unchecked, got %d: %s", MaxReaderPackages, ran, Format(rs))
	}
}

func TestReaderBuildConstrainedSiblingRunsWhole(t *testing.T) {
	calls, rs := singleReaderCall(t, map[string]string{
		"docs/seed-data.md":   "# a\n",
		"pkg/b/store.go":      "package b\n\nfunc Seed() string { return \"../../docs/seed-data.md\" }\n",
		"pkg/b/store_test.go": "//go:build integration\n\npackage b\n\nimport \"testing\"\n\nfunc TestStoreIntegration(t *testing.T) { _ = Seed() }\n",
		"pkg/b/open_test.go":  "package b\n\nimport \"testing\"\n\nfunc TestOpen(t *testing.T) {}\n",
	}, "docs/seed-data.md", "# b\n")
	if len(calls) != 1 || calls[0].run != "" || !advisoryWith(rs, "LAND_READER_WHOLE_PACKAGE", "build constraint") {
		t.Fatalf("a selected test under a build constraint must run the package whole, got %+v %s", calls, Format(rs))
	}
}

func TestReaderTransitiveInitReachingPathRunsWhole(t *testing.T) {
	calls, rs := singleReaderCall(t, map[string]string{
		"docs/init-data.md":  "# a\n",
		"pkg/i/init.go":      "package i\n\nconst dataPath = \"../../docs/init-data.md\"\n\nvar loaded string\n\nfunc init() { loaded = dataPath }\n",
		"pkg/i/init_test.go": "package i\n\nimport \"testing\"\n\nfunc TestPathConst(t *testing.T) { _ = dataPath }\n\nfunc TestUsesInit(t *testing.T) { _ = loaded }\n",
	}, "docs/init-data.md", "# b\n")
	if len(calls) != 1 || calls[0].run != "" || !advisoryWith(rs, "LAND_READER_WHOLE_PACKAGE", "TestMain, init") {
		t.Fatalf("init reaching a changed path transitively must run the package whole, got %+v %s", calls, Format(rs))
	}
}

func TestReaderBlankVarHittingPathRunsWhole(t *testing.T) {
	calls, rs := singleReaderCall(t, map[string]string{
		"docs/blank-data.md": "# a\n",
		"pkg/u/u.go":         "package u\n\nvar _ = \"../../docs/blank-data.md\"\n",
		"pkg/u/u_test.go":    "package u\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) { _ = 1 }\n\nfunc TestB(t *testing.T) {}\n",
	}, "docs/blank-data.md", "# b\n")
	if len(calls) != 1 || calls[0].run != "" || !advisoryWith(rs, "LAND_READER_WHOLE_PACKAGE", "unnamed declaration") {
		t.Fatalf("blank var naming a changed path must run the package whole, got %+v %s", calls, Format(rs))
	}
}
