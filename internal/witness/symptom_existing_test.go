package witness

import (
	"context"
	"errors"
	"regexp"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

type existRig struct {
	cand, par string
	tests     map[string]map[string]string
	seq       map[string][]string
	raw       map[string]existRaw
	firstRaw  map[string]existRaw
	calls     int
}

type existRaw struct {
	out  string
	code int
}

const existNameOnly = "pkg/calc.go\n"

func newExistRig(parent, candidate map[string]string) *existRig {
	return &existRig{
		cand:     "cand-tree",
		par:      "par-tree",
		tests:    map[string]map[string]string{"cand": candidate, "par": parent},
		seq:      map[string][]string{},
		raw:      map[string]existRaw{},
		firstRaw: map[string]existRaw{},
	}
}

func (f *existRig) where(dir string) string {
	switch dir {
	case f.cand:
		return "cand"
	case f.par:
		return "par"
	}
	return "other"
}

func (f *existRig) exec(_ context.Context, dir string, argv ...string) (string, int, error) {
	run := ""
	for i, a := range argv {
		if a == "-run" && i+1 < len(argv) {
			run = argv[i+1]
		}
	}
	if run == "" {
		return "", 0, nil
	}
	f.calls++
	where := f.where(dir)
	if r, ok := f.firstRaw[where]; ok {
		delete(f.firstRaw, where)
		return r.out, r.code, nil
	}
	if r, ok := f.raw[where]; ok {
		return r.out, r.code, nil
	}
	sel, err := regexp.Compile(run)
	if err != nil {
		return "", 0, err
	}
	var b strings.Builder
	code := 0
	for name, verdict := range f.tests[where] {
		if !sel.MatchString(name) {
			continue
		}
		key := where + "|" + name
		if s := f.seq[key]; len(s) > 0 {
			verdict = s[0]
			f.seq[key] = s[1:]
		}
		if verdict == "absent" {
			continue
		}
		b.WriteString(`{"Action":"run","Package":"m/pkg","Test":"` + name + `"}` + "\n")
		switch verdict {
		case "pass":
			b.WriteString(`{"Action":"pass","Package":"m/pkg","Test":"` + name + `"}` + "\n")
		case "skip":
			b.WriteString(`{"Action":"skip","Package":"m/pkg","Test":"` + name + `"}` + "\n")
		case "fail":
			b.WriteString(`{"Action":"output","Package":"m/pkg","Test":"` + name + `","Output":"    calc_test.go:7: ` + name + ` is red\n"}` + "\n")
			b.WriteString(`{"Action":"fail","Package":"m/pkg","Test":"` + name + `"}` + "\n")
			code = 1
		}
	}
	return b.String(), code, nil
}

type existOpts struct {
	selectors         []string
	pkgs              []string
	nameOnly          string
	noRenamesNameOnly string
	contents          map[string]string
	treeDirs          []string
	mandatory         bool
	baseAncestor      bool
	exec              CommandRunner
	base              string
	ctx               context.Context
	gitFail           bool
}

func existDefaults() existOpts {
	return existOpts{
		selectors: []string{"^TestAdd$"},
		pkgs:      []string{"./pkg"},
		nameOnly:  existNameOnly,
		treeDirs:  []string{"pkg"},
		mandatory: true,
		base:      "par",
	}
}

func hasArg(args []string, want string) bool {
	for _, a := range args {
		if a == want {
			return true
		}
	}
	return false
}

func existResolve(t *testing.T, rig *existRig, o existOpts) (*Resolver, abi.WitnessOutcome, string) {
	t.Helper()
	git := func(_ context.Context, _ string, args ...string) (string, int, error) {
		if o.gitFail {
			return "", 128, errors.New("git unavailable")
		}
		switch {
		case len(args) >= 2 && args[0] == "show" && hasArg(args, "--name-only"):
			names := o.nameOnly
			if hasArg(args, "--no-renames") && o.noRenamesNameOnly != "" {
				names = o.noRenamesNameOnly
			}
			if hasArg(args, "-z") {
				return strings.ReplaceAll(names, "\n", "\x00"), 0, nil
			}
			return names, 0, nil
		case len(args) == 2 && args[0] == "show":
			p := strings.TrimPrefix(args[1], "cand:")
			if c, ok := o.contents[p]; ok {
				return c, 0, nil
			}
			return "package pkg\n", 0, nil
		case len(args) == 3 && args[0] == "cat-file" && args[1] == "-t":
			dir := strings.TrimPrefix(args[2], "cand:")
			for _, d := range o.treeDirs {
				if d == dir {
					return "tree\n", 0, nil
				}
			}
			return "", 128, nil
		case len(args) == 3 && args[0] == "rev-parse" && args[2] == "HEAD^{commit}":
			return "cand\n", 0, nil
		case len(args) == 3 && args[0] == "rev-parse" && args[2] == "cand^":
			return "par\n", 0, nil
		case len(args) == 4 && args[0] == "merge-base" && args[1] == "--is-ancestor":
			if o.baseAncestor {
				return "", 0, nil
			}
			return "", 1, nil
		case len(args) == 3 && args[0] == "rev-parse" && args[2] == o.base+"^{commit}":
			return o.base + "\n", 0, nil
		}
		return "", 128, nil
	}
	ctx := WithExecutionMaterializer(context.Background(), func(_ context.Context, _ string, ref string) (string, func(), error) {
		switch ref {
		case "cand":
			return rig.cand, func() {}, nil
		case "par":
			return rig.par, func() {}, nil
		}
		return "", func() {}, errors.New("unexpected scratch ref " + ref)
	})
	if o.ctx != nil {
		ctx = o.ctx
	}
	exec := rig.exec
	if o.exec != nil {
		exec = o.exec
	}
	r := NewWithRunners(git, exec, t.TempDir()).WithSymptomTests(o.selectors).WithSymptomExistingPackages(o.pkgs).WithSymptomExistingBase(o.base)
	outcome, detail := r.ResolveSymptomWithDetail(ctx, "HEAD", o.mandatory)
	return r, outcome, detail
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingAcceptsRedThenGreen(t *testing.T) {
	rig := newExistRig(
		map[string]string{"TestAdd": "fail", "TestSub": "fail"},
		map[string]string{"TestAdd": "pass", "TestSub": "pass"},
	)
	o := existDefaults()
	o.selectors = []string{"^(TestAdd|TestSub)$"}
	r, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessConfirmed {
		t.Fatalf("outcome = %v (%s), want confirmed", outcome, detail)
	}
	if !strings.Contains(detail, "TestAdd") || !strings.Contains(detail, "TestSub") {
		t.Fatalf("detail = %q", detail)
	}
	if r.SymptomWitnessMode() != SymptomModeExistingTest {
		t.Fatalf("mode = %q, want existing_test", r.SymptomWitnessMode())
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesMixedParentRun(t *testing.T) {
	rig := newExistRig(
		map[string]string{"TestAdd": "fail", "TestSub": "pass"},
		map[string]string{"TestAdd": "pass", "TestSub": "pass"},
	)
	o := existDefaults()
	o.selectors = []string{"^(TestAdd|TestSub)$"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "passed at parent: TestSub") {
		t.Fatalf("outcome = %v (%s), want refuted passed-at-parent for TestSub", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesGreenAtParent(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "pass"}, map[string]string{"TestAdd": "pass"})
	_, outcome, detail := existResolve(t, rig, existDefaults())
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "passed at parent") {
		t.Fatalf("outcome = %v (%s), want refuted passed-at-parent", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesSelectorMatchingNothing(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.selectors = []string{"^TestMissing$"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "matched no") {
		t.Fatalf("outcome = %v (%s), want refuted matched-no", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesCandidateStillRed(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "fail"})
	_, outcome, detail := existResolve(t, rig, existDefaults())
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "candidate selected symptom test failed") {
		t.Fatalf("outcome = %v (%s), want refuted candidate-failed", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesRedNameSkippedAtCandidate(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "skip"})
	_, outcome, detail := existResolve(t, rig, existDefaults())
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "has no pass event") {
		t.Fatalf("outcome = %v (%s), want refuted did-not-pass", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesFlakyParentRed(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	rig.seq["par|TestAdd"] = []string{"fail", "pass"}
	_, outcome, detail := existResolve(t, rig, existDefaults())
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "not reproducible at parent") {
		t.Fatalf("outcome = %v (%s), want refuted not-reproducible", outcome, detail)
	}
	if rig.calls != 3 {
		t.Fatalf("go test invocations = %d, want 3 (candidate, parent, parent rerun)", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesTestdataTouched(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.nameOnly = "pkg/testdata/fixture.json\n"
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "testdata fixtures") {
		t.Fatalf("outcome = %v (%s), want refuted testdata", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("testdata refusal ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesRenameOutOfTestdata(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.nameOnly = "pkg/fixture.json\n"
	o.noRenamesNameOnly = "pkg/testdata/fixture.json\npkg/fixture.json\n"
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "testdata fixtures") {
		t.Fatalf("outcome = %v (%s), want refuted testdata via no-renames listing", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("rename refusal ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesRenameOutOfSelectedDir(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.nameOnly = "pkg/calc.go\n"
	o.noRenamesNameOnly = "pkg/golden.txt\npkg/calc.go\n"
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "expectation files") {
		t.Fatalf("outcome = %v (%s), want refuted expectation via no-renames listing", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("rename refusal ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesExpectationChanges(t *testing.T) {
	cases := map[string]string{
		"go.mod at root":            "go.mod\npkg/calc.go\n",
		"go.sum in a subdir":        "tools/go.sum\npkg/calc.go\n",
		"go.work":                   "go.work\npkg/calc.go\n",
		"non-Go golden in package":  "pkg/golden.txt\npkg/calc.go\n",
		"non-Go below package":      "pkg/sub/data.json\npkg/calc.go\n",
		"non-Go in embed directory": "pkg/embed/x.html\npkg/calc.go\n",
		"suffix _gen.go":            "pkg/foo_gen.go\n",
		"suffix _generated.go":      "pkg/bar_generated.go\n",
		"prefix zz_generated":       "pkg/zz_generated.deepcopy.go\n",
	}
	for name, nameOnly := range cases {
		t.Run(name, func(t *testing.T) {
			rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
			o := existDefaults()
			o.nameOnly = nameOnly
			_, outcome, detail := existResolve(t, rig, o)
			if outcome != abi.WitnessRefuted || !strings.Contains(detail, "expectation files") {
				t.Fatalf("outcome = %v (%s), want refuted expectation-change", outcome, detail)
			}
			if rig.calls != 0 {
				t.Fatalf("refusal ran %d go test invocation(s), want 0", rig.calls)
			}
		})
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesCodeGeneratedHeader(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.nameOnly = "pkg/table.go\n"
	o.contents = map[string]string{"pkg/table.go": "// Code generated by gen. DO NOT EDIT.\npackage pkg\n"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "expectation files") {
		t.Fatalf("outcome = %v (%s), want refuted generated-header", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("generated refusal ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingAllowsOrdinaryGoEdits(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.nameOnly = "pkg/calc.go\npkg/calc_helpers.go\ndocs/readme.md\n"
	o.contents = map[string]string{"pkg/calc.go": "package pkg\n\n// ordinary prose is not a generated header\n"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessConfirmed {
		t.Fatalf("outcome = %v (%s), want confirmed", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesMultiCommitCandidate(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.base = "other"
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "is not the land base") {
		t.Fatalf("outcome = %v (%s), want refuted base-mismatch", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("base mismatch ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesWithoutLandBase(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.base = ""
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "land base not given") {
		t.Fatalf("outcome = %v (%s), want refuted base-unknown", outcome, detail)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingPackageSpellings(t *testing.T) {
	cases := []struct {
		pkg string
		ok  bool
	}{
		{"./pkg", true},
		{"./pkg/sub", true},
		{"./PKG", true},
		{".\\pkg", false},
		{"./pkg\\sub", false},
		{".//pkg", false},
		{"./pkg/", false},
		{"./pkg/./sub", false},
		{"./pkg/../pkg", false},
		{"./../outside", false},
		{"./.", false},
		{"./", false},
		{"./...", false},
		{"./pkg/...", false},
		{"./pkg*", false},
		{"pkg", false},
		{"/pkg", false},
		{"C:/pkg", false},
		{"", false},
	}
	for _, tc := range cases {
		err := ValidateSymptomExistingPackage(tc.pkg)
		if (err == nil) != tc.ok {
			t.Errorf("ValidateSymptomExistingPackage(%q) = %v, want ok=%v", tc.pkg, err, tc.ok)
		}
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesPackageCaseMismatch(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.pkgs = []string{"./PKG"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "not found in candidate tree") {
		t.Fatalf("outcome = %v (%s), want refuted package-not-found for exact case", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("case mismatch ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingRefusesSubtestSelector(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.selectors = []string{"^TestAdd/sub$"}
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || !strings.Contains(detail, "subtest selector not supported") {
		t.Fatalf("outcome = %v (%s), want refuted subtest-selector", outcome, detail)
	}
	if rig.calls != 0 {
		t.Fatalf("subtest selector ran %d go test invocation(s), want 0", rig.calls)
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingAbstainsOnParentTimeout(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	rig.raw["par"] = existRaw{out: `{"Action":"run","Package":"m/pkg","Test":"TestAdd"}` + "\n" + "panic: test timed out after 1s\n", code: 1}
	_, outcome, detail := existResolve(t, rig, existDefaults())
	if outcome != abi.WitnessAbstain || !strings.Contains(detail, "timed out") {
		t.Fatalf("outcome = %v (%s), want abstain timeout", outcome, detail)
	}
}

// fak-test:runtime fast est=1ms
func TestSymptomExistingAbstainsWithoutModeOnGitFailure(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.gitFail = true
	r, outcome, _ := existResolve(t, rig, o)
	if outcome != abi.WitnessAbstain {
		t.Fatalf("outcome = %v, want abstain", outcome)
	}
	if r.SymptomWitnessMode() != "" {
		t.Fatalf("mode = %q, want empty when inspection fails before the rung", r.SymptomWitnessMode())
	}
}

// fak-test:runtime fast est=1ms
func TestSymptomExistingAbstainsOnExpiredBudget(t *testing.T) {
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	o := existDefaults()
	o.ctx = ctx
	r, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessAbstain || !strings.Contains(detail, "budget expired") {
		t.Fatalf("outcome = %v (%s), want abstain on expired budget", outcome, detail)
	}
	if r.SymptomWitnessMode() != SymptomModeExistingTest {
		t.Fatalf("mode = %q, want existing_test", r.SymptomWitnessMode())
	}
}

// fak-test:runtime fast est=10ms
func TestSymptomExistingDisabledKeepsNoChangedTestRefusal(t *testing.T) {
	t.Setenv(SymptomFlagEnv, "")
	rig := newExistRig(map[string]string{"TestAdd": "fail"}, map[string]string{"TestAdd": "pass"})
	o := existDefaults()
	o.mandatory = false
	_, outcome, detail := existResolve(t, rig, o)
	if outcome != abi.WitnessRefuted || detail != "no changed test file" {
		t.Fatalf("outcome = %v (%s), want unchanged no-changed-test refusal", outcome, detail)
	}
}
