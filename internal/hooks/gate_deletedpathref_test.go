package hooks

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

type dprGrep struct {
	index map[string]string
	fail  bool
	calls int
}

func (g *dprGrep) run(_ context.Context, _ string, args ...string) (string, int, error) {
	g.calls++
	if g.fail {
		return "", 0, errors.New("git not executable")
	}
	if len(args) == 0 || args[0] != "grep" {
		return "", 0, nil
	}
	pat := ""
	cached := false
	for i, a := range args {
		if a == "-f" && i+1 < len(args) {
			pat = args[i+1]
		}
		if a == "--cached" {
			cached = true
		}
	}
	raw, err := os.ReadFile(pat)
	if err != nil {
		return "", 0, err
	}
	var needles []string
	for _, n := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if n != "" {
			needles = append(needles, n)
		}
	}
	prefix := ""
	if !cached {
		prefix = args[len(args)-2] + ":"
	}
	paths := make([]string, 0, len(g.index))
	for p := range g.index {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	var b strings.Builder
	for _, p := range paths {
		for i, line := range strings.Split(g.index[p], "\n") {
			for _, n := range needles {
				if strings.Contains(line, n) {
					b.WriteString(prefix + p + "\x00" + strconv.Itoa(i+1) + "\x00" + line + "\n")
					break
				}
			}
		}
	}
	if b.Len() == 0 {
		return "", 1, nil
	}
	return b.String(), 0, nil
}

func dprView(g *dprGrep, deleted, renamedFrom []string) *StagedDiff {
	gone := map[string]bool{}
	for _, p := range append(append([]string(nil), deleted...), renamedFrom...) {
		gone[p] = true
	}
	index := make([]string, 0, len(g.index))
	for p := range g.index {
		if !gone[p] {
			index = append(index, p)
		}
	}
	sort.Strings(index)
	return &StagedDiff{
		Root:             "root",
		run:              g.run,
		ctx:              context.Background(),
		Treeish:          ":",
		DeletedPaths:     deleted,
		RenamedFromPaths: renamedFrom,
		IndexPaths:       index,
		AddedByFile:      map[string][]AddedLine{},
		fileCache:        map[string]fileEntry{},
	}
}

func dprFindingFiles(fs []Finding) []string {
	out := []string{}
	for _, f := range fs {
		out = append(out, f.File)
	}
	return out
}

// fak-test:justify why=contract when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=50ms lane=default
func TestDeletedPathRef_Table(t *testing.T) {
	cases := []struct {
		name        string
		index       map[string]string
		deleted     []string
		renamedFrom []string
		wantFiles   []string
		wantDetail  []string
		wantNoFinds bool
	}{
		{
			name: "joined Go test reference by basename fires",
			index: map[string]string{
				"internal/clonescan/scorecard_drift_test.go": "// see tools/code_slop_scorecard.py kpi\n" +
					"var scorecardRelPath = filepath.Join(\"..\", \"..\", \"tools\", \"code_slop_scorecard.py\")\n",
			},
			deleted:    []string{"tools/code_slop_scorecard.py"},
			wantFiles:  []string{"tools/code_slop_scorecard.py"},
			wantDetail: []string{"internal/clonescan/scorecard_drift_test.go:2"},
		},
		{
			name: "Makefile recipe with the full path fires",
			index: map[string]string{
				"Makefile": "check:\n\tpython3 tools/check_index_sync.py --audit-tree\n",
			},
			deleted:    []string{"tools/check_index_sync.py"},
			wantFiles:  []string{"tools/check_index_sync.py"},
			wantDetail: []string{"Makefile:2"},
		},
		{
			name: "prose-only mention is clean",
			index: map[string]string{
				"docs/repo-guard.md": "The guard lives in tools/repo_guard.py and runs on push.\n",
				"README.md":          "See repo_guard.py for the rules.\n",
			},
			deleted:     []string{"tools/repo_guard.py"},
			wantNoFinds: true,
		},
		{
			name: "same basename survives elsewhere: bare basename is silent",
			index: map[string]string{
				"internal/b/helpers.go": "package b\n",
				"internal/c/use.go":     "name := \"helpers.go\"\n",
			},
			deleted:     []string{"internal/a/helpers.go"},
			wantNoFinds: true,
		},
		{
			name: "same basename survives elsewhere: full path still fires",
			index: map[string]string{
				"internal/b/helpers.go": "package b\n",
				"internal/c/use.go":     "data := \"internal/a/helpers.go\"\n",
			},
			deleted:    []string{"internal/a/helpers.go"},
			wantFiles:  []string{"internal/a/helpers.go"},
			wantDetail: []string{"internal/c/use.go:1"},
		},
		{
			name: "token boundary: my_repo_guard.py is not repo_guard.py",
			index: map[string]string{
				"scripts/x.sh": "run my_repo_guard.py --all\n",
			},
			deleted:     []string{"tools/repo_guard.py"},
			wantNoFinds: true,
		},
		{
			name: "rename leaves the old path referenced",
			index: map[string]string{
				"tools/new_name.py": "print(1)\n",
				"Makefile":          "check:\n\tpython3 tools/old_name.py\n",
			},
			renamedFrom: []string{"tools/old_name.py"},
			wantFiles:   []string{"tools/old_name.py"},
			wantDetail:  []string{"Makefile:2"},
		},
		{
			name: "rename with references updated is clean",
			index: map[string]string{
				"tools/new_name.py": "print(1)\n",
				"Makefile":          "check:\n\tpython3 tools/new_name.py\n",
			},
			renamedFrom: []string{"tools/old_name.py"},
			wantNoFinds: true,
		},
		{
			name: "referencer removed in the same commit is clean",
			index: map[string]string{
				"tools/x_check.py": "print(1)\n",
			},
			deleted:     []string{"tools/check_index_sync.py", "Makefile"},
			wantNoFinds: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &dprGrep{index: tc.index}
			if tc.name == "referencer removed in the same commit is clean" {
				g.index["Makefile"] = "check:\n\tpython3 tools/check_index_sync.py\n"
			}
			d := dprView(g, tc.deleted, tc.renamedFrom)
			findings, err := CheckDeletedPathRef(d)
			if err != nil {
				t.Fatalf("CheckDeletedPathRef: %v", err)
			}
			if tc.wantNoFinds {
				if len(findings) != 0 {
					t.Fatalf("want no findings, got %+v", findings)
				}
				return
			}
			got := dprFindingFiles(findings)
			if strings.Join(got, ",") != strings.Join(tc.wantFiles, ",") {
				t.Fatalf("finding files = %v, want %v (findings %+v)", got, tc.wantFiles, findings)
			}
			for i, want := range tc.wantDetail {
				if !strings.Contains(findings[i].Detail, want) {
					t.Errorf("finding %d detail %q does not name %q", i, findings[i].Detail, want)
				}
			}
			for _, f := range findings {
				if f.Gate != deletedPathRefGate {
					t.Errorf("finding gate = %q, want %q", f.Gate, deletedPathRefGate)
				}
			}
		})
	}
}

// fak-test:justify why=invariant when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_EmptyRemovedSetRunsNoGit(t *testing.T) {
	g := &dprGrep{index: map[string]string{"Makefile": "tools/x_check.py\n"}}
	findings, err := CheckDeletedPathRef(dprView(g, nil, nil))
	if err != nil || len(findings) != 0 {
		t.Fatalf("empty removed set: findings=%v err=%v", findings, err)
	}
	if g.calls != 0 {
		t.Fatalf("empty removed set ran %d git command(s), want 0", g.calls)
	}
}

// fak-test:justify why=contract when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=50ms lane=default
func TestDeletedPathRef_HitCapsAreReported(t *testing.T) {
	var deleted []string
	var mk strings.Builder
	for i := 0; i < 25; i++ {
		p := fmt.Sprintf("tools/gen_file_%02d.py", i)
		deleted = append(deleted, p)
		mk.WriteString("\tpython3 " + p + "\n")
	}
	g := &dprGrep{index: map[string]string{"Makefile": mk.String()}}
	findings, err := CheckDeletedPathRef(dprView(g, deleted, nil))
	if err != nil {
		t.Fatalf("CheckDeletedPathRef: %v", err)
	}
	if len(findings) != deletedPathRefMaxFindings+1 {
		t.Fatalf("got %d findings, want %d (cap plus one summary)", len(findings), deletedPathRefMaxFindings+1)
	}
	summary := findings[len(findings)-1]
	if !strings.Contains(summary.Detail, "5 more deleted or renamed path(s)") {
		t.Errorf("summary does not count the omitted paths: %q", summary.Detail)
	}

	var many strings.Builder
	for i := 0; i < 8; i++ {
		many.WriteString("run tools/gen_file_many.py\n")
	}
	g2 := &dprGrep{index: map[string]string{"scripts/all.sh": many.String()}}
	findings, err = CheckDeletedPathRef(dprView(g2, []string{"tools/gen_file_many.py"}, nil))
	if err != nil || len(findings) != 1 {
		t.Fatalf("findings=%v err=%v", findings, err)
	}
	if !strings.Contains(findings[0].Detail, "(+3 more)") {
		t.Errorf("per-path cap not reported: %q", findings[0].Detail)
	}
	if n := strings.Count(findings[0].Detail, "scripts/all.sh:"); n != deletedPathRefMaxRefs {
		t.Errorf("named %d references, want %d", n, deletedPathRefMaxRefs)
	}
}

// fak-test:justify why=invariant when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_GitFailureIsCouldNotRun(t *testing.T) {
	g := &dprGrep{index: map[string]string{"Makefile": "tools/check_index_sync.py\n"}, fail: true}
	findings, err := CheckDeletedPathRef(dprView(g, []string{"tools/check_index_sync.py"}, nil))
	if !errors.Is(err, ErrCouldNotRun) {
		t.Fatalf("err = %v, want ErrCouldNotRun", err)
	}
	if len(findings) != 0 {
		t.Fatalf("a failed read must not produce findings: %v", findings)
	}
}

func dprGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v\n%s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}

func dprGateCheck(t *testing.T) func(*StagedDiff) ([]Finding, error) {
	t.Helper()
	for _, g := range PreCommitGates() {
		if g.Name == deletedPathRefGate {
			return g.Check
		}
	}
	t.Fatalf("%s is not registered in PreCommitGates()", deletedPathRefGate)
	return nil
}

// fak-test:justify why=integration when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime slow est=3s lane=default
func TestDeletedPathRef_StagedRepoThroughHookEntry(t *testing.T) {
	dir := initTempRepo(t, map[string]string{
		"tools/check_index_sync.py": "print(1)\n",
		"Makefile":                  "check:\n\tpython3 tools/check_index_sync.py --audit-tree\n",
	})
	dprGit(t, dir, "commit", "-q", "-m", "init")
	if err := os.Remove(filepath.Join(dir, "tools", "check_index_sync.py")); err != nil {
		t.Fatal(err)
	}
	dprGit(t, dir, "add", "-A")

	d, err := ReadStagedDiffWithin(context.Background(), dir)
	if err != nil {
		t.Fatalf("ReadStagedDiffWithin: %v", err)
	}
	findings, err := dprGateCheck(t)(d)
	if err != nil {
		t.Fatalf("gate: %v", err)
	}
	if len(findings) != 1 || findings[0].File != "tools/check_index_sync.py" {
		t.Fatalf("findings = %+v, want one for tools/check_index_sync.py", findings)
	}
	if !strings.Contains(findings[0].Detail, "Makefile:2") {
		t.Errorf("detail does not cite Makefile:2: %q", findings[0].Detail)
	}
	if findings[0].View != ViewLandsTree {
		t.Errorf("view = %q, want %q (the gate is LANDS_TREE)", findings[0].View, ViewLandsTree)
	}
}

// fak-test:justify why=integration when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime slow est=3s lane=default
func TestDeletedPathRef_StagedRenameThroughHookEntry(t *testing.T) {
	dir := initTempRepo(t, map[string]string{
		"tools/old_name.py": "print(1)\n",
		"Makefile":          "check:\n\tpython3 tools/old_name.py\n",
	})
	dprGit(t, dir, "commit", "-q", "-m", "init")
	dprGit(t, dir, "mv", "tools/old_name.py", "tools/new_name.py")

	d, err := ReadStagedDiffWithin(context.Background(), dir)
	if err != nil {
		t.Fatalf("ReadStagedDiffWithin: %v", err)
	}
	findings, err := dprGateCheck(t)(d)
	if err != nil {
		t.Fatalf("gate: %v", err)
	}
	if len(findings) != 1 || findings[0].File != "tools/old_name.py" {
		t.Fatalf("findings = %+v, want one for the renamed-away tools/old_name.py", findings)
	}
}

// fak-test:justify why=integration when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime slow est=5s lane=default
func TestDeletedPathRef_RangeReplayTwoCommits(t *testing.T) {
	dir := initTempRepo(t, map[string]string{
		"tools/gen_check.py": "print(1)\n",
		"tools/keep_me.py":   "print(2)\n",
		"Makefile":           "check:\n\tpython3 tools/gen_check.py\n\tpython3 tools/keep_me.py\n",
	})
	dprGit(t, dir, "commit", "-q", "-m", "init")
	base := dprGit(t, dir, "rev-parse", "HEAD")

	if err := os.Remove(filepath.Join(dir, "tools", "gen_check.py")); err != nil {
		t.Fatal(err)
	}
	dprGit(t, dir, "add", "-A")
	dprGit(t, dir, "commit", "-q", "-m", "drop gen_check")
	tip := dprGit(t, dir, "rev-parse", "HEAD")

	d, err := ReadRangeDiff(dir, base, tip)
	if err != nil {
		t.Fatalf("ReadRangeDiff: %v", err)
	}
	findings, err := CheckDeletedPathRef(d)
	if err != nil {
		t.Fatalf("gate over range: %v", err)
	}
	if len(findings) != 1 || findings[0].File != "tools/gen_check.py" {
		t.Fatalf("range findings = %+v, want one for tools/gen_check.py", findings)
	}

	base2 := tip
	if err := os.Remove(filepath.Join(dir, "tools", "keep_me.py")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "Makefile"), []byte("check:\n\ttrue\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	dprGit(t, dir, "add", "-A")
	dprGit(t, dir, "commit", "-q", "-m", "drop keep_me and its recipe")
	tip2 := dprGit(t, dir, "rev-parse", "HEAD")

	d2, err := ReadRangeDiff(dir, base2, tip2)
	if err != nil {
		t.Fatalf("ReadRangeDiff: %v", err)
	}
	findings, err = CheckDeletedPathRef(d2)
	if err != nil || len(findings) != 0 {
		t.Fatalf("clean range: findings=%+v err=%v", findings, err)
	}
}

// fak-test:justify why=integration when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime integration est=60s lane=optin
func TestDeletedPathRef_IncidentReplay(t *testing.T) {
	repo := os.Getenv("FAK_DPR_REPLAY_REPO")
	if repo == "" {
		t.Skip("set FAK_DPR_REPLAY_REPO to replay a commit from a real repository")
	}
	commit := os.Getenv("FAK_DPR_REPLAY_COMMIT")
	if commit == "" {
		t.Fatal("FAK_DPR_REPLAY_COMMIT must name the commit to replay")
	}
	tip := dprGit(t, repo, "rev-parse", "--verify", commit+"^{commit}")
	base := dprGit(t, repo, "rev-parse", "--verify", tip+"^")
	d, err := ReadRangeDiff(repo, base, tip)
	if err != nil {
		t.Fatalf("ReadRangeDiff(%s..%s): %v", base, tip, err)
	}
	findings, err := CheckDeletedPathRef(d)
	if err != nil {
		t.Fatalf("gate over range: %v", err)
	}
	t.Logf("commit %s: %d finding(s)", tip, len(findings))
	for _, f := range findings {
		t.Logf("FINDING %s: %s", f.File, f.Detail)
	}
	if want := os.Getenv("FAK_DPR_EXPECT_FILE"); want != "" {
		found := false
		for _, f := range findings {
			if f.File == want {
				found = true
			}
		}
		if !found {
			t.Errorf("expected a finding for %s", want)
		}
	}
	if ref := os.Getenv("FAK_DPR_EXPECT_REF"); ref != "" {
		named := false
		for _, f := range findings {
			if strings.Contains(f.Detail, ref) {
				named = true
			}
		}
		if !named {
			t.Errorf("expected a finding that names %s", ref)
		}
	}
	if os.Getenv("FAK_DPR_EXPECT_CLEAN") == "1" && len(findings) != 0 {
		t.Errorf("expected a clean replay, got %d finding(s)", len(findings))
	}
}

// fak-test:justify why=regression when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=50ms lane=default
func TestDeletedPathRef_FullPathNeedleBoundary(t *testing.T) {
	cases := []struct {
		name    string
		index   map[string]string
		deleted []string
		wantN   int
	}{
		{
			name:    "root-level main.go is not cmd/x/main.go",
			index:   map[string]string{"scripts/build.sh": "go run cmd/x/main.go\n", "cmd/x/main.go": "package main\n"},
			deleted: []string{"main.go"},
			wantN:   0,
		},
		{
			name:    "tools/check.py is not internal/tools/check.py",
			index:   map[string]string{"Makefile": "check:\n\tpython3 internal/tools/check.py\n", "internal/tools/check.py": "print(1)\n"},
			deleted: []string{"tools/check.py"},
			wantN:   0,
		},
		{
			name:    "dot-dot prefix still names the removed path",
			index:   map[string]string{"Makefile": "check:\n\tpython3 ../../tools/gen_check.py\n"},
			deleted: []string{"tools/gen_check.py"},
			wantN:   1,
		},
		{
			name:    "dot-slash prefix still names the removed path",
			index:   map[string]string{"Makefile": "check:\n\tpython3 ./tools/gen_check.py\n"},
			deleted: []string{"tools/gen_check.py"},
			wantN:   1,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &dprGrep{index: tc.index}
			findings, err := CheckDeletedPathRef(dprView(g, tc.deleted, nil))
			if err != nil {
				t.Fatalf("CheckDeletedPathRef: %v", err)
			}
			if len(findings) != tc.wantN {
				t.Fatalf("findings = %+v, want %d", findings, tc.wantN)
			}
		})
	}
}

// fak-test:justify why=contract when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_JSONConfigInScopeJSONLExcluded(t *testing.T) {
	g := &dprGrep{index: map[string]string{
		"tools/videogen/render.json": "{\"image\": \"../../visuals/hero.png\"}\n",
		"logs/run.jsonl":             "{\"script\": \"tools/gen_check.py\"}\n",
	}}
	findings, err := CheckDeletedPathRef(dprView(g, []string{"visuals/hero.png", "tools/gen_check.py"}, nil))
	if err != nil {
		t.Fatalf("CheckDeletedPathRef: %v", err)
	}
	got := dprFindingFiles(findings)
	if strings.Join(got, ",") != "visuals/hero.png" {
		t.Fatalf("finding files = %v, want only visuals/hero.png (json in scope, jsonl excluded)", got)
	}
}

// fak-test:justify why=regression when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_StarLineCommentRules(t *testing.T) {
	cases := []struct {
		name  string
		text  string
		wantN int
	}{
		{"pointer assignment is a reference", "\t*p = \"tools/gen_check.py\"\n", 1},
		{"block-comment continuation is not", " * see tools/gen_check.py for the port\n", 0},
		{"bare star continuation is not", "*\n", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &dprGrep{index: map[string]string{"internal/x/x.go": tc.text}}
			findings, err := CheckDeletedPathRef(dprView(g, []string{"tools/gen_check.py"}, nil))
			if err != nil {
				t.Fatalf("CheckDeletedPathRef: %v", err)
			}
			if len(findings) != tc.wantN {
				t.Fatalf("findings = %+v, want %d", findings, tc.wantN)
			}
		})
	}
}

// fak-test:justify why=invariant when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=50ms lane=default
func TestDeletedPathRef_LargeRemovedSetIsCappedAndBounded(t *testing.T) {
	removed := func(n int) []string {
		out := make([]string, 0, n)
		for i := 0; i < n; i++ {
			out = append(out, fmt.Sprintf("tools/gen_file_%03d.py", i))
		}
		return out
	}
	index := map[string]string{"Makefile": "check:\n\tpython3 tools/gen_file_001.py\n"}

	g := &dprGrep{index: index}
	d := dprView(g, removed(400), nil)
	findings, err := CheckDeletedPathRef(d)
	if err != nil {
		t.Fatalf("400 paths: %v", err)
	}
	if len(findings) != 0 {
		t.Fatalf("400 paths: want no finding (unsearched commit must not refuse in block mode), got %+v", findings)
	}
	if n, unit, ok := d.Candidates(deletedPathRefGate); !ok || n != 0 || !strings.Contains(unit, "not searched") {
		t.Fatalf("400 paths: candidate note = (%d, %q, %v), want 0 with a not-searched unit", n, unit, ok)
	}
	if g.calls != 0 {
		t.Fatalf("400 paths ran %d git call(s), want 0", g.calls)
	}

	g = &dprGrep{index: index}
	findings, err = CheckDeletedPathRef(dprView(g, removed(256), nil))
	if err != nil {
		t.Fatalf("256 paths: %v", err)
	}
	if len(findings) != 1 || findings[0].File != "tools/gen_file_001.py" {
		t.Fatalf("256 paths: want the referenced path, got %+v", findings)
	}
	if g.calls != 1 {
		t.Fatalf("256 paths ran %d git call(s), want 1", g.calls)
	}
}

// fak-test:justify why=regression when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_ExtensionlessPathIsNotPrefixOfSibling(t *testing.T) {
	cases := []struct {
		name  string
		text  string
		wantN int
	}{
		{"sibling with an extension is not a reference", "check:\n\tpython3 tools/check.py\n", 0},
		{"sentence-final period is a reference", "run tools/check.\n", 1},
		{"bare extensionless path is a reference", "\ttools/check --all\n", 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &dprGrep{index: map[string]string{"Makefile": tc.text, "tools/check.py": "print(1)\n"}}
			findings, err := CheckDeletedPathRef(dprView(g, []string{"tools/check"}, nil))
			if err != nil {
				t.Fatalf("CheckDeletedPathRef: %v", err)
			}
			if len(findings) != tc.wantN {
				t.Fatalf("findings = %+v, want %d", findings, tc.wantN)
			}
		})
	}
}

// fak-test:justify why=contract when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_GoDirectivesAreReferencesPlainCommentsAreNot(t *testing.T) {
	cases := []struct {
		name  string
		text  string
		wantN int
	}{
		{"go:generate names the removed file", "//go:generate python3 tools/gen_check.py\n", 1},
		{"go:embed names the removed file", "//go:embed tools/gen_check.py\n", 1},
		{"plain line comment is not", "// see tools/gen_check.py\n", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &dprGrep{index: map[string]string{"gen.go": "package x\n\n" + tc.text}}
			findings, err := CheckDeletedPathRef(dprView(g, []string{"tools/gen_check.py"}, nil))
			if err != nil {
				t.Fatalf("CheckDeletedPathRef: %v", err)
			}
			if len(findings) != tc.wantN {
				t.Fatalf("findings = %+v, want %d", findings, tc.wantN)
			}
		})
	}
}

// fak-test:justify why=contract when=changed:internal/hooks/gate_deletedpathref*.go
// fak-test:runtime fast est=10ms lane=default
func TestDeletedPathRef_BackslashFormReference(t *testing.T) {
	cases := []struct {
		name  string
		text  string
		wantN int
	}{
		{"single backslash form, short basename", "python tools\\run.py\n", 1},
		{"dot-dot backslash prefix", "python ..\\..\\tools\\run.py\n", 1},
		{"longer backslash path is a different file", "python internal\\tools\\run.py\n", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &dprGrep{index: map[string]string{"build.ps1": tc.text}}
			findings, err := CheckDeletedPathRef(dprView(g, []string{"tools/run.py"}, nil))
			if err != nil {
				t.Fatalf("CheckDeletedPathRef: %v", err)
			}
			if len(findings) != tc.wantN {
				t.Fatalf("findings = %+v, want %d", findings, tc.wantN)
			}
		})
	}
}
