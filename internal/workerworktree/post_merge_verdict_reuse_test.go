package workerworktree

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func runPostMergeReuseLand(t *testing.T, g *fakeGit, closure []string, ran *int) (Result, *LandCostReceipt) {
	t.Helper()
	t.Setenv(CandidatePoolEnv, "off")
	stubCASSleep(t)
	cfg := landConfig{
		resources:     func() landResourceSample { return landResourceSample{} },
		verifyClosure: closure,
	}
	tracker := newLandProgressTracker(cfg)
	cfg.tracker = tracker
	verify := func(string) (bool, string) {
		*ran++
		return true, ""
	}
	res, handled := landIsolated("/trunk", "/wt",
		"diff --git a/x.go b/x.go\n@@\n-o\n+n\n", writeMsg(t, "s"), []string{"x.go"},
		verify, g.run, g.runEnv, cfg, "base")
	if !handled {
		t.Fatalf("isolated land must be handled: %+v", res)
	}
	return res, tracker.receipt()
}

func TestIsolatedLandRunsVerifyOnce(t *testing.T) {
	root := t.TempDir()
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", root}, args...)...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	runGit("init", "-q", "-b", "main")
	runGit("config", "user.name", "Test")
	runGit("config", "user.email", "test@example.com")
	runGit("config", "commit.gpgsign", "false")
	if err := os.WriteFile(filepath.Join(root, "hello.txt"), []byte("seed\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "hello.txt")
	runGit("commit", "-q", "-m", "seed")
	base := TrunkHeadSHA(root, nil)
	prep := Prepare(root, "once", "verify-once", base, t.TempDir(), nil)
	if !prep.OK {
		t.Fatalf("prepare: %+v", prep)
	}
	t.Cleanup(func() { _ = Reap(root, prep.Path, nil) })
	if err := os.WriteFile(filepath.Join(prep.Path, "hello.txt"), []byte("updated\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	msgFile := writeMsg(t, "chore: single verify pass")
	calls := 0
	verify := func(string) (bool, string) {
		calls++
		return true, ""
	}
	res := Land(root, prep.Path, base, msgFile, []string{"hello.txt"}, verify, nil)
	if !res.OK || !res.Committed {
		t.Fatalf("isolated land failed: %+v", res)
	}
	if calls != 1 {
		t.Fatalf("isolated land verify calls = %d, want 1", calls)
	}
}

func TestPostMergeVerifyReusedOnNonGoTrunkMove(t *testing.T) {
	ran := 0
	res, receipt := runPostMergeReuseLand(t,
		prospectiveReuseFake("docs/notes.md\nREADME.md\n"),
		nil, &ran)
	if !res.OK || !res.Committed {
		t.Fatalf("retry after lost CAS must land: %+v", res)
	}
	if ran != 1 {
		t.Fatalf("non-Go trunk delta must reuse verdict, got verify runs = %d", ran)
	}
	if n := countPhase(receipt, "post-merge-validation"); n != 1 {
		t.Fatalf("post-merge-validation phases = %d, want 1: %+v", n, receipt.Phases)
	}
}

func TestPostMergeVerifyReusedOnDisjointClosureTrunkMove(t *testing.T) {
	ran := 0
	res, receipt := runPostMergeReuseLand(t,
		prospectiveReuseFake("internal/other/file.go\n"),
		[]string{"pkg/calc/**"}, &ran)
	if !res.OK || !res.Committed {
		t.Fatalf("retry after lost CAS must land: %+v", res)
	}
	if ran != 1 {
		t.Fatalf("disjoint closure trunk delta must reuse verdict, got verify runs = %d", ran)
	}
	if n := countPhase(receipt, "post-merge-validation"); n != 1 {
		t.Fatalf("post-merge-validation phases = %d, want 1: %+v", n, receipt.Phases)
	}
}

func TestPostMergeVerifyRerunsOnOverlappingOrGoTrunkMove(t *testing.T) {
	t.Run("go-move-without-closure", func(t *testing.T) {
		ran := 0
		res, receipt := runPostMergeReuseLand(t,
			prospectiveReuseFake("pkg/calc/calc.go\n"),
			nil, &ran)
		if !res.OK || !res.Committed {
			t.Fatalf("retry after lost CAS must land: %+v", res)
		}
		if ran != 2 {
			t.Fatalf("Go trunk delta without closure must re-verify, got runs = %d", ran)
		}
		if n := countPhase(receipt, "post-merge-validation"); n != 2 {
			t.Fatalf("post-merge-validation phases = %d, want 2: %+v", n, receipt.Phases)
		}
	})

	t.Run("go-move-inside-closure", func(t *testing.T) {
		ran := 0
		res, receipt := runPostMergeReuseLand(t,
			prospectiveReuseFake("pkg/calc/calc.go\n"),
			[]string{"pkg/calc/**"}, &ran)
		if !res.OK || !res.Committed {
			t.Fatalf("retry after lost CAS must land: %+v", res)
		}
		if ran != 2 {
			t.Fatalf("overlapping closure trunk delta must re-verify, got runs = %d", ran)
		}
		if n := countPhase(receipt, "post-merge-validation"); n != 2 {
			t.Fatalf("post-merge-validation phases = %d, want 2: %+v", n, receipt.Phases)
		}
	})
}

func TestPathsTouchGoBuild(t *testing.T) {
	cases := []struct {
		paths []string
		want  bool
	}{
		{[]string{"docs/foo.md"}, false},
		{[]string{"README.md", "docs/notes.txt"}, false},
		{[]string{"internal/foo/README.md"}, false},
		{[]string{"docs/foo.md", "cmd/fak/main.go"}, true},
		{[]string{"go.mod"}, true},
		{[]string{"go.sum"}, true},
		{[]string{"go.work"}, true},
		{[]string{"internal/compute/kernel.cu"}, true},
		{[]string{"Makefile"}, true},
		{[]string{"internal/foo/testdata/case.md"}, true},
		{[]string{"internal/foo/embed/prompt.md"}, true},
		{[]string{"internal/foo"}, true},
		{nil, true},
	}
	for _, tc := range cases {
		if got := PathsTouchGoBuild(tc.paths); got != tc.want {
			t.Errorf("PathsTouchGoBuild(%v) = %v, want %v", tc.paths, got, tc.want)
		}
	}
}
