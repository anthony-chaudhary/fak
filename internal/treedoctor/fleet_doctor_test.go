package treedoctor

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func wtSig(path, branch string, primary, dirty bool, untracked int, midOp string, unmerged int) WorktreeSignal {
	return WorktreeSignal{
		Path:             path,
		Branch:           branch,
		IsPrimary:        primary,
		Dirty:            dirty,
		Untracked:        untracked,
		MidOp:            midOp,
		UnmergedToMaster: unmerged,
	}
}

func wtSweepSig(path string, primary, dirty bool, untracked int, midOp string, ageSeconds *float64) WorktreeSignal {
	return WorktreeSignal{
		Path:       path,
		IsPrimary:  primary,
		Dirty:      dirty,
		Untracked:  untracked,
		MidOp:      midOp,
		AgeSeconds: ageSeconds,
		Detached:   true,
	}
}

func ptrFloat(v float64) *float64 { return &v }
func ptrStr(v string) *string     { return &v }

func TestFleetIssuesAndSafety(t *testing.T) {
	s := wtSig("/wt/clean", "feature-done", false, false, 0, "", 0)
	if got := IssuesOf(s); len(got) != 0 {
		t.Fatalf("IssuesOf = %v, want empty", got)
	}
	if !SafeToRemove(s) {
		t.Fatal("expected clean non-primary to be safe to remove")
	}

	cases := []struct {
		name string
		sig  WorktreeSignal
	}{
		{"dirty", wtSig("/wt", "b", false, true, 0, "", 0)},
		{"untracked", wtSig("/wt", "b", false, false, 3, "", 0)},
		{"mid-merge", wtSig("/wt", "b", false, false, 0, "merge", 0)},
		{"unmerged", wtSig("/wt", "b", false, false, 0, "", 2)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if len(IssuesOf(tc.sig)) == 0 {
				t.Fatalf("%s should be an issue", tc.name)
			}
			if SafeToRemove(tc.sig) {
				t.Fatalf("%s must not be safe to remove", tc.name)
			}
		})
	}

	if SafeToRemove(wtSig("/main", "master", true, false, 0, "", 0)) {
		t.Fatal("primary must never be safe to remove")
	}
	if !IsCleanMaster(wtSig("/m", "master", false, false, 0, "", 0), "master") {
		t.Fatal("expected clean master")
	}
	if IsCleanMaster(wtSig("/m", "master", false, true, 0, "", 0), "master") {
		t.Fatal("dirty master is not clean")
	}
	if IsCleanMaster(wtSig("/m", "feature", false, false, 0, "", 0), "master") {
		t.Fatal("feature branch is not master")
	}
}

func TestFleetPlanComposition(t *testing.T) {
	t.Run("converged single clean master primary", func(t *testing.T) {
		plan := MakeFleetPlan([]WorktreeSignal{wtSig("/main", "master", true, false, 0, "", 0)}, "", nil, "master")
		if !plan.Converged || plan.Keeper == nil || *plan.Keeper != "/main" || len(plan.Prune) != 0 {
			t.Fatalf("unexpected plan: %+v", plan)
		}
	})

	t.Run("prunes only clean merged keeps blocked", func(t *testing.T) {
		sigs := []WorktreeSignal{
			wtSig("/main", "master", true, false, 0, "", 0),
			wtSig("/obs", "master", false, false, 0, "", 0),
			wtSig("/done", "feature-merged", false, false, 0, "", 0),
			wtSig("/wip", "integrate", false, true, 0, "", 0),
			wtSig("/stuck", "feat", false, false, 0, "merge", 0),
		}
		plan := MakeFleetPlan(sigs, "", nil, "master")
		if plan.Keeper == nil || *plan.Keeper != "/main" {
			t.Fatalf("keeper = %v, want /main", plan.Keeper)
		}
		pruned := map[string]bool{}
		for _, p := range plan.Prune {
			pruned[p.Path] = true
		}
		if !reflect.DeepEqual(pruned, map[string]bool{"/obs": true, "/done": true}) {
			t.Fatalf("pruned = %v", pruned)
		}
		blocked := map[string]bool{}
		for _, b := range plan.Blocked {
			blocked[b.Path] = true
		}
		if !reflect.DeepEqual(blocked, map[string]bool{"/wip": true, "/stuck": true}) {
			t.Fatalf("blocked = %v", blocked)
		}
		if plan.Converged {
			t.Fatal("expected not converged")
		}
	})

	t.Run("primary offtrack keeps master worktree", func(t *testing.T) {
		sigs := []WorktreeSignal{
			wtSig("/main", "fak-v0.1", true, false, 0, "merge", 4),
			wtSig("/obs", "master", false, false, 0, "", 0),
			wtSig("/integrate", "integrate-to-master", false, true, 0, "", 0),
		}
		plan := MakeFleetPlan(sigs, "", nil, "master")
		if !plan.PrimaryOfftrack || plan.Keeper == nil || *plan.Keeper != "/obs" || len(plan.Prune) != 0 {
			t.Fatalf("unexpected plan: %+v", plan)
		}
	})

	t.Run("dirty on master primary is not offtrack", func(t *testing.T) {
		sigs := []WorktreeSignal{
			wtSig("/main", "master", true, true, 6, "", 3),
			wtSig("/stray-a", "", false, false, 0, "", 0),
			wtSig("/stray-b", "", false, false, 0, "", 0),
		}
		plan := MakeFleetPlan(sigs, "", nil, "master")
		if plan.PrimaryOfftrack || plan.NeedsHuman {
			t.Fatalf("dirty on-master primary should not fail: %+v", plan)
		}
		if len(plan.Prune) != 2 {
			t.Fatalf("prune len = %d, want 2", len(plan.Prune))
		}
		if len(plan.Blocked) != 0 {
			t.Fatalf("primary must not be in blocked: %+v", plan.Blocked)
		}
	})

	t.Run("stuck merge on master primary needs human", func(t *testing.T) {
		plan := MakeFleetPlan([]WorktreeSignal{wtSig("/main", "master", true, false, 0, "merge", 0)}, "", nil, "master")
		if plan.PrimaryOfftrack || !plan.NeedsHuman {
			t.Fatalf("expected NeedsHuman on stuck merge: %+v", plan)
		}
	})

	t.Run("allow listed branch retained", func(t *testing.T) {
		sigs := []WorktreeSignal{
			wtSig("/main", "master", true, false, 0, "", 0),
			wtSig("/rel", "fak-v0.1", false, false, 0, "", 6),
		}
		plan := MakeFleetPlan(sigs, "", []string{"fak-v0.1"}, "master")
		if len(plan.Blocked) != 0 || len(plan.Retained) != 1 || plan.Retained[0].Path != "/rel" || plan.NeedsHuman || !plan.Converged {
			t.Fatalf("unexpected allow-list plan: %+v", plan)
		}
	})
}

func TestFleetDeletableBranches(t *testing.T) {
	local := []string{"master", "fak-v0.1", "feature-merged", "feature-wip", "old-merged"}
	merged := map[string]bool{"master": true, "feature-merged": true, "old-merged": true}
	checkedOut := map[string]bool{"master": true, "fak-v0.1": true}
	protected := map[string]bool{"master": true, "fak-v0.1": true}
	got := DeletableBranches(local, protected, checkedOut, merged)
	if !reflect.DeepEqual(got, []string{"feature-merged", "old-merged"}) {
		t.Fatalf("DeletableBranches = %v", got)
	}
}

func TestFleetPorcelainParsing(t *testing.T) {
	sample := strings.Join([]string{
		"worktree /repo/main",
		"HEAD 1111111111111111111111111111111111111111",
		"branch refs/heads/fak-v0.1",
		"",
		"worktree /repo/obs",
		"HEAD 2222222222222222222222222222222222222222",
		"branch refs/heads/master",
		"",
		"worktree /repo/detached",
		"HEAD 3333333333333333333333333333333333333333",
		"detached",
	}, "\n")
	wts := ParseWorktreeList(sample)
	if len(wts) != 3 {
		t.Fatalf("len = %d, want 3", len(wts))
	}
	if !wts[0].IsPrimary || wts[1].IsPrimary || wts[0].Branch != "fak-v0.1" || wts[1].Branch != "master" || !wts[2].Detached || wts[2].Branch != "" {
		t.Fatalf("unexpected parse: %+v", wts)
	}
}

func TestFleetDisposableAndSweep(t *testing.T) {
	if !IsDisposablePath("/tmp/claude/abc/scratchpad/rel-wt", nil, nil) {
		t.Fatal("expected scratchpad path disposable")
	}
	if !IsDisposablePath("C:/work/pr-work/fak-pr-814", nil, nil) {
		t.Fatal("expected pr-work path disposable")
	}
	if IsDisposablePath("C:/work/fak", nil, nil) || IsDisposablePath("", nil, nil) {
		t.Fatal("normal checkout must not be disposable")
	}
	if !IsDisposablePath("/scratch/x/wt", []string{"/scratch"}, nil) {
		t.Fatal("explicit root must make path disposable")
	}

	sigs := []WorktreeSignal{
		wtSweepSig("/tmp/scratchpad/primary", true, false, 0, "", ptrFloat(10000)),
		wtSweepSig("/tmp/scratchpad/clean", false, false, 0, "", ptrFloat(10000)),
		wtSweepSig("/tmp/scratchpad/dirty", false, true, 2, "", ptrFloat(10000)),
		wtSweepSig("/tmp/scratchpad/live", false, false, 0, "", ptrFloat(60)),
		wtSweepSig("/tmp/scratchpad/unknown", false, false, 0, "", nil),
		wtSweepSig("/tmp/scratchpad/keepme", false, false, 0, "", ptrFloat(10000)),
	}
	cands := SweepCandidatesList(sigs, nil, nil, 3600, []string{"/tmp/scratchpad/keepme"})
	byPath := map[string]SweepCandidate{}
	for _, c := range cands {
		byPath[c.Path] = c
	}
	if len(byPath) != 3 || byPath["/tmp/scratchpad/clean"].HasWork || !byPath["/tmp/scratchpad/dirty"].HasWork {
		t.Fatalf("unexpected candidates: %+v", byPath)
	}
	if _, ok := byPath["/tmp/scratchpad/unknown"]; !ok {
		t.Fatal("unknown age should be treated as stale")
	}
}

func TestFleetArchiveDayRetention(t *testing.T) {
	today := time.Date(2026, 7, 22, 0, 0, 0, 0, time.UTC)
	base := t.TempDir()
	keep := 7
	fresh := []string{
		today.Format("2006-01-02"),
		today.AddDate(0, 0, -1).Format("2006-01-02"),
		today.AddDate(0, 0, -keep).Format("2006-01-02"),
	}
	stale := []string{
		today.AddDate(0, 0, -(keep + 1)).Format("2006-01-02"),
		today.AddDate(0, 0, -30).Format("2006-01-02"),
	}
	for _, d := range append(append([]string{}, fresh...), stale...) {
		if err := os.MkdirAll(filepath.Join(base, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.MkdirAll(filepath.Join(base, "notes-not-a-date"), 0o755); err != nil {
		t.Fatal(err)
	}
	removed := ReapStaleArchiveDays(filepath.Join(base, today.Format("2006-01-02")), keep, &today)
	if len(removed) != 2 {
		t.Fatalf("removed = %v, want 2 stale days", removed)
	}
	for _, d := range fresh {
		if _, err := os.Stat(filepath.Join(base, d)); err != nil {
			t.Fatalf("fresh day %s removed", d)
		}
	}
	if _, err := os.Stat(filepath.Join(base, "notes-not-a-date")); err != nil {
		t.Fatal("non-date dir removed")
	}
}

func TestFleetCoverageAndAggregate(t *testing.T) {
	cands := []CoverageCandidate{
		{Path: "/work/fak", AgentsMD: ptrStr("tools/worktree_doctor.py"), Identity: ptrStr("git@github:org/fak")},
		{Path: "/work/.iso5032", AgentsMD: ptrStr("tools/worktree_doctor.py"), Identity: ptrStr("git@github:org/fak")},
		{Path: "/work/fleet", AgentsMD: ptrStr("tools/worktree_doctor.py"), Identity: ptrStr("git@github:org/fleet")},
	}
	rows := CoverageGaps(cands, []string{"/work/fak"}, []string{"git@github:org/fak"})
	if len(rows) != 2 || !rows[0].Covered || rows[1].Covered {
		t.Fatalf("unexpected coverage rows: %+v", rows)
	}

	verdict := AggregateFleetResult([]RepoResult{{Repo: "/fleet", Exit: 0, Reason: ReasonOK}}, rows)
	if verdict.Exit != 1 || verdict.Reason != ReasonNoCoverage {
		t.Fatalf("unexpected verdict: %+v", verdict)
	}
}

func TestFleetManagedWorkerPreservation(t *testing.T) {
	base := t.TempDir()
	wtLease := filepath.Join(base, "worker-with-lease")
	if err := os.MkdirAll(wtLease, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wtLease, "lease.json"), []byte(`{"owner":"a"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	wtOrdinary := filepath.Join(base, "ordinary-checkout")
	if err := os.MkdirAll(wtOrdinary, 0o755); err != nil {
		t.Fatal(err)
	}

	sigs := []WorktreeSignal{
		wtSig("/repo/main", "master", true, false, 0, "", 0),
		wtSig("/repo/fak-worker-wt-active", "feat", false, true, 5, "", 0),
		wtSig(wtLease, "feature-done", false, false, 0, "", 0),
		wtSig(wtOrdinary, "feature-done", false, false, 0, "", 0),
	}
	plan := MakeFleetPlan(sigs, "", nil, "master")
	if len(plan.Prune) != 1 || plan.Prune[0].Path != wtOrdinary || plan.NeedsHuman {
		t.Fatalf("unexpected managed preservation plan: %+v", plan)
	}
}

func TestRunFleetDoctorJSON(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runFleetDoctorWith(
		&stdout,
		&stderr,
		[]string{"--repo", "/work/fleet", "--repo", "/work/fak", "--json"},
		func(repo string, _ FleetDoctorOptions) (RepoResult, *repoCtx) {
			blocked := strings.HasSuffix(repo, "fak")
			exit := 0
			reason := ReasonOK
			var b []string
			if blocked {
				exit = 1
				reason = ReasonNeedsHuman
				b = []string{repo + "/stray"}
			}
			return RepoResult{Repo: repo, Exit: exit, Reason: reason, PathsScanned: []string{repo}, Retained: []string{}, Pruned: []string{}, Blocked: b}, nil
		},
		func(p string) *string {
			b := filepath.Base(p)
			return &b
		},
	)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	var payload FleetDoctorPayload
	if err := json.Unmarshal(stdout.Bytes(), &payload); err != nil {
		t.Fatalf("json decode: %v", err)
	}
	if payload.Schema != FleetDoctorSchema || payload.Reason != ReasonNeedsHuman || payload.FailedRepo == nil || *payload.FailedRepo != "/work/fak" {
		t.Fatalf("unexpected payload: %+v", payload)
	}
}
