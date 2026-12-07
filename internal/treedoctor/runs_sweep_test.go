package treedoctor

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/scratchdir"
)

func plantRunFile(t *testing.T, path, body string, modTime time.Time) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	if err := os.Chtimes(path, modTime, modTime); err != nil {
		t.Fatalf("chtimes %s: %v", path, err)
	}
}

func TestSweepRunsMissingDirIsNoop(t *testing.T) {
	repo := t.TempDir()
	rep := SweepRuns(RunsOptions{
		RepoRoot:  repo,
		Now:       time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC),
		Processes: func() ([]GoTmpProcess, error) { return nil, nil },
	}, true)
	if rep.Failed() || len(rep.Entries) != 0 || len(rep.Reaped) != 0 {
		t.Fatalf("unexpected report for missing .fak/runs: %+v", rep)
	}
}

func TestSweepRunsReclaimsStaleCloneScratchEvenWithFreshParentDirMtime(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-10 * 24 * time.Hour)

	runDir := filepath.Join(repo, ".fak", "runs", "port-clone-1")
	scratchDir := filepath.Join(runDir, "scratch")
	gitObj := filepath.Join(scratchDir, "repo-src", ".git", "objects", "pack", "pack-1.pack")
	srcFile := filepath.Join(scratchDir, "repo-src", "README.md")
	plantRunFile(t, gitObj, strings.Repeat("x", 2048), stale)
	plantRunFile(t, srcFile, "hello", stale)
	if err := os.Chmod(gitObj, 0o444); err != nil {
		t.Fatalf("chmod read-only: %v", err)
	}
	freshDirTime := now.Add(-2 * time.Hour)
	_ = os.Chtimes(scratchDir, freshDirTime, freshDirTime)

	opts := RunsOptions{
		RepoRoot:     repo,
		MinAge:       24 * time.Hour,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
		Processes:    func() ([]GoTmpProcess, error) { return nil, nil },
	}

	dry := SweepRuns(opts, false)
	if dry.Failed() || !dry.DryRun || len(dry.Reaped) != 1 || dry.ReapedFiles != 2 || dry.ReapedBytes != 2053 {
		t.Fatalf("dry-run report = %+v", dry)
	}
	if _, err := os.Stat(scratchDir); err != nil {
		t.Fatalf("dry-run removed scratch: %v", err)
	}

	applied := SweepRuns(opts, true)
	if applied.Failed() || applied.DryRun || len(applied.Reaped) != 1 || applied.ReapedFiles != 2 {
		t.Fatalf("apply report = %+v", applied)
	}
	if len(applied.Entries) != 1 || !applied.Entries[0].Removed || !applied.Entries[0].EmptyDirGone || applied.Entries[0].Reason != RunsReasonReclaimedEmptyRunDir {
		t.Fatalf("unexpected entry = %+v", applied.Entries)
	}
	if _, err := os.Stat(runDir); !os.IsNotExist(err) {
		t.Fatalf("expected empty run dir removed, err=%v", err)
	}
}

func TestSweepRunsPreservesSiblingReceiptsWhenReclaimingScratch(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-5 * 24 * time.Hour)

	runDir := filepath.Join(repo, ".fak", "runs", "ticket-77")
	receipt := filepath.Join(runDir, "landed.json")
	scratchFile := filepath.Join(runDir, "scratch", "tmp.bin")
	plantRunFile(t, receipt, `{"landed":true}`, stale)
	plantRunFile(t, scratchFile, "payload", stale)

	rep := SweepRuns(RunsOptions{
		RepoRoot:     repo,
		MinAge:       24 * time.Hour,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
		Processes:    func() ([]GoTmpProcess, error) { return nil, nil },
	}, true)
	if rep.Failed() || len(rep.Reaped) != 1 || rep.Entries[0].EmptyDirGone {
		t.Fatalf("unexpected report = %+v", rep)
	}
	if _, err := os.Stat(filepath.Join(runDir, "scratch")); !os.IsNotExist(err) {
		t.Fatalf("expected scratch removed, err=%v", err)
	}
	if _, err := os.Stat(receipt); err != nil {
		t.Fatalf("expected sibling receipt preserved: %v", err)
	}
}

func TestSweepRunsProtectsLiveWorktreeHolderProcessAndFreshFiles(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-5 * 24 * time.Hour)
	fresh := now.Add(-1 * time.Hour)

	wtRun := filepath.Join(repo, ".fak", "runs", "active-wt")
	plantRunFile(t, filepath.Join(wtRun, "scratch", "a.bin"), "aaaa", stale)
	if err := os.MkdirAll(filepath.Join(repo, ".worktrees", "ticket-active-wt"), 0o755); err != nil {
		t.Fatal(err)
	}

	heldRun := filepath.Join(repo, ".fak", "runs", "held-run")
	plantRunFile(t, filepath.Join(heldRun, "scratch", "b.bin"), "bbbb", stale)
	if err := scratchdir.WriteHolder(filepath.Join(heldRun, "scratch")); err != nil {
		t.Fatal(err)
	}
	_ = os.Chtimes(filepath.Join(heldRun, "scratch", scratchdir.HolderFile), stale, stale)

	procRun := filepath.Join(repo, ".fak", "runs", "proc-run")
	plantRunFile(t, filepath.Join(procRun, "scratch", "c.bin"), "cccc", stale)

	freshRun := filepath.Join(repo, ".fak", "runs", "fresh-run")
	plantRunFile(t, filepath.Join(freshRun, "scratch", "old.bin"), "old", stale)
	plantRunFile(t, filepath.Join(freshRun, "scratch", "sub", "new.bin"), "new", fresh)

	pendingLiveRun := filepath.Join(repo, ".fak", "runs", "pending-live")
	plantRunFile(t, filepath.Join(pendingLiveRun, "scratch", "d.bin"), "dddd", stale)
	plantRunFile(t, filepath.Join(pendingLiveRun, "land-pending.json"), `{"owner":{"pid":4242}}`, stale)

	pendingOrphan := filepath.Join(repo, ".fak", "runs", "pending-orphan")
	plantRunFile(t, filepath.Join(pendingOrphan, "land-pending.json"), `{"owner":{"pid":999999},"worktree_path":"/nonexistent/wt"}`, stale)

	rep := SweepRuns(RunsOptions{
		RepoRoot: repo,
		MinAge:   24 * time.Hour,
		Now:      now,
		ProcessAlive: func(pid int) bool {
			return pid == 4242
		},
		Processes: func() ([]GoTmpProcess, error) {
			return []GoTmpProcess{{PID: 7777, CommandLine: "git -C " + procRun + " status"}}, nil
		},
	}, true)

	if len(rep.Reaped) != 0 {
		t.Fatalf("expected nothing reaped, got %+v", rep)
	}
	reasons := make(map[string]string, len(rep.Entries))
	for _, e := range rep.Entries {
		reasons[e.Name] = e.Reason
	}
	want := map[string]string{
		"active-wt":      RunsReasonWorktreePresent,
		"held-run":       RunsReasonHolderAlive,
		"proc-run":       RunsReasonProcessReferenced,
		"fresh-run":      RunsReasonFresh,
		"pending-live":   RunsReasonReceiptPIDAlive,
		"pending-orphan": RunsReasonPreservedReceipts,
	}
	for name, wantReason := range want {
		if got := reasons[name]; got != wantReason {
			t.Errorf("%s reason = %q, want %q", name, got, wantReason)
		}
	}
}

func TestSweepRunsReexecReceiptsLifecycle(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-72 * time.Hour)
	fresh := now.Add(-2 * time.Hour)
	reexecDir := filepath.Join(repo, ".fak", "runs", "reexec")

	stalePath := filepath.Join(reexecDir, "reexec-1001.json")
	plantRunFile(t, stalePath, `{"schema":"fak.reexec-receipt/v1","pid":1001,"wrapper_pid":1002,"parent_pid":1002,"phase":"terminal","outcome":"exited","started_at":"2026-12-03T00:00:00Z","updated_at":"2026-12-03T00:01:00Z"}`, stale)

	inFlightPath := filepath.Join(reexecDir, "reexec-2001.json")
	plantRunFile(t, inFlightPath, `{"schema":"fak.reexec-receipt/v1","pid":2001,"wrapper_pid":2002,"parent_pid":2002,"phase":"in_flight","outcome":"in_progress","started_at":"2026-12-03T00:00:00Z","updated_at":"2026-12-03T00:01:00Z"}`, stale)

	livePIDPath := filepath.Join(reexecDir, "reexec-3001.json")
	plantRunFile(t, livePIDPath, `{"schema":"fak.reexec-receipt/v1","pid":3001,"wrapper_pid":3002,"parent_pid":3002,"phase":"terminal","outcome":"exited","started_at":"2026-12-03T00:00:00Z","updated_at":"2026-12-03T00:01:00Z"}`, stale)

	freshPath := filepath.Join(reexecDir, "reexec-4001.json")
	plantRunFile(t, freshPath, `{"schema":"fak.reexec-receipt/v1","pid":4001,"wrapper_pid":4002,"parent_pid":4002,"phase":"terminal","outcome":"exited","started_at":"2026-12-06T09:00:00Z","updated_at":"2026-12-06T10:00:00Z"}`, fresh)

	badPath := filepath.Join(reexecDir, "reexec-5001.json")
	plantRunFile(t, badPath, `{not-json`, stale)

	rep := SweepRuns(RunsOptions{
		RepoRoot: repo,
		MinAge:   24 * time.Hour,
		Now:      now,
		ProcessAlive: func(pid int) bool {
			return pid == 3001
		},
		Processes: func() ([]GoTmpProcess, error) { return nil, nil },
	}, true)

	if rep.Failed() || len(rep.Reaped) != 1 || rep.Reaped[0] != stalePath {
		t.Fatalf("unexpected reexec report = %+v", rep)
	}
	if _, err := os.Stat(stalePath); !os.IsNotExist(err) {
		t.Fatalf("expected stale terminal reexec receipt removed, err=%v", err)
	}
	for _, keep := range []string{inFlightPath, livePIDPath, freshPath, badPath} {
		if _, err := os.Stat(keep); err != nil {
			t.Fatalf("expected %s preserved: %v", keep, err)
		}
	}
}

func TestSweepRunsFailsClosedOnProcessEnumErrorWalkLimitAndTOCTOU(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-5 * 24 * time.Hour)
	runDir := filepath.Join(repo, ".fak", "runs", "stale-1")
	plantRunFile(t, filepath.Join(runDir, "scratch", "a.bin"), "aaa", stale)
	plantRunFile(t, filepath.Join(runDir, "scratch", "b.bin"), "bbb", stale)

	enumFail := SweepRuns(RunsOptions{
		RepoRoot:     repo,
		MinAge:       24 * time.Hour,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
		Processes:    func() ([]GoTmpProcess, error) { return nil, errors.New("ps unavailable") },
	}, true)
	if !enumFail.Failed() || len(enumFail.Reaped) != 0 || enumFail.Entries[0].Reason != RunsReasonProcessEnumerationFailed {
		t.Fatalf("expected fail-closed on process enum error, got %+v", enumFail)
	}

	walkFail := SweepRuns(RunsOptions{
		RepoRoot:       repo,
		MinAge:         24 * time.Hour,
		Now:            now,
		MaxWalkEntries: 1,
		ProcessAlive:   func(int) bool { return false },
		Processes:      func() ([]GoTmpProcess, error) { return nil, nil },
	}, true)
	if len(walkFail.Reaped) != 0 || walkFail.Entries[0].Reason != RunsReasonWalkLimit {
		t.Fatalf("expected fail-closed on walk limit, got %+v", walkFail)
	}

	calls := 0
	toctou := SweepRuns(RunsOptions{
		RepoRoot:     repo,
		MinAge:       24 * time.Hour,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
		Processes: func() ([]GoTmpProcess, error) {
			calls++
			if calls == 1 {
				return nil, nil
			}
			return []GoTmpProcess{{PID: 8888, CommandLine: "worker " + runDir}}, nil
		},
	}, true)
	if len(toctou.Reaped) != 0 || toctou.Entries[0].Reason != RunsReasonProcessReferenced {
		t.Fatalf("expected TOCTOU abort, got %+v", toctou)
	}
	if _, err := os.Stat(filepath.Join(runDir, "scratch", "a.bin")); err != nil {
		t.Fatalf("TOCTOU failed to protect scratch: %v", err)
	}
}

func TestSweepRunsWiredIntoTreeDoctorSweepRespectsLocksOnly(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-5 * 24 * time.Hour)
	runDir := filepath.Join(repo, ".fak", "runs", "wired-stale")
	plantRunFile(t, filepath.Join(runDir, "scratch", "blob.bin"), "data", stale)

	f := &fakeGit{listOut: listPorcelain([2]string{repo, "aaaa"})}

	_, locksActions := Sweep(context.Background(), f.run, Options{
		RepoRoot:     repo,
		Now:          now,
		LocksOnly:    true,
		ProcessAlive: func(int) bool { return false },
	}, true)
	if len(locksActions) != 0 {
		t.Fatalf("LocksOnly should skip .fak/runs, got %v", locksActions)
	}
	if _, err := os.Stat(runDir); err != nil {
		t.Fatalf("LocksOnly removed .fak/runs: %v", err)
	}

	_, dryActions := Sweep(context.Background(), f.run, Options{
		RepoRoot:     repo,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
	}, false)
	if len(dryActions) != 1 || !strings.Contains(dryActions[0], "would reclaim .fak/runs") {
		t.Fatalf("expected dry-run .fak/runs action, got %v", dryActions)
	}

	_, applyActions := Sweep(context.Background(), f.run, Options{
		RepoRoot:     repo,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
	}, true)
	if len(applyActions) != 1 || !strings.Contains(applyActions[0], "reclaimed .fak/runs") {
		t.Fatalf("expected apply .fak/runs action, got %v", applyActions)
	}
	if _, err := os.Stat(runDir); !os.IsNotExist(err) {
		t.Fatalf("expected stale run dir removed by Sweep, err=%v", err)
	}
}

func TestSweepRunsHonorsCanceledContext(t *testing.T) {
	repo := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-5 * 24 * time.Hour)
	runA := filepath.Join(repo, ".fak", "runs", "stale-a")
	runB := filepath.Join(repo, ".fak", "runs", "stale-b")
	fileA := filepath.Join(runA, "scratch", "a.bin")
	fileB := filepath.Join(runB, "scratch", "b.bin")
	plantRunFile(t, fileA, "aaaa", stale)
	plantRunFile(t, fileB, "bbbb", stale)

	preCanceled, cancelPre := context.WithCancel(context.Background())
	cancelPre()
	repPre := SweepRuns(RunsOptions{
		Context:      preCanceled,
		RepoRoot:     repo,
		MinAge:       24 * time.Hour,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
		Processes:    func() ([]GoTmpProcess, error) { return nil, nil },
	}, true)
	if !repPre.Failed() || len(repPre.Reaped) != 0 {
		t.Fatalf("pre-canceled SweepRuns = %+v, want failed with 0 reaped", repPre)
	}
	if _, err := os.Stat(fileA); err != nil {
		t.Fatalf("pre-canceled SweepRuns removed %s: %v", fileA, err)
	}

	midCtx, cancelMid := context.WithCancel(context.Background())
	calls := 0
	repMid := SweepRuns(RunsOptions{
		Context:      midCtx,
		RepoRoot:     repo,
		MinAge:       24 * time.Hour,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
		Processes: func() ([]GoTmpProcess, error) {
			calls++
			if calls == 2 {
				cancelMid()
			}
			return nil, nil
		},
	}, true)
	if !repMid.Failed() || len(repMid.Reaped) != 0 {
		t.Fatalf("mid-sweep canceled SweepRuns = %+v, want failed with 0 reaped", repMid)
	}
	for _, p := range []string{fileA, fileB} {
		if _, err := os.Stat(p); err != nil {
			t.Fatalf("mid-sweep canceled SweepRuns removed %s: %v", p, err)
		}
	}

	f := &fakeGit{listOut: listPorcelain([2]string{repo, "aaaa"})}
	_, actions := Sweep(preCanceled, f.run, Options{
		RepoRoot:     repo,
		Now:          now,
		ProcessAlive: func(int) bool { return false },
	}, true)
	if len(actions) != 0 {
		t.Fatalf("canceled Sweep reported actions = %v", actions)
	}
	if _, err := os.Stat(fileA); err != nil {
		t.Fatalf("canceled Sweep removed %s: %v", fileA, err)
	}
}
