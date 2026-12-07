package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/storagepressure"
	"github.com/anthony-chaudhary/fak/internal/treedoctor"
	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

func TestRunStoragePressureAggregatesDryRunOwnerReceipts(t *testing.T) {
	root := t.TempDir()
	now := time.Unix(123, 0)
	var worktreeRoot, diskPath string
	var leaseRoot string
	var goTmpApply, goCacheApply bool
	deps := storagePressureDeps{
		now:      func() time.Time { return now },
		repoRoot: func() string { return root },
		diskInfo: func(path string) (int64, int64, bool) {
			diskPath = path
			return 1000, 80, true
		},
		leaseOracle: func(gotRoot string, gotNow time.Time) workerworktree.LeaseLiveFn {
			leaseRoot = gotRoot
			if !gotNow.Equal(now) {
				t.Fatalf("lease oracle time = %v, want %v", gotNow, now)
			}
			return func(string) bool { return false }
		},
		worktrees: func(gotRoot string, _ workerworktree.GitRunner, gotNow time.Time, ageFloor time.Duration, oracle workerworktree.LeaseLiveFn, _ workerworktree.ColdReapOptions) []workerworktree.ColdWorktree {
			worktreeRoot = gotRoot
			if !gotNow.Equal(now) {
				t.Fatalf("worktree census time = %v, want %v", gotNow, now)
			}
			if ageFloor != workerworktree.DefaultColdAgeFloor {
				t.Fatalf("worktree age floor = %v, want %v", ageFloor, workerworktree.DefaultColdAgeFloor)
			}
			if oracle == nil || oracle("/candidate") {
				t.Fatal("worktree census did not receive the command-layer lease oracle")
			}
			return []workerworktree.ColdWorktree{{Path: "/cold", Eligible: true, ReclaimBytes: 100, ReclaimBytesKnown: true}}
		},
		goTmp: func(opts treedoctor.GoTmpOptions, apply bool) treedoctor.GoTmpReport {
			goTmpApply = apply
			if opts.Root != filepath.Join(root, "_scratch", "go-tmp") || opts.RepoRoot != root || !opts.Now.Equal(now) {
				t.Fatalf("GOTMP options = %+v", opts)
			}
			return treedoctor.GoTmpReport{TotalBytes: 70, Entries: []treedoctor.GoTmpEntry{{Path: "/tmp/old", Bytes: 40, Verdict: treedoctor.GoTmpReap}}}
		},
		goCache: func(opts treedoctor.GoCacheOptions, apply bool) treedoctor.GoCacheReport {
			goCacheApply = apply
			if opts.Root != filepath.Join("/cache", "go-build") || !opts.Now.Equal(now) {
				t.Fatalf("GOCACHE options = root %q now %v", opts.Root, opts.Now)
			}
			return treedoctor.GoCacheReport{BytesBefore: 300, CandidateBytes: 60, ScanComplete: true}
		},
		lookupEnv: func(string) string { return "" },
		userCache: func() (string, error) { return "/cache", nil },
	}

	var stdout, stderr bytes.Buffer
	code := runStoragePressureWith(&stdout, &stderr, []string{"--json", "--warning-free-bytes=100", "--refuse-free-bytes=50"}, deps)
	if code != 0 {
		t.Fatalf("exit = %d, stderr = %q", code, stderr.String())
	}
	if goTmpApply || goCacheApply {
		t.Fatalf("owner scans applied mutation: GOTMP=%v GOCACHE=%v", goTmpApply, goCacheApply)
	}
	if diskPath != root || worktreeRoot != root || leaseRoot != root {
		t.Fatalf("roots = disk %q worktrees %q lease %q, want %q", diskPath, worktreeRoot, leaseRoot, root)
	}
	var report storagepressure.Report
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("decode report: %v\n%s", err, stdout.String())
	}
	if got, want := report.ObservedBytes, int64(470); got != want {
		t.Fatalf("observed bytes = %d, want %d", got, want)
	}
	if got, want := report.ReclaimableBytes, int64(200); got != want {
		t.Fatalf("reclaimable bytes = %d, want %d", got, want)
	}
	if !report.ReclaimableBytesComplete {
		t.Fatal("reclaimable total should be complete for complete owner receipts")
	}
	if !report.Filesystem.Warning || report.Filesystem.Refuse {
		t.Fatalf("threshold verdict = warning %v refuse %v, want true/false", report.Filesystem.Warning, report.Filesystem.Refuse)
	}
}

func TestRunStoragePressureRequiresJSONAndExposesNoApplyFlag(t *testing.T) {
	deps := storagePressureDeps{}
	for _, args := range [][]string{{}, {"--apply", "--json"}} {
		var stdout, stderr bytes.Buffer
		if code := runStoragePressureWith(&stdout, &stderr, args, deps); code != 2 {
			t.Fatalf("args %v exit = %d, want 2; stderr = %q", args, code, stderr.String())
		}
	}
}

func TestRunStoragePressureUsesSharedThresholdDefaults(t *testing.T) {
	root := t.TempDir()
	deps := storagePressureDeps{
		now:      func() time.Time { return time.Unix(123, 0) },
		repoRoot: func() string { return root },
		diskInfo: func(string) (int64, int64, bool) {
			return 100 << 30, 3 << 30, true
		},
		leaseOracle: func(string, time.Time) workerworktree.LeaseLiveFn {
			return func(string) bool { return false }
		},
		worktrees: func(string, workerworktree.GitRunner, time.Time, time.Duration, workerworktree.LeaseLiveFn, workerworktree.ColdReapOptions) []workerworktree.ColdWorktree {
			return nil
		},
		goTmp: func(treedoctor.GoTmpOptions, bool) treedoctor.GoTmpReport { return treedoctor.GoTmpReport{} },
		goCache: func(treedoctor.GoCacheOptions, bool) treedoctor.GoCacheReport {
			return treedoctor.GoCacheReport{ScanComplete: true}
		},
		lookupEnv: func(string) string { return "" },
		userCache: func() (string, error) { return t.TempDir(), nil },
	}

	var stdout, stderr bytes.Buffer
	if code := runStoragePressureWith(&stdout, &stderr, []string{"--json"}, deps); code != 0 {
		t.Fatalf("exit = %d, stderr = %q", code, stderr.String())
	}
	var report storagepressure.Report
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	if report.Filesystem.WarningFreeBytes != storagepressure.DefaultWarningFreeBytes || report.Filesystem.RefuseFreeBytes != storagepressure.DefaultRefuseFreeBytes {
		t.Fatalf("thresholds = warning %d refuse %d", report.Filesystem.WarningFreeBytes, report.Filesystem.RefuseFreeBytes)
	}
	if !report.Filesystem.Warning || report.Filesystem.Refuse {
		t.Fatalf("default verdict = warning %v refuse %v, want true/false", report.Filesystem.Warning, report.Filesystem.Refuse)
	}
}

func TestRunStoragePressureReportsRunsReclaimableBytes(t *testing.T) {
	root := t.TempDir()
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	stale := now.Add(-5 * 24 * time.Hour)
	scratchFile := filepath.Join(root, ".fak", "runs", "stale-run-1", "scratch", "blob.bin")
	if err := os.MkdirAll(filepath.Dir(scratchFile), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(scratchFile, []byte("0123456789abcdef"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(scratchFile, stale, stale); err != nil {
		t.Fatal(err)
	}

	deps := storagePressureDeps{
		now:      func() time.Time { return now },
		repoRoot: func() string { return root },
		diskInfo: func(string) (int64, int64, bool) {
			return 100 << 30, 50 << 30, true
		},
		leaseOracle: func(string, time.Time) workerworktree.LeaseLiveFn {
			return func(string) bool { return false }
		},
		worktrees: func(string, workerworktree.GitRunner, time.Time, time.Duration, workerworktree.LeaseLiveFn, workerworktree.ColdReapOptions) []workerworktree.ColdWorktree {
			return nil
		},
		goTmp: func(treedoctor.GoTmpOptions, bool) treedoctor.GoTmpReport { return treedoctor.GoTmpReport{} },
		goCache: func(treedoctor.GoCacheOptions, bool) treedoctor.GoCacheReport {
			return treedoctor.GoCacheReport{ScanComplete: true}
		},
		runs: func(opts treedoctor.RunsOptions) treedoctor.RunsReport {
			opts.ProcessAlive = func(int) bool { return false }
			opts.Processes = func() ([]treedoctor.GoTmpProcess, error) { return nil, nil }
			return treedoctor.DiagnoseRuns(opts)
		},
		lookupEnv: func(string) string { return "" },
		userCache: func() (string, error) { return t.TempDir(), nil },
	}

	var stdout, stderr bytes.Buffer
	if code := runStoragePressureWith(&stdout, &stderr, []string{"--json"}, deps); code != 0 {
		t.Fatalf("exit = %d, stderr = %q", code, stderr.String())
	}
	var report storagepressure.Report
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("decode report: %v\n%s", err, stdout.String())
	}
	var found bool
	for _, c := range report.Contributors {
		if c.Name == "managed_runs" {
			found = true
			if c.ObservedBytes != 16 || c.ReclaimableBytes != 16 || !c.ObservedBytesComplete || !c.ReclaimableBytesComplete {
				t.Fatalf("managed_runs contributor = %+v", c)
			}
		}
	}
	if !found {
		t.Fatalf("managed_runs contributor missing from %+v", report.Contributors)
	}
	if report.ObservedBytes != 16 || report.ReclaimableBytes != 16 {
		t.Fatalf("report totals = observed %d reclaimable %d, want 16/16", report.ObservedBytes, report.ReclaimableBytes)
	}
	if _, err := os.Stat(scratchFile); err != nil {
		t.Fatalf("storage-pressure mutated .fak/runs: %v", err)
	}
}
